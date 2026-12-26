// corpus-merge — dedup + deterministic sort + sharding for unified NDJSON rows.
//
// Input : --input-dir <stage>   subdir per source; each holds part-*.jsonl[.gz]
//         --order a,b,c         source priority; first occurrence of a dup wins
//                               (default: sorted dir names)
// Output: --output-dir <out>    shard-00000.jsonl.gz ... (rows-per-shard each)
//                               + stats.json (per-source rows/dups/chars/tokens)
//
// v2: stage files and output shards are GZIPped. The v1 run staged ~65GB of
// uncompressed NDJSON (fable5-max alone: 1.84M rows), filled the kernel disk,
// and the merge cell then OOM-killed the notebook. Gz cuts stage+output ~8x.
// The sort-buffer check therefore estimates DECOMPRESSED size (gz bytes x 8):
// sources whose decompressed rows would exceed --sort-buffer-gb stream in file
// order instead (stats.sorted=false) — dedup is unaffected, only order.
//
// Dedup key: sha256 of the row's "hash_text" (fallback "text") after whitespace
// normalization — exact dedup only; near-dup/minhash is a v2 feature.
//
// Memory: global seen-set is ~32B/row (fine for tens of millions); the sort
// buffer is one source at a time, capped by the decompressed-size estimate.

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

fn norm_for_hash(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_ws = false;
    for c in s.chars() {
        if c.is_whitespace() {
            if !in_ws && !out.is_empty() {
                out.push(' ');
            }
            in_ws = true;
        } else {
            out.push(c);
            in_ws = false;
        }
    }
    out
}

fn sha256(s: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    h.finalize().into()
}

fn is_gz(p: &Path) -> bool {
    p.file_name().map_or(false, |f| {
        f.to_string_lossy().ends_with(".gz")
    })
}

#[derive(Default)]
struct Stats {
    source: String,
    rows_in: u64,
    rows_out: u64,
    dups: u64,
    bad_rows: u64,
    chars: u64,
    sorted: bool,
}

struct ShardWriter {
    dir: PathBuf,
    per_shard: u64,
    idx: u64,
    count: u64,
    enc: Option<GzEncoder<File>>,
}

impl ShardWriter {
    fn new(dir: &Path, per_shard: u64) -> std::io::Result<Self> {
        fs::create_dir_all(dir)?;
        Ok(ShardWriter {
            dir: dir.to_path_buf(),
            per_shard,
            idx: 0,
            count: 0,
            enc: None,
        })
    }

    fn roll(&mut self) -> std::io::Result<()> {
        if let Some(mut enc) = self.enc.take() {
            enc.finish()?; // gzip trailer
        }
        let p = self.dir.join(format!("shard-{:05}.jsonl.gz", self.idx));
        let f = File::create(p)?;
        self.enc = Some(GzEncoder::new(f, Compression::default()));
        self.idx += 1;
        self.count = 0;
        Ok(())
    }

    fn write_line(&mut self, line: &str) -> std::io::Result<()> {
        if self.enc.is_none() || self.count >= self.per_shard {
            self.roll()?;
        }
        if let Some(enc) = self.enc.as_mut() {
            enc.write_all(line.as_bytes())?;
            enc.write_all(b"\n")?;
            self.count += 1;
        }
        Ok(())
    }

    fn finish(&mut self) -> std::io::Result<()> {
        if let Some(mut enc) = self.enc.take() {
            enc.finish()?;
        }
        Ok(())
    }
}

fn jsonl_files(dir: &Path) -> Vec<PathBuf> {
    let rd = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => {
            eprintln!("read_dir {}: {}", dir.display(), e);
            return vec![];
        }
    };
    let mut v: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let n = p.file_name().unwrap_or_default().to_string_lossy().to_string();
            n.ends_with(".jsonl") || n.ends_with(".jsonl.gz")
        })
        .collect();
    v.sort();
    v
}

/// Decompressed-size estimate: gzipped text stages ~8x, so a gz file counts as
/// 8x its on-disk bytes for the in-memory sort-buffer decision.
fn est_mem_bytes(files: &[PathBuf]) -> u64 {
    files
        .iter()
        .map(|p| {
            let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            if is_gz(p) { sz.saturating_mul(8) } else { sz }
        })
        .sum()
}

fn open_reader(p: &Path) -> std::io::Result<Box<dyn Read>> {
    let f = File::open(p)?;
    if is_gz(p) {
        Ok(Box::new(GzDecoder::new(f)))
    } else {
        Ok(Box::new(f))
    }
}

/// Extract the dedup text from one NDJSON line. Returns None for unparseable
/// lines or lines without hash_text/text.
fn row_hash_text(line: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(line).ok()?;
    v.get("hash_text")
        .and_then(|x| x.as_str())
        .or_else(|| v.get("text").and_then(|x| x.as_str()))
        .map(|s| s.to_string())
}

fn emit(ht: &str, line: &str, seen: &mut HashSet<[u8; 32]>, sw: &mut ShardWriter, st: &mut Stats) {
    st.rows_in += 1;
    let h = sha256(&norm_for_hash(ht));
    if seen.insert(h) {
        st.chars += ht.chars().count() as u64;
        if let Err(e) = sw.write_line(line) {
            eprintln!("shard write failed: {}", e);
            st.bad_rows += 1;
        } else {
            st.rows_out += 1;
        }
    } else {
        st.dups += 1;
    }
}

fn run_source(dir: &Path, seen: &mut HashSet<[u8; 32]>, sw: &mut ShardWriter,
              st: &mut Stats, sort_limit: u64) {
    let files = jsonl_files(dir);
    let est = est_mem_bytes(&files);
    if est <= sort_limit {
        // buffer one source, sort by hash -> deterministic order
        let mut buf: Vec<([u8; 32], String)> = Vec::new();
        for f in &files {
            let r = match open_reader(f) {
                Ok(r) => BufReader::new(r),
                Err(e) => { eprintln!("open {}: {}", f.display(), e); continue; }
            };
            for line in r.lines() {
                let line = match line {
                    Ok(l) => l,
                    Err(e) => { eprintln!("read {}: {}", f.display(), e); continue; }
                };
                if line.trim().is_empty() {
                    continue;
                }
                match row_hash_text(&line) {
                    Some(ht) => buf.push((sha256(&norm_for_hash(&ht)), line)),
                    None => st.bad_rows += 1,
                }
            }
        }
        buf.sort_by_key(|(h, _)| *h);
        for (_, line) in buf {
            let ht = row_hash_text(&line).unwrap_or_default();
            // re-hash for the seen-set path (dedup across sources + within)
            emit(&ht, &line, seen, sw, st);
        }
        st.sorted = true;
    } else {
        eprintln!("[{}] {}B est > sort buffer — streaming unsorted", st.source, est);
        for f in &files {
            let r = match open_reader(f) {
                Ok(r) => BufReader::new(r),
                Err(e) => { eprintln!("open {}: {}", f.display(), e); continue; }
            };
            for line in r.lines() {
                let line = match line {
                    Ok(l) => l,
                    Err(e) => { eprintln!("read {}: {}", f.display(), e); continue; }
                };
                if line.trim().is_empty() {
                    continue;
                }
                match row_hash_text(&line) {
                    Some(ht) => emit(&ht, &line, seen, sw, st),
                    None => st.bad_rows += 1,
                }
            }
        }
        st.sorted = false;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut order: Option<String> = None;
    let mut per_shard: u64 = 50_000;
    let mut sort_limit_gb: u64 = 6;
    let mut delete_after = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--input-dir" => { input = Some(args[i + 1].clone()); i += 2; }
            "--output-dir" => { output = Some(args[i + 1].clone()); i += 2; }
            "--order" => { order = Some(args[i + 1].clone()); i += 2; }
            "--rows-per-shard" => { per_shard = args[i + 1].parse().expect("rows-per-shard"); i += 2; }
            "--sort-buffer-gb" => { sort_limit_gb = args[i + 1].parse().expect("sort-buffer-gb"); i += 2; }
            "--delete-stage-after" => { delete_after = true; i += 1; }
            _ => { eprintln!("unknown arg {}", args[i]); std::process::exit(2); }
        }
    }
    let input = input.expect("--input-dir required");
    let output = output.expect("--output-dir required");
    let stage = PathBuf::from(&input);
    let out = PathBuf::from(&output);

    // source order: explicit --order first (existing dirs only), then the rest sorted
    let mut dirs: Vec<PathBuf> = fs::read_dir(&stage)
        .expect("input dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    if let Some(o) = order {
        let mut prioritized: Vec<PathBuf> = vec![];
        for name in o.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
            if let Some(p) = dirs.iter().find(|p| p.file_name().map_or(false, |f| f == name)) {
                prioritized.push(p.clone());
            }
        }
        for p in &dirs {
            if !prioritized.contains(p) {
                prioritized.push(p.clone());
            }
        }
        dirs = prioritized;
    }

    let sort_limit = sort_limit_gb.saturating_mul(1 << 30);
    let mut seen: HashSet<[u8; 32]> = HashSet::new();
    let mut sw = ShardWriter::new(&out, per_shard).expect("output dir");
    let mut all_stats: Vec<Stats> = vec![];

    for d in &dirs {
        let name = d.file_name().unwrap().to_string_lossy().to_string();
        let mut st = Stats { source: name.clone(), ..Default::default() };
        let t = std::time::Instant::now();
        run_source(d, &mut seen, &mut sw, &mut st, sort_limit);
        println!(
            "[{}] rows_in={} rows_out={} dups={} bad={} sorted={} ({:.1}s)",
            st.source, st.rows_in, st.rows_out, st.dups, st.bad_rows, st.sorted,
            t.elapsed().as_secs_f64()
        );
        // Disk-lean: drop this source's stage parts once merged. The seen-set
        // (hashes only) stays in memory, so cross-source dedup is unaffected.
        // v2 ENOSPC'd because stage (~36GB) + output (~36GB) coexisted.
        if delete_after {
            let parts = jsonl_files(d);
            let mut removed = 0u64;
            for f in &parts {
                if fs::remove_file(f).is_ok() {
                    removed += 1;
                }
            }
            println!("[{}] delete-stage-after: removed {}/{} parts", name, removed, parts.len());
        }
        all_stats.push(st);
    }
    if let Err(e) = sw.finish() {
        eprintln!("finish last shard: {}", e);
        std::process::exit(3);
    }

    let sources_json: Vec<serde_json::Value> = all_stats
        .iter()
        .map(|s| serde_json::json!({
            "source": s.source,
            "rows_in": s.rows_in,
            "rows_out": s.rows_out,
            "dups_removed": s.dups,
            "bad_rows": s.bad_rows,
            "chars": s.chars,
            "tokens_est": s.chars / 4,
            "sorted": s.sorted,
        }))
        .collect();
    let total_rows: u64 = all_stats.iter().map(|s| s.rows_out).sum();
    let total_dups: u64 = all_stats.iter().map(|s| s.dups).sum();
    let total_chars: u64 = all_stats.iter().map(|s| s.chars).sum();
    let report = serde_json::json!({
        "sources": sources_json,
        "total_rows_out": total_rows,
        "total_dups_removed": total_dups,
        "total_chars": total_chars,
        "total_tokens_est": total_chars / 4,
        "rows_per_shard": per_shard,
        "sort_buffer_gb": sort_limit_gb,
        "dedup": "sha256 of whitespace-normalized hash_text (exact only)",
    });
    fs::write(out.join("stats.json"), serde_json::to_string_pretty(&report).unwrap())
        .expect("write stats.json");
    println!("TOTAL rows_out={} dups_removed={} tokens_est={}", total_rows, total_dups, total_chars / 4);
    println!("stats -> {}", out.join("stats.json").display());
}