#!/usr/bin/env python3
"""Stream HF sources -> unified gzipped NDJSON stage dirs. Runs in the merge kernel.

Unified row schema (one JSON object per line, consumed by corpus-merge):
  uid          "<source>:<row_index>"     unique within the stage
  source       short name (dedup priority key; see SOURCES order)
  source_repo  HF repo id
  split        split actually read
  kind         trajectory | sft
  license      per-source license string
  hash_text    the string corpus-merge hashes: raw text, or chatml render of
               messages sources (same renderer as prepare_sft.py)
  text         raw text column (present only for text sources)
  messages     raw conversation list (present only for messages sources)
  tokens_est   len(hash_text) // 4   (chars/4 convention from the plan)
  flags        list; "benchmark-adjacent" when source_dataset matches the
               contamination set in plan §1.2
  passthrough  capability_tags / difficulty / source_dataset / language,
               kept when present and small

Stage files are GZIPped (part-*.jsonl.gz). v1 ran uncompressed and the largest
source (fable5-max, 1.84M rows) filled the ~70GB writable disk, which then
killed the merge cell and corrupted the notebook on conversion. Gzipping cuts
the stage ~8x; a mid-stream free-disk floor (2GB) aborts a source to .partial
rather than filling the disk.

Guards: --max-hours (checked between sources), free-disk check before each
source (skip + note below the source's min_free_gb), per-source .done /
.failed / .skipped / .partial markers (a re-run resumes, never double-stages).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROLE_MAP = {"gpt": "assistant", "to": "assistant", "assistant": "assistant",
            "human": "user", "user": "user", "system": "system", "tool": "tool"}

# plan §1.2: v2 ingests these; rows carrying them get flagged, not dropped
BENCH_ADJACENT = {"openai/gsm8k", "meta-math/MetaMathQA",
                  "open-r1/OpenR1-Math-220k", "open-r1/codeforces-cots"}

PASSTHROUGH = ("capability_tags", "difficulty", "source_dataset", "language")

DISK_FLOOR_GB = 2.0  # abort a source (-> .partial) below this free space


class DiskFullError(Exception):
    pass


# order = dedup priority (first occurrence wins) AND staging order (disk guard
# sees decreasing free space; big/uncertain sources sit last and self-skip).
# text_col/prefer come from prepare_sft.REPOS (v10.3/v2 = blocks in "text");
# messages sources are BEST-GUESS — the inspect cell gates them.
SOURCES = [
    dict(source="v10.3", repo="superisaac1262/frontier-distillation-v10.3",
         split="train", kind="trajectory", text_col="text", prefer="text",
         license="mixed (apache/mit/cc-by/agpl fragments)", min_free_gb=5),
    dict(source="v2", repo="superisaac1262/frontier-dataset-v2",
         split="train", kind="trajectory", text_col="text", prefer="text",
         license="private-mixed", min_free_gb=7),
    # original WithinUsAI/claude_mythos_distilled_25k is gone (404); this is a
    # public mirror of the same 25k set — swap if a canonical repo is found.
    dict(source="mythos-25k", repo="siddharthBarkund/claude_mythos_distilled_25k",
         split=None, kind="sft", prefer="messages",
         license="card-stated (mirror)", min_free_gb=3),
    dict(source="accretion", repo="predictive-singularity/Accretion",
         split=None, kind="sft", prefer="messages",
         license="card-stated", min_free_gb=3),
    dict(source="teichai-cursor", repo="TeichAI/Fable-5-Cursor-Traces",
         split=None, kind="sft", prefer="messages",
         license="card-stated", min_free_gb=3),
    # saidutta69/fable-5-premium-v2 ships two configs with DIFFERENT schemas;
    # config=None merges them and datasets raises CastError. Pin each config.
    dict(source="fable5-premium-v2", repo="saidutta69/fable-5-premium-v2",
         config="openai_chat", split=None, kind="sft", prefer="messages",
         license="MIT", min_free_gb=3),
    dict(source="fable5-premium-v2-agent", repo="saidutta69/fable-5-premium-v2",
         config="agent_traces", split=None, kind="sft", prefer="messages",
         license="MIT", min_free_gb=3),
    # gated on HF — needs HF_TOKEN + gate acceptance; degrades to .failed.
    dict(source="solace", repo="Solstice-AI/Solace-1.0-Omni",
         split=None, kind="sft", prefer="messages",
         license="apache-2.0", min_free_gb=3),
    # v1 spec had "kimi-k2.5-k2.6"; the real repo repeats "kimi": k2.5-kimi-k2.6.
    dict(source="combined-reasoning",
         repo="Avtrkrb/combined-reasoning-opus-4.6-opus-4.7-kimi-k2.5-kimi-k2.6-glm-5.1",
         split=None, kind="sft", prefer="messages",
         license="card-stated", min_free_gb=3),
    dict(source="fable5-max", repo="KeremTT/FABLE-5.2-MAX-DATABASE",
         split=None, kind="sft", prefer="messages",
         license="card-stated", min_free_gb=5),
    dict(source="manusagents",
         repo="Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-Qwen-3.7-Max-and-more-Distillation-Dataset",
         split=None, kind="sft", prefer="messages",
         license="card-stated", min_free_gb=8),
    # plan §10: PINNED, not copied — 7.3B tok; the kit streams it externally.
    dict(source="aai-sft", repo="ricdomolm/aai-open-sft-v0", pinned=True,
         split=None, kind="sft", prefer="messages",
         license="card-stated", min_free_gb=30),
]


def render_messages(msgs) -> str:
    """chatml render — mirrors prepare_sft.render_messages (loss spans aside)."""
    out = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role_key = "role" if "role" in m else ("from" if "from" in m else None)
        content_key = "content" if "content" in m else ("value" if "value" in m else None)
        if not role_key or not content_key:
            continue
        raw = str(m.get(role_key, "")).lower()
        role = ROLE_MAP.get(raw, raw)
        content = str(m.get(content_key, "") or "")
        if not content:
            continue
        out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(out)


def detect(row: dict, spec: dict):
    """-> (mode, text, messages). mode in {text, messages, unknown}."""
    prefer = spec.get("prefer", "text")
    if prefer == "messages":
        msgs = row.get("messages") or row.get("conversations")
        if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict):
            rendered = render_messages(msgs)
            if rendered.strip():
                return "messages", None, msgs
    tc = spec.get("text_col")
    cols = [tc] if tc else []
    cols += [c for c in ("text", "content", "prompt", "instruction") if c not in cols]
    for c in cols:
        t = row.get(c)
        if isinstance(t, str) and t.strip():
            return "text", t, None
    msgs = row.get("messages") or row.get("conversations")
    if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict):
        rendered = render_messages(msgs)
        if rendered.strip():
            return "messages", None, msgs
    return "unknown", None, None


def _free_gb(path) -> float:
    return shutil.disk_usage(str(path)).free / 1e9


def run_source(spec: dict, stage: Path, token, t0: float, max_hours: float):
    name = spec["source"]
    done_f = stage / f"{name}.done"
    if done_f.exists():
        print(f"[{name}] already done — skip", flush=True)
        return
    if spec.get("pinned"):
        (stage / f"{name}.skipped").write_text(
            json.dumps({"reason": "pinned — not copied by design (plan §10)"}))
        print(f"[{name}] SKIP pinned (plan §10: streamed externally)", flush=True)
        return
    work = Path("/kaggle/working") if Path("/kaggle/working").exists() else stage.parent
    free_gb = _free_gb(work)
    need = spec.get("min_free_gb", 3)
    if free_gb < need:
        (stage / f"{name}.skipped").write_text(
            json.dumps({"reason": f"free {free_gb:.1f}GB < required {need}GB"}))
        print(f"[{name}] SKIP disk ({free_gb:.1f}GB free < {need}GB)", flush=True)
        return

    from datasets import load_dataset
    sdir = stage / name
    sdir.mkdir(exist_ok=True)
    for p in sdir.glob("part-*.jsonl.gz"):  # fresh start on re-runs
        p.unlink()
    t = time.time()
    state = {"rows": 0, "parts": 0, "f": None, "prow": 0, "skipped": 0}

    def emit(row: dict, split_name: str):
        mode, text, msgs = detect(row, spec)
        if mode == "unknown":
            state["skipped"] += 1
            return
        hash_text = text if mode == "text" else render_messages(msgs)
        out = {"uid": f"{name}:{state['rows']}", "source": name,
               "source_repo": spec["repo"], "split": str(split_name),
               "kind": spec["kind"], "license": spec["license"],
               "hash_text": hash_text, "tokens_est": len(hash_text) // 4,
               "flags": []}
        if mode == "text":
            out["text"] = text
        else:
            out["messages"] = msgs
        sd = row.get("source_dataset")
        if isinstance(sd, str) and sd in BENCH_ADJACENT:
            out["flags"].append("benchmark-adjacent")
        for k in PASSTHROUGH:
            v = row.get(k)
            if v is None:
                continue
            if isinstance(v, (str, int, float, bool)):
                out[k] = v
            elif isinstance(v, list) and len(v) <= 20:
                out[k] = v
        if state["f"] is None:
            state["f"] = gzip.open(sdir / f"part-{state['parts']:05}.jsonl.gz", "wt")
            state["prow"] = 0
        state["f"].write(json.dumps(out, ensure_ascii=False) + "\n")
        state["prow"] += 1
        state["rows"] += 1
        if state["prow"] >= 50_000:
            state["f"].close()
            state["parts"] += 1
            state["f"] = None
        # mid-stream disk floor: abort to .partial rather than fill the disk
        if state["rows"] % 5_000 == 0 and _free_gb(sdir) < DISK_FLOOR_GB:
            raise DiskFullError(
                f"free {_free_gb(sdir):.1f}GB < {DISK_FLOOR_GB}GB floor at row {state['rows']}")

    def time_up() -> bool:
        return state["rows"] > 0 and state["rows"] % 5_000 == 0 \
            and time.time() - t0 > max_hours * 3600

    # config-pinned repos (fable-5-premium-v2) can still trip datasets' schema
    # inference; fall back to the generic parquet loader on that file.
    def open_stream():
        try:
            return load_dataset(spec["repo"], config=spec.get("config"),
                                split=spec.get("split", "train"), streaming=True,
                                token=token)
        except Exception as e:  # noqa: BLE001
            cfg = spec.get("config")
            if not cfg:
                raise
            print(f"[{name}] config load failed ({type(e).__name__}); "
                  f"parquet fallback", flush=True)
            # hf:// protocol — the generic parquet loader resolves bare paths
            # against the CWD, not the repo (v2: FileNotFoundError).
            return load_dataset("parquet",
                                data_files={"train":
                                    f"hf://datasets/{spec['repo']}/{cfg}/train.parquet"},
                                split="train", streaming=True, token=token)

    ds = open_stream()
    try:
        if hasattr(ds, "values"):  # DatasetDict: all splits are train data
            for split_name, sub in ds.items():
                for row in sub:
                    emit(row, split_name)
                    if time_up():
                        raise TimeoutError("max-hours between rows")
        else:
            split_name = spec.get("split", "train")
            for row in ds:
                emit(row, split_name)
                if time_up():
                    raise TimeoutError("max-hours between rows")
    except DiskFullError as e:
        (stage / f"{name}.partial").write_text(str(e))
        print(f"[{name}] PARTIAL {e}", flush=True)
        return
    finally:
        if state["f"] is not None:
            state["f"].close()
            state["parts"] += 1
    (stage / f"{name}.done").write_text(json.dumps(
        {"source": name, "rows": state["rows"], "parts": state["parts"],
         "schema_skipped": state["skipped"], "seconds": round(time.time() - t, 1)}))
    print(f"[{name}] done rows={state['rows']} parts={state['parts']} "
          f"skipped={state['skipped']} {time.time() - t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--only", default="", help="comma-separated source subset")
    ap.add_argument("--max-hours", type=float, default=4.0)
    args = ap.parse_args()
    stage = Path(args.stage)
    stage.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    t0 = time.time()
    for spec in SOURCES:
        if only and spec["source"] not in only:
            continue
        if time.time() - t0 > args.max_hours * 3600:
            print("max-hours reached — stopping between sources", flush=True)
            break
        try:
            run_source(spec, stage, token, t0, args.max_hours)
        except Exception as e:  # noqa: BLE001 — one bad source must not kill the run
            (stage / f"{spec['source']}.failed").write_text(f"{type(e).__name__}: {e}")
            print(f"[{spec['source']}] FAILED {type(e).__name__}: {e}", flush=True)
    idx = {}
    for d in sorted(p for p in stage.iterdir() if p.is_dir()):
        idx[d.name] = sorted(p.name for p in d.glob("part-*.jsonl.gz"))
    (stage / "stage_index.json").write_text(json.dumps(idx, indent=1))
    print("stage index:", json.dumps({k: len(v) for k, v in idx.items()}), flush=True)


if __name__ == "__main__":
    main()