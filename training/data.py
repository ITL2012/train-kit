"""Data pipeline: source registry, mixing with general-text floor, tokenizer,
streaming -> packed uint16 shards on disk, source-weighted batch sampling.

Source specs are BEST-GUESS from HF cards (audit 2026-12-22). Verify columns /
config names with inspect_sources.py BEFORE any large download — cards change.

Disk reality on Kaggle: 20 GB persistent /kaggle/working shared with
checkpoints. cache_budget_gb caps packed shards. Trillion-token sources are
streamed and sampled, never fully downloaded.
"""
from __future__ import annotations

import json
import os
import sys
import math
import itertools
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

# kind: "text" = raw text column; "pretok-gpt2" = token ids (GPT-2 BPE),
#       requires detokenize->retokenize into the kit tokenizer.
SOURCES: Dict[str, dict] = {
    "fineweb-edu": dict(
        repo="HuggingFaceFW/fineweb-edu", config="sample-100BT", split="train",
        kind="text", text_col="text", class_name="general", general_frac=1.0,
        note="edu-scored web; cards warn threshold>3 hurts HellaSwag/PIQA — default sample"),
    "fineweb": dict(
        repo="HuggingFaceFW/fineweb", config="sample-100BT", split="train",
        kind="text", text_col="text", class_name="general", general_frac=1.0),
    "ultra-fineweb": dict(
        repo="openbmb/Ultra-FineWeb", config=None, split="train",
        kind="text", text_col="text", class_name="general", general_frac=1.0,
        note="verification-filtered; MiniCPM4/5 core pretraining corpus"),
    "wikipedia": dict(
        repo="wikimedia/wikipedia", config="20231101.en", split="train",
        kind="text", text_col="text", class_name="reference", general_frac=1.0),
    "kapcode": dict(
        repo="kaptaan45/KapCode-1B", config=None, split="train",
        kind="text", text_col="text", class_name="code", general_frac=0.15,
        note="sub-1B-targeted: code 35% + docs 20% + fn-level 20% + FineWeb-HQ 15% + math 10%; FIM-packed @4096"),
    "nemotron-cc-code": dict(
        repo="nvidia/Nemotron-CC-Code-v1", config=None, split="train",
        kind="text", text_col="text", class_name="code", general_frac=0.0),
    "megamath": dict(
        repo="LLM360/MegaMath", config=None, split="train",
        kind="text", text_col="text", class_name="math", general_frac=0.0,
        note="+15-20% on 10 benchmarks for Llama-3.2-1B/3B"),
    "openwebmath": dict(
        repo="open-web-math/open-web-math", config=None, split="train",
        kind="text", text_col="text", class_name="math", general_frac=0.0),
    "crisp": dict(
        repo="juliannunezb/crisp-128b", config=None, split="train",
        kind="pretok-gpt2", class_name="mixed-nested", general_frac=0.54,
        note="pre-tokenized GPT-2 BPE, nested-sampleable; internal mix FE34/SC19/FW10/peS2o10/OWM8/FM7; built for 0.3-3B models"),
    # --- added 2026-12-23 (audit: new-decade CPT-grade corpus sweep) ---
    "ultra-data-math": dict(
        repo="openbmb/UltraData-Math", config=None, split="train",
        kind="text", text_col="text", class_name="math", general_frac=0.0,
        note="290B+ tok math CPT (L1 170.5B web / L2 33.7B selected / L3 88B refined); "
             "measured on MiniCPM-1.2B: MATH500 37.02 (+3.62 vs Nemotron-CC-4plus), GSM8K 61.79 (+3.34); apache-2.0; "
             "tier configs are best-guess — inspect before download"),
    "nemotron-cc-math": dict(
        repo="nvidia/Nemotron-CC-Math-v1", config=None, split="train",
        kind="text", text_col="text", class_name="math", general_frac=0.0,
        note="4plus split standard baseline; UltraData-Math beats it at equal budget (see above)"),
    "nate-base": dict(
        repo="arvedo/nate-base-v2", config=None, split="train",
        kind="text", text_col="text", class_name="mixed", general_frac=0.5,
        note="4.2B tok multilingual/STEM/code/reasoning CPT built for a compact 1.8B PLE model; "
             "permissive (ODC-By/Apache/MIT/CC); d1_score column filters judged rows (37.8%) vs pre-curated (62.2%); "
             "text col name best-guess — inspect"),
    # --- user's own corpora (dedup-priority sources for small-model-corpus-v1) ---
    "v10.3": dict(
        repo="superisaac1262/frontier-distillation-v10.3", config=None, split="train",
        kind="text", text_col="text", class_name="trajectory", general_frac=0.0,
        note="frontier-distillation corpus, public; 310K rows; proven to stream "
             "end-to-end from Kaggle unthrottled (corpus-merge v1: 540s) — the "
             "large HF corpora above throttle to ~400 tok/s unauthenticated, so "
             "use this for fast pipeline validation"),
    # --- thinking-mode: mega-corpus reasoning/thinking traces (PENDING) ---
    "mega-traces": dict(
        repo="superisaac1262/mega-corpus-v1", config=None, split="train",
        kind="text", text_col="text", class_name="reasoning", general_frac=0.0,
        note="PENDING — mega-corpus-v1 kernel (isaacleiderisaac/mega-corpus-v1) emits "
             "reasoning/thinking traces to this HF dataset; nothing committed yet, so "
             "this source 404s until the kernel finishes. Registered for the thinking-"
             "mode recipe; run inspect_source('mega-traces') to confirm schema/columns "
             "before wiring it into a mix."),
}


def load_streaming(source: str, **kw):
    from datasets import load_dataset
    spec = SOURCES[source]
    return load_dataset(spec["repo"], spec.get("config"),
                        split=spec.get("split", "train"), streaming=True, **kw)


def inspect_source(source: str, n: int = 2) -> dict:
    """Print schema + first rows so column names/configs can be verified."""
    ds = load_streaming(source)
    first = next(iter(ds))
    out = {"keys": list(first.keys()), "sample": {}}
    for k, v in first.items():
        sv = str(v)
        out["sample"][k] = sv[:200] + ("..." if len(sv) > 200 else "")
    return out


# ---------------------------------------------------------------- tokenizer

def train_tokenizer(text_iter: Iterator[str], vocab_size: int, sample_chars: int,
                    out_path: str) -> None:
    """Byte-level BPE (GPT-2 style) trained on a char-budget sample. No special
    tokens: packed shards carry no EOS between docs (standard from-scratch practice)."""
    from tokenizers import Tokenizer, decoders
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer
    buf, texts = [], 0
    for t in text_iter:
        buf.append(t)
        texts += len(t)
        if texts >= sample_chars:
            break
    tok = Tokenizer(BPE())
    # NOTE: tokenizers >=0.22 defaults add_prefix_space=True; GPT-2-style packed
    # training wants False (no artificial leading space at doc starts).
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()  # required: strips Ġ byte-level markers on decode
    trainer = BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=[])
    tok.train_from_iterator(buf, trainer=trainer)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tok.save(out_path)


def load_tokenizer(path: Optional[str]):
    from tokenizers import Tokenizer
    if not path:
        raise ValueError("tokenizer path required (train one with train_tokenizer)")
    return Tokenizer.from_file(path)


# ---------------------------------------------------------------- mixing

def build_mix_plans(mix: Dict[str, float], total_tokens: float, general_floor: float):
    """Per-source token budgets + general-text floor check. Raises with numbers."""
    if abs(sum(mix.values()) - 1.0) > 1e-6:
        raise ValueError(f"mix weights must sum to 1.0, got {sum(mix.values())}")
    plans, general = [], 0.0
    for src, w in mix.items():
        if src not in SOURCES:
            raise KeyError(f"unknown source {src}; registered: {sorted(SOURCES)}")
        gf = SOURCES[src].get("general_frac", 0.0)
        general += w * gf
        plans.append(dict(source=src, weight=w, tokens=int(w * total_tokens)))
    if general < general_floor:
        raise ValueError(
            f"mix general-text share {general:.1%} < floor {general_floor:.1%} "
            f"(raise fineweb-edu/fineweb/ultra-fineweb weights)")
    return plans, general


# ---------------------------------------------------------------- packing

SHARD_TOKENS = 4_000_000  # ~8 MB per uint16 shard


def _shard_dtype(vocab_size: int) -> np.dtype:
    if vocab_size <= 65536:
        return np.uint16
    return np.uint32


def pack_source(source: str, tokenizer, n_tokens: int, out_dir: str,
                cache_budget_gb: float, batch_size: int = 256) -> List[str]:
    """Stream a source, tokenize, pack into uint16 .npy shards. Stops at
    n_tokens or the remaining cache budget. Returns shard paths."""
    spec = SOURCES[source]
    os.makedirs(out_dir, exist_ok=True)
    dtype = _shard_dtype(tokenizer.get_vocab_size())
    budget_bytes = cache_budget_gb * 1e9
    used = sum(os.path.getsize(os.path.join(out_dir, f))
               for f in os.listdir(out_dir) if f.endswith(".npy")) if os.path.isdir(out_dir) else 0

    shards: List[str] = []
    buf = []
    shard_i = 0

    def flush():
        nonlocal buf, shard_i, used
        if not buf:
            return
        arr = np.array(buf, dtype=dtype)
        path = os.path.join(out_dir, f"shard_{shard_i:05d}.npy")
        np.save(path, arr)
        shards.append(path)
        used += arr.nbytes
        buf = []
        shard_i += 1

    produced = 0
    if spec["kind"] == "text":
        # DIRECT iteration + inline tokenize — NOT ds.map(batched=True).
        # Streaming .map() with batching is pathologically slow (~100-400
        # tok/s): three 7200s pack timeouts (fineweb 12M/3M, v10.3 1M). Direct
        # iteration streams at source speed (v10.3: 574 rows/s in corpus-merge;
        # the pretok-gpt2 branch and the tokenizer trainer already do this).
        ds = load_streaming(source)
        col = spec["text_col"]
        last_log = 0
        for ex in ds:
            t = ex.get(col)
            if not t:
                continue
            ids = tokenizer.encode(t, add_special_tokens=False).ids
            buf.extend(ids)
            produced += len(ids)
            if produced - last_log >= 200_000:
                last_log = produced
                print(f"[pack:{source}] {produced:,}/{n_tokens:,} tokens", flush=True)
            if len(buf) >= SHARD_TOKENS:
                flush()
            if produced >= n_tokens or used >= budget_bytes:
                break
    elif spec["kind"] == "pretok-gpt2":
        # detokenize GPT-2 BPE ids -> text, then re-tokenize with kit tokenizer
        try:
            from transformers import GPT2TokenizerFast
        except ImportError as e:
            raise ImportError(
                "crisp is pre-tokenized GPT-2 BPE; install transformers (or point "
                "--tokenizer at a GPT-2-compatible tokenizer) to use it") from e
        gpt2 = GPT2TokenizerFast.from_pretrained("gpt2")
        ds = load_streaming(source)
        for ex in ds:
            col = spec.get("tokens_col", "input_ids")
            text = gpt2.decode(ex[col])
            buf.extend(tokenizer.encode(text, add_special_tokens=False).ids)
            produced += 1
            if len(buf) >= SHARD_TOKENS:
                flush()
            if produced >= n_tokens or used >= budget_bytes:
                break
    else:
        raise ValueError(f"unknown kind {spec['kind']}")
    flush()
    return shards


# ---------------------------------------------------------------- dataset

class PackedDataset:
    """Source-weighted random batches from packed shards.

    Shards live at <cache_dir>/tokens/<source>/shard_*.npy. Each batch draws a
    source by mix weight, then a uniform shard/offset. Eval shards (frac held
    out per source) are excluded from training draws.
    """

    def __init__(self, cache_dir: str, seq_len: int, mix: Dict[str, float],
                 eval_frac: float = 0.005, synthetic: bool = False,
                 synthetic_vocab: int = 32000):
        self.seq_len = seq_len
        self.synthetic = synthetic
        self.sources: Dict[str, List[str]] = {}
        self.eval_sources: Dict[str, List[str]] = {}
        self._eval_i = 0
        self._mmap_eval: Dict[str, list] = {}
        if synthetic:
            # train.py fills self._synth with rng-generated shards
            self.sources = {s: ["synthetic"] for s in mix}
            self._synth = {s: None for s in mix}
            self._synth_vocab = synthetic_vocab
        else:
            tok_root = os.path.join(cache_dir, "tokens")
            for src in mix:
                d = os.path.join(tok_root, src)
                if not os.path.isdir(d):
                    continue
                shards = sorted(os.path.join(d, f) for f in os.listdir(d)
                                if f.startswith("shard_") and f.endswith(".npy"))
                n_eval = max(1, int(len(shards) * eval_frac)) if (eval_frac > 0 and shards) else 0
                self.eval_sources[src] = shards[-n_eval:] if n_eval else []
                self.sources[src] = (shards[:-n_eval]
                                     if n_eval and len(shards) > n_eval else shards)
        if not self.sources:
            raise FileNotFoundError(f"no packed shards under {tok_root}; run data prep first")
        # weights renormalized over available sources
        tot = sum(mix.get(s, 0) for s in self.sources)
        self.weights = {s: mix.get(s, 0) / tot for s in self.sources}
        self._names = list(self.weights)
        self._cum = np.cumsum([self.weights[s] for s in self._names])
        self._mmap = {}

    def synth_shard(self, src: str, shape):
        import zlib
        rng = np.random.default_rng(zlib.crc32(src.encode()) % (2**31))
        return rng.integers(0, self._synth_vocab, size=shape, dtype=np.uint16)

    def _get(self, src: str) -> np.ndarray:
        if self.synthetic:
            if self._synth[src] is None:
                self._synth[src] = self.synth_shard(src, (SHARD_TOKENS,))
            return self._synth[src]
        if src not in self._mmap:
            self._mmap[src] = [np.load(p, mmap_mode="r") for p in self.sources[src]]
        return self._mmap[src]  # list; caller picks

    def get_batch(self, rng: np.random.Generator, b: int, s: Optional[int] = None):
        """Returns (input_ids (b, s), labels (b, s)) as int32 arrays."""
        s = s or self.seq_len
        src = self._names[rng.choice(len(self._names), p=self._cum)]
        shards = self._get(src)
        if isinstance(shards, list):
            shard = shards[rng.integers(len(shards))]
        else:
            shard = shards
        n = len(shard)
        if n < b * (s + 1):
            raise ValueError(f"shard for {src} has {n} tokens < b*(seq_len+1)")
        off = rng.integers(0, n - b * (s + 1))
        ids = np.asarray(shard[off:off + b * (s + 1)], dtype=np.int32).reshape(b, s + 1)
        return ids[:, :-1], ids[:, 1:]

    def get_eval_batch(self, rng: np.random.Generator, b: int, s: Optional[int] = None):
        """Round-robin over held-out shards (falls back to train shards)."""
        s = s or self.seq_len
        src = self._names[self._eval_i % len(self._names)]
        self._eval_i += 1
        if self.synthetic:
            shard = self.synth_shard(src, (SHARD_TOKENS,))
        else:
            pool = self.eval_sources.get(src) or self.sources[src]
            if src not in self._mmap_eval:
                self._mmap_eval[src] = [np.load(p, mmap_mode="r") for p in pool]
            shard = self._mmap_eval[src][0]
        n = len(shard)
        if n < b * (s + 1):
            raise ValueError(f"eval shard for {src} has {n} tokens < b*(seq_len+1)")
        ids = np.asarray(shard[:b * (s + 1)], dtype=np.int32).reshape(b, s + 1)
        return ids[:, :-1], ids[:, 1:]


def write_eval_split(cache_dir: str, eval_frac: float = 0.005) -> None:
    """No-op helper: eval split is handled at dataset load (held-out shards)."""
    pass


# ---------------------------------------------------------------- prep CLI

def iter_source_texts(source: str) -> Iterator[str]:
    """Yield raw text strings from a 'text'-kind source (for tokenizer training)."""
    spec = SOURCES[source]
    if spec["kind"] != "text":
        raise ValueError(f"{source} is kind={spec['kind']}; pick a text source for tokenizer training")
    ds = load_streaming(source)
    col = spec["text_col"]
    for ex in ds:
        t = ex.get(col)
        if t:
            yield t


def main():
    import argparse
    ap = argparse.ArgumentParser(description="data prep: inspect sources, train tokenizer, pack mix")
    ap.add_argument("--config", help="kit config json (uses its data section)")
    ap.add_argument("--inspect", nargs="*", default=None, help="inspect named sources (all if no names)")
    ap.add_argument("--pack", action="store_true", help="train tokenizer (if needed) + pack mix")
    args = ap.parse_args()

    if args.inspect is not None:
        from inspect_sources import hub_meta
        for s in (args.inspect or sorted(SOURCES)):
            spec = SOURCES.get(s)
            if not spec:
                print(f"== {s}: NOT REGISTERED (known: {sorted(SOURCES)})")
                continue
            print(f"\n===== {s} ({spec['repo']}) =====  hub: {hub_meta(s)}")
            try:
                info = inspect_source(s)
                print(f"  keys: {info['keys']}")
                for k, v in info["sample"].items():
                    print(f"    {k}: {v[:160]}")
            except Exception as e:
                print(f"  STREAM ERROR: {str(e)[:200]}  (wrong config name or private/gated?)")
        return

    if args.pack:
        import config as C
        kit = C.KitConfig.load(args.config)
        dc = kit.data
        os.makedirs(dc.cache_dir, exist_ok=True)
        tok_path = dc.tokenizer or os.path.join(dc.cache_dir, "tokenizer.json")
        if not os.path.exists(tok_path):
            backbone = max(dc.mix, key=dc.mix.get)
            if SOURCES[backbone]["kind"] != "text":
                raise ValueError(f"backbone {backbone} is not text-kind; set data.tokenizer to an existing tokenizer.json")
            print(f"[tok] training {dc.tokenizer_vocab}-vocab byte-level BPE on "
                  f"{dc.tokenizer_sample_chars/1e6:.0f}M chars from {backbone} ...")
            train_tokenizer(iter_source_texts(backbone), dc.tokenizer_vocab,
                            dc.tokenizer_sample_chars, tok_path)
            print(f"[tok] saved {tok_path}")
        tok = load_tokenizer(tok_path)
        print(f"[tok] vocab={tok.get_vocab_size()}")
        plans, general = build_mix_plans(dc.mix, dc.total_tokens, dc.general_floor)
        print(f"[mix] general-text share {general:.1%} (floor {dc.general_floor:.1%}); "
              f"total {dc.total_tokens/1e9:.2f}B tokens")
        for p in plans:
            out = os.path.join(dc.cache_dir, "tokens", p["source"])
            print(f"[pack] {p['source']}: {p['tokens']:,} tokens -> {out}")
            shards = pack_source(p["source"], tok, p["tokens"], out, dc.cache_budget_gb)
            print(f"[pack]   {len(shards)} shards")
        # v8 lesson: HF datasets streaming leaves non-daemon prefetch threads;
        # after a long pack they can wedge interpreter shutdown (v8: pack
        # finished 1M tokens in ~2s, then an Errno-9 retry loop hung exit for
        # 90 min until the watchdog SIGKILLed it). Shards are on disk and
        # flushed — force-exit instead of waiting on those threads.
        sys.stdout.flush()
        os._exit(0)

    raise SystemExit("nothing to do: pass --inspect and/or --pack --config <json>")


if __name__ == "__main__":
    main()