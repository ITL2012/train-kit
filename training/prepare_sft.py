"""A3 SFT data prep: frontier corpora -> chat-template packed shards with
assistant-span loss masking.

Sources (audit 2026-12-22):
  - v10.3  superisaac1262/frontier-distillation-v10.3 — PUBLIC. 309,981 public
    rows / 984.4M tokens (chars/4). Dialog/trajectory format with
    SYSTEM/USER/ASSISTANT/TOOL blocks. 69.2% coding tokens.
  - v2     superisaac1262/frontier-dataset-v2 — PRIVATE (needs HF_TOKEN).
    Judge-filtered successor; selected core 427,594 rows / 1.149B tokens.
    Train from the hub checkpoints, NOT the local pre-scoring parquet.

Field names / block markers are BEST-GUESS from the cards — run --inspect
first and adjust --field-map if needed.

Contamination: when carving eval probes, exclude benchmark-derived sources
(openai/gsm8k, meta-math/MetaMathQA, open-r1/OpenR1-Math-220k,
open-r1/codeforces-cots) and the v10.3 MODERATE_RISK source_ids.

Output: <out>/shard_XXXXX.npz  {"input_ids": uint16(N,), "labels": uint16(N,)}
Label sentinel = vocab_size (SFTDataset maps it to -100). Packed across rows
(no EOS between rows; rows are turn-complete).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Iterator, List, Optional, Tuple

import numpy as np

REPOS = {
    "v10.3": dict(repo="superisaac1262/frontier-distillation-v10.3", private=False,
                  split="train", fmt="blocks"),
    "v2": dict(repo="superisaac1262/frontier-dataset-v2", private=True,
               split="train", fmt="blocks"),
    # --- added 2026-12-23: new frontier-distillation SFT sources (audit 2026-12) ---
    # All messages/conversations format -> template "auto"/"chatml". Field names
    # BEST-GUESS from cards; run --inspect first.
    "solace": dict(repo="Solstice-AI/Solace-1.0-Omni", private=False,
                   split="train", fmt="messages",
                   note="multi-teacher 2026 frontier synthetic (GLM-5.2/Fable-5/Mythos-5/GPT-5.6-Sol/DSv4/Qwen3.8-Max/Kimi-K3); apache-2.0"),
    "aai-sft": dict(repo="ricdomolm/aai-open-sft-v0", private=False,
                    split=None, fmt="messages",   # None = all benchmark splits (all train data)
                    note="438,850 rows / 7.3B tok; tasks synth (DSv4.1-Flash), trajectories Nemotron-3.5-Super; decontaminated vs 8 benchmarks"),
    "fable5-premium-v2": dict(repo="saidutta69/fable-5-premium-v2", private=False,
                              split="train", fmt="messages",
                              note="100K agent traces, avg quality 0.966; MIT; teachers Fable-5/GPT-5.5/Gemini-3.1-Pro/Grok-4/Mythos-5/Qwen3.7-Max"),
    "fable52-max": dict(repo="KeremTT/FABLE-5.2-MAX-DATABASE", private=False,
                        split="train", fmt="messages",
                        note="v2 Dec-2026: 2.04M rows, 12 categories, EN+TR; permissive open + verified synthetic tasks; license 'other' — check before commercial"),
}

# Best-guess block markers in v10.3 row text (verify with --inspect)
BLOCK_RE = re.compile(r"(?m)^\s*(SYSTEM|USER|ASSISTANT|TOOL)\s*:\s*")

DEFAULT_FIELD_MAP = {"text": "text", "id": "candidate_id", "source": "source_id"}


ROLE_MAP = {"gpt": "assistant", "to": "assistant", "assistant": "assistant",
            "human": "user", "user": "user", "system": "system", "tool": "tool"}


def render_messages(row: dict, loss_spans: Tuple[str, ...]) -> Tuple[str, List[bool]]:
    """messages: [{role, content}] or conversations: [{from, value}] ->
    (text, per-char loss mask) as <|im_start|> chatml. Returns ("", []) when
    the row has no usable conversation structure."""
    msgs = row.get("messages") or row.get("conversations") or []
    if not msgs or not isinstance(msgs, list) or not isinstance(msgs[0], dict):
        return "", []
    role_key = "role" if "role" in msgs[0] else ("from" if "from" in msgs[0] else None)
    content_key = "content" if "content" in msgs[0] else ("value" if "value" in msgs[0] else None)
    if not role_key or not content_key:
        return "", []
    out, mask = [], []
    for m in msgs:
        raw_role = str(m.get(role_key, "")).lower()
        role = ROLE_MAP.get(raw_role, raw_role)
        content = str(m.get(content_key, "") or "")
        if not content:
            continue
        seg = f"<|im_start|>{role}\n{content}<|im_end|>\n"
        out.append(seg)
        mask.extend([role in loss_spans] * len(seg))
    return "".join(out), mask


def render_row(row: dict, field_map: dict, template: str = "auto",
               loss_spans: Tuple[str, ...] = ("assistant",)) -> Tuple[str, List[bool]]:
    """Return (text, per-char loss mask).
    'auto'   : messages/conversations rows -> chatml; else native blocks.
    'blocks' : keeps the native SYSTEM/USER/ASSISTANT/TOOL markers verbatim.
    'chatml' : force messages rendering (empty if the row has none)."""
    if template in ("auto", "chatml"):
        text, mask = render_messages(row, loss_spans)
        if text:
            return text, mask
        if template == "chatml":
            return "", []
    text = row.get(field_map["text"], "")
    if not text:
        return "", []
    if template == "blocks":
        # split into (role, content) spans, keep markers verbatim, mask per role
        parts = BLOCK_RE.split(text)
        # parts: [pre, role1, content1, role2, content2, ...]
        out, mask = [], []
        pre = parts[0]
        if pre.strip():
            out.append(pre)
            mask.extend([False] * len(pre))
        i = 1
        while i < len(parts) - 1:
            role, content = parts[i], parts[i + 1]
            seg = f"{role.upper()}: {content}"
            out.append(seg)
            keep = role.lower() in loss_spans
            mask.extend([keep] * len(seg))
            i += 2
        return "".join(out), mask
    raise ValueError(f"unknown template {template}")


def iter_rows(which: str, field_map: dict, limit: Optional[int] = None) -> Iterator[dict]:
    from datasets import load_dataset
    spec = REPOS[which]
    token = os.environ.get("HF_TOKEN") or None
    split = spec.get("split", "train")
    ds = load_dataset(spec["repo"], split=split, streaming=True, token=token)
    n = 0
    if hasattr(ds, "values"):          # DatasetDict (split=None): all splits are train data
        for sub in ds.values():
            for row in sub:
                yield row
                n += 1
                if limit and n >= limit:
                    return
    else:
        for row in ds:
            yield row
            n += 1
            if limit and n >= limit:
                return


def inspect(which: str, n: int = 1):
    from datasets import load_dataset
    spec = REPOS[which]
    token = os.environ.get("HF_TOKEN") or None
    split = spec.get("split", "train")
    ds = load_dataset(spec["repo"], split=split, streaming=True, token=token)
    if hasattr(ds, "values"):
        print("splits:", list(ds.keys()))
        ds = next(iter(ds.values()))
    for i, row in enumerate(ds):
        if i >= n:
            break
        print(f"--- {which} row {i} ---")
        for k, v in row.items():
            sv = str(v)
            print(f"  {k}: {sv[:300]}{'...' if len(sv) > 300 else ''}")


SHARD_TOKENS = 4_000_000


def pack(which: str, tokenizer, out_dir: str, template: str, loss_spans: Tuple[str, ...],
         field_map: dict, limit: Optional[int], vocab_size: int):
    os.makedirs(out_dir, exist_ok=True)
    sentinel = vocab_size  # label mask sentinel (< 65536 enforced by caller)
    if sentinel >= 65535:
        raise ValueError(f"vocab_size {vocab_size} too large for uint16 label sentinel")

    buf_ids: List[int] = []
    buf_mask: List[bool] = []
    shard_i = 0

    def flush():
        nonlocal buf_ids, buf_mask, shard_i
        if not buf_ids:
            return
        path = os.path.join(out_dir, f"shard_{shard_i:05d}.npz")
        np.savez_compressed(
            path,
            input_ids=np.array(buf_ids, dtype=np.uint16),
            labels=np.array([sentinel if not m else t for t, m in zip(buf_ids, buf_mask)],
                            dtype=np.uint16),
        )
        shard_i += 1
        buf_ids, buf_mask = [], []

    rows = 0
    for row in iter_rows(which, field_map, limit):
        text, mask = render_row(row, field_map, template, loss_spans)
        if not text:
            continue
        enc = tokenizer.encode(text, add_special_tokens=False)
        ids = enc.ids
        # char-level mask -> token-level mask via per-token char offsets:
        # a token is in the loss span if ANY of its chars is an assistant char
        # (a token straddling the prompt/response boundary counts as loss).
        if len(enc.offsets) != len(ids):
            raise ValueError(f"{which}: tokenizer offsets ({len(enc.offsets)}) != ids ({len(ids)}) — "
                             "cannot build token mask; check pre-tokenizer")
        tok_mask = [any(mask[s:e]) for s, e in enc.offsets]
        buf_ids.extend(ids)
        buf_mask.extend(tok_mask)
        rows += 1
        while len(buf_ids) >= SHARD_TOKENS:
            flush()
    flush()
    print(f"[pack] {which}: {rows} rows -> {shard_i} shards in {out_dir}")


class SFTDataset:
    """Uniform-weight sampling over packed SFT shards; sentinel -> -100."""

    def __init__(self, sft_dir: str, seq_len: int):
        self.seq_len = seq_len
        self.shards = sorted(os.path.join(sft_dir, f) for f in os.listdir(sft_dir)
                             if f.startswith("shard_") and f.endswith(".npz"))
        if not self.shards:
            raise FileNotFoundError(f"no SFT shards under {sft_dir}")
        self._cache = {}

    def _load(self, i):
        if i not in self._cache:
            d = np.load(self.shards[i])
            self._cache[i] = (d["input_ids"], d["labels"])
            if len(self._cache) > 4:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[i]

    def get_batch(self, rng: np.random.Generator, b: int, s: Optional[int] = None):
        s = s or self.seq_len
        i = rng.integers(len(self.shards))
        ids, labels = self._load(i)
        n = len(ids)
        if n < b * (s + 1):
            raise ValueError("SFT shard too small for batch")
        off = rng.integers(0, n - b * (s + 1))
        chunk = slice(off, off + b * (s + 1))
        seq_ids = np.asarray(ids[chunk], dtype=np.int32).reshape(b, s + 1)
        seq_lab = np.asarray(labels[chunk], dtype=np.int32).reshape(b, s + 1)
        seq_lab = np.where(seq_lab >= 65535 - 1, -100, seq_lab)  # sentinel -> -100
        return seq_ids[:, :-1], seq_lab[:, 1:]

    def get_eval_batch(self, rng, b, s=None):
        return self.get_batch(np.random.default_rng(12345), b, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=list(REPOS) + ["both"], default="v10.3")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", default="auto",
                    choices=["auto", "blocks", "chatml"],
                    help="auto: messages rows -> chatml, text rows -> blocks")
    ap.add_argument("--loss-spans", default="assistant",
                    help="comma list: assistant,tool")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--inspect-which", default="v10.3")
    ap.add_argument("--field-map", default="",
                    help='JSON dict overriding default field names, e.g. \'{"text": "content"}\'')
    args = ap.parse_args()

    if args.inspect:
        inspect(args.inspect_which)
        return

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    vocab = tok.get_vocab_size()
    loss_spans = tuple(x.strip() for x in args.loss_spans.split(","))
    field_map = dict(DEFAULT_FIELD_MAP)
    if args.field_map:
        field_map.update(json.loads(args.field_map))
    whiches = list(REPOS) if args.which == "both" else [args.which]
    for which in whiches:
        sub = os.path.join(args.out, which)
        pack(which, tok, sub, args.template, loss_spans, field_map,
             args.limit or None, vocab)


if __name__ == "__main__":
    main()