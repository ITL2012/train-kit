"""Batch probe generation + scoring for from-scratch checkpoints (no ollama).

Reads probes.jsonl (same schema as ../probes.example.jsonl), generates one
completion per probe from a kit checkpoint, scores with the check kit's
substring scorer, writes results.json + completions.jsonl + a summary that
../probe_eval.py's report format mirrors.

For paired A/B comparisons (cell vs baseline), run twice with different --out
dirs and diff the results.json files — promotion rule (final plan §0):
> +5pp on >= 300 paired probes, replicated at a second scale.

Usage:
  python probe_gen.py --config configs/cell_130m_muon_wsd.json \
      --out /kaggle/working/run1 --tokenizer /kaggle/working/data/tokenizer.json \
      --probes ../probes.example.jsonl --max-new 128 [--temperature 0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import config as C
import generate as G

# check kit lives one level up
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
try:
    from probe_eval import score as score_probe
except Exception:  # pragma: no cover
    def score_probe(expected_list, completion):
        c = completion.lower()
        return any(str(e).lower() in c for e in expected_list)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, help="run dir with ckpt_latest.json")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    kit = C.KitConfig.load(args.config)
    params = G.load_params(kit, args.out, args.ckpt)
    fwd = G.make_forward(kit.model)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)

    probes = [json.loads(l) for l in open(args.probes) if l.strip()]
    if args.limit:
        probes = probes[:args.limit]

    rng = np.random.default_rng(0)
    results, completions = {}, []
    t0 = time.time()
    for i, p in enumerate(probes):
        ids = tok.encode(p["prompt"], add_special_tokens=False).ids
        cur = jnp.asarray([ids], dtype=jnp.int32)
        generated = list(ids)
        for _ in range(args.max_new):
            logits = fwd(params, cur)
            nxt = int(G.sample_next(logits, args.temperature, 0, args.top_p,
                                    jax.random.PRNGKey(int(rng.integers(2**31)))))
            generated.append(nxt)
            cur = jnp.asarray([generated], dtype=jnp.int32)
        text = tok.decode(generated)
        ok = score_probe(p.get("expected", []), text)
        results[p["id"]] = {"score": ok, "type": p.get("type", "?"),
                            "completion": text[:2000]}
        completions.append({"id": p["id"], "completion": text, "score": ok})
        if (i + 1) % 25 == 0:
            print(f"[probe] {i+1}/{len(probes)} acc={np.mean([r['score'] for r in results.values()]):.1%} "
                  f"({(time.time()-t0)/60:.1f} min)", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    with open(os.path.join(args.out, "completions.jsonl"), "w") as f:
        for c in completions:
            f.write(json.dumps(c) + "\n")

    n = len(results)
    acc = float(np.mean([r["score"] for r in results.values()])) if n else 0.0
    by_type = {}
    for r in results.values():
        by_type.setdefault(r["type"], []).append(r["score"])
    summary = {"n_probes": n, "accuracy": acc,
               "by_type": {k: float(np.mean(v)) for k, v in by_type.items()},
               "wall_min": round((time.time() - t0) / 60, 1)}
    with open(os.path.join(args.out, "probe_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()