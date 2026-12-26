"""Sample from a checkpoint (greedy or nucleus). CPU-friendly; no KV cache
(short generations only — fine for sanity checks and probe spot-tests).

Usage:
  python generate.py --config configs/cell_130m_muon_wsd.json \
      --out /kaggle/working/run1 --tokenizer /kaggle/working/data/tokenizer.json \
      --prompt "def merge_sort" --max-new 64 --temperature 0.8 --top-p 0.9
"""
from __future__ import annotations

import argparse
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

import config as C
import model as M


def load_params(kit, out_dir, ckpt=None):
    latest = ckpt or json.load(open(os.path.join(out_dir, "ckpt_latest.json")))["ckpt"]
    with open(os.path.join(latest, "params.msgpack"), "rb") as f:
        return serialization.msgpack_restore(f.read())


def make_forward(cfg):
    """Closure-captured forward (cfg is a dataclass — not hashable, not a jit arg)."""
    model = M.ForCausalLM(cfg=cfg)

    @jax.jit
    def fwd(params, ids):
        logits, _ = model.apply({"params": params}, ids)
        return logits

    return fwd


def sample_next(logits, temperature, top_k, top_p, rng):
    logits = logits[-1].astype(jnp.float32)
    if temperature <= 0:
        return jnp.argmax(logits)
    logits = logits / temperature
    if top_k and top_k > 0:
        vals, idx = jax.lax.top_k(logits, min(top_k, logits.shape[-1]))
        probs = jax.nn.softmax(vals, axis=-1)
        pick = jax.random.categorical(rng, jnp.log(probs + 1e-20))
        return idx[pick]
    if top_p and 0 < top_p < 1:
        sorted_idx = jnp.argsort(logits)[::-1]
        sorted_logits = logits[sorted_idx]
        probs = jax.nn.softmax(sorted_logits, axis=-1)
        cum = jnp.cumsum(probs)
        nucleus_mask = cum - probs <= top_p
        sorted_probs = probs * nucleus_mask
        pick = jax.random.categorical(rng, jnp.log(sorted_probs + 1e-20))
        return sorted_idx[pick]
    probs = jax.nn.softmax(logits, axis=-1)
    return jax.random.categorical(rng, jnp.log(probs + 1e-20))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=1, help="number of samples")
    args = ap.parse_args()

    kit = C.KitConfig.load(args.config)
    params = load_params(kit, args.out, args.ckpt)
    fwd = make_forward(kit.model)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)

    rng = np.random.default_rng(args.seed)
    for i in range(args.n):
        ids = tok.encode(args.prompt, add_special_tokens=False).ids if args.prompt else []
        ids = jnp.asarray([ids], dtype=jnp.int32)
        cur = ids
        generated = list(ids[0])
        for _ in range(args.max_new):
            logits = fwd(params, cur)
            nxt = int(sample_next(logits, args.temperature, args.top_k, args.top_p,
                                  jax.random.PRNGKey(int(rng.integers(2**31)))))
            generated.append(nxt)
            cur = jnp.asarray([generated], dtype=jnp.int32)
        print(f"--- sample {i} ---")
        print(tok.decode(generated))


if __name__ == "__main__":
    main()