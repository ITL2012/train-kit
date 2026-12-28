"""Training loop — Kaggle TPU v5e-8 (8 chips) or any JAX device count.

- Pure data-parallel SPMD: params replicated, batch sharded on the 'data' axis.
- fp32 master weights; compute precision via jax_default_matmul_precision
  ("bfloat16" on TPU — the AMP-equivalent pattern the Tot-360M anchor used).
- Checkpoint/resume via flax msgpack; retains the last K checkpoints (20 GB
  disk is shared with the data cache); session time guard saves + exits 0 so a
  Kaggle restart resumes cleanly.
- Logs step/ce/z/aux/lr-phase/tok-per-s/est-MFU to stdout + metrics.jsonl.

Usage:
  python train.py --config configs/cell_130m_muon_wsd.json \
      --data-dir /kaggle/working/data --out /kaggle/working/run1 \
      [--resume] [--synthetic] [--max-hours 8.5]

  --synthetic: random-token smoke mode (no downloads) for CI/CPU validation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import serialization
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding

import config as C
import model as M
import optim as O
import schedule as S
import data as D
import runinfo


def save_ckpt(out_dir, step, params, opt_state, meta, keep):
    d = os.path.join(out_dir, f"ckpt_{step:08d}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "params.msgpack"), "wb") as f:
        f.write(serialization.msgpack_serialize(params))
    with open(os.path.join(d, "opt.msgpack"), "wb") as f:
        f.write(serialization.msgpack_serialize(opt_state))
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"step": step, **meta}, f, indent=2)
    with open(os.path.join(out_dir, "ckpt_latest.json"), "w") as f:
        json.dump({"ckpt": d, "step": step}, f)
    # prune old checkpoints, keep the newest `keep`
    ckpts = sorted(x for x in os.listdir(out_dir)
                   if x.startswith("ckpt_") and os.path.isdir(os.path.join(out_dir, x)))
    for old in ckpts[:-keep] if keep > 0 else []:
        import shutil
        shutil.rmtree(os.path.join(out_dir, old), ignore_errors=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", default="",
                    help="override the config's data.cache_dir (packed-shard root)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--synthetic", action="store_true",
                    help="random-token smoke mode (no data downloads)")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="session guard; default = TrainConfig.max_hours")
    ap.add_argument("--sft-dir", default="",
                    help="packed SFT shards (prepare_sft.py); trains SFT mode instead of CPT")
    ap.add_argument("--faulthandler-after", type=float, default=None,
                    help="dump all thread stacks + exit after N seconds (hang diagnosis)")
    args = ap.parse_args()
    if args.faulthandler_after:
        import faulthandler
        faulthandler.dump_traceback_later(args.faulthandler_after, exit=True)
        print(f"[info] faulthandler stack-dump armed at {args.faulthandler_after:.0f}s",
              flush=True)

    kit = C.KitConfig.load(args.config)
    mc, tc, dc = kit.model, kit.train, kit.data
    os.makedirs(args.out, exist_ok=True)
    kit.save(os.path.join(args.out, "config_used.json"))

    # debug banner: system + run stats at the top of every run (host RAM gates
    # Engram offload; also IP/geo, devices, disk, config). Written to run_info.json.
    runinfo.emit(args.out, kit)

    jax.config.update("jax_default_matmul_precision", tc.matmul_precision)
    n_dev = jax.device_count()
    if n_dev != 8:
        print(f"[warn] {n_dev} devices (measured anchor used 8 on v5e-8)", flush=True)
    if tc.global_batch_size % n_dev != 0:
        raise ValueError(f"global_batch_size {tc.global_batch_size} not divisible by {n_dev}")

    # Engram table backend. The offload RUNTIME (engram_offload.py:
    # OffloadedEngramTable — host-RAM/SSD table, sparse per-batch gather, sparse-SGD
    # row updates) is implemented + validated small-scale (verify_engram_offload.py:
    # gather / sparse-locality / dup-summing / host-memory / ssd-memmap; a tiny model
    # trains loss 4.14 -> 1.46). The end-to-end TRAINING-LOOP wiring is now DONE and
    # validated small-scale (verify_offload_wiring.py: the host table stays out of the
    # optax pytree, a nonzero grad flows wrt the gathered embeddings through the real
    # chunked-CE loss, and the sparse scatter touches exactly the gathered rows;
    # train.py also runs end-to-end on a ram-backend config). REMAINING: full-scale
    # (2^29-row / ~256GB) slice validation on the v5e-8 TPU — the mechanism is
    # hardware-agnostic, but multi-device gather/shard placement is confirmed there.
    # See configs/research_64b_engram_128k.json.
    engram_table = None
    if getattr(mc, "ngram_table_backend", "dense") != "dense":
        import engram_offload as EO
        _epath = getattr(mc, "ngram_table_path", None)
        if mc.ngram_table_backend == "ssd" and not _epath:
            _epath = os.path.join(args.out, "engram_table.mmap")
        engram_table = EO.OffloadedEngramTable(
            rows=mc.ngram_table_rows, dim=mc.ngram_dim,
            backend=mc.ngram_table_backend, path=_epath, seed=tc.seed,
        )
        print(f"[info] offloaded engram table {engram_table.rows}x{engram_table.dim} "
              f"backend={mc.ngram_table_backend} host={engram_table.host_bytes()/1e9:.1f}GB "
              f"lr_mult={mc.ngram_lr_mult} (table OUTSIDE optax pytree)", flush=True)

    # ---- data ----
    cache_dir = args.data_dir or dc.cache_dir
    if args.sft_dir:
        from prepare_sft import SFTDataset
        ds = SFTDataset(args.sft_dir, tc.seq_len)
        eval_ds = ds
    else:
        ds = D.PackedDataset(cache_dir, tc.seq_len, dc.mix,
                             synthetic=args.synthetic, synthetic_vocab=mc.vocab_size)
        eval_ds = D.PackedDataset(cache_dir, tc.seq_len, dc.mix,
                                  synthetic=args.synthetic, synthetic_vocab=mc.vocab_size)
    n_params = M.param_count(mc)
    print(f"[info] params={n_params:,} devices={n_dev} seq={tc.seq_len} "
          f"batch={tc.global_batch_size} optimizer={tc.optimizer}", flush=True)

    # ---- model / optimizer / state ----
    model = M.ForCausalLM(cfg=mc)
    params_template = M.init_params(mc, 4, seed=tc.seed)
    if tc.optimizer not in ("muon", "normuon", "adamw"):
        raise ValueError(f"unknown optimizer {tc.optimizer!r}; use muon|normuon|adamw")
    opt = O.SplitOptimizer(
        lr=1.0, lr_adam_mult=tc.lr_adam_mult, ngram_lr_mult=mc.ngram_lr_mult,
        beta1=tc.beta1, beta2=tc.beta2, muon_momentum=tc.muon_momentum,
        muon_nesterov=tc.muon_nesterov, muon_ns_steps=tc.muon_ns_steps,
        weight_decay=tc.weight_decay if tc.optimizer in ("muon", "normuon") else 0.0,
        adam_wd=tc.adam_wd, clip_grad_norm=tc.clip_grad_norm,
        use_muon=(tc.optimizer in ("muon", "normuon")),
        muon_variant=("normuon" if tc.optimizer == "normuon" else "muon"),
    )
    opt_state_template = opt.init(params_template)

    step = 0
    start = args.resume and os.path.exists(os.path.join(args.out, "ckpt_latest.json"))
    if start:
        with open(os.path.join(args.out, "ckpt_latest.json")) as f:
            latest = json.load(f)
        cdir = latest["ckpt"]
        with open(os.path.join(cdir, "params.msgpack"), "rb") as f:
            params = serialization.msgpack_restore(f.read())
        with open(os.path.join(cdir, "opt.msgpack"), "rb") as f:
            opt_state = serialization.msgpack_restore(f.read())
        step = latest["step"]
        print(f"[info] resumed at step {step}", flush=True)
    else:
        params = params_template
        opt_state = opt_state_template

    # ---- sharding (DP: params replicated, batch sharded) ----
    mesh = Mesh(np.array(jax.devices()[:n_dev]).reshape(n_dev), ("data",))
    param_sharding = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("data"))
    params = jax.device_put(params, param_sharding)

    # ---- jit'd pieces ----
    @jax.jit
    def loss_grad(params, ids, labels):
        def l(p):
            # chunked CE: project hidden->logits in ce_chunk_size chunks + remat each
            # chunk so backward recomputes it — peak (S,vocab) memory is ONE chunk,
            # not the full sequence (the real wall at 128K; attention is already
            # bounded by chunked_attention + grad_checkpoint). Identical math to the
            # full-logits loss (verified: loss/ce/z/grad match to float noise).
            total, met = M.chunked_ce_loss(mc, p, ids, labels, tc.ce_chunk_size)
            return total, met
        (total, met), grads = jax.value_and_grad(l, has_aux=True)(params)
        return grads, total, met

    @jax.jit
    def loss_grad_off(params, ids, labels, engram_e):
        # offloaded-engram variant: differentiate wrt BOTH the backbone params AND
        # the gathered engram embeddings `engram_e` (B,S,dim). The grad wrt engram_e
        # is scattered back into the host table by the caller (sparse SGD); the table
        # is NOT a param in offload mode, so it never enters the optax pytree.
        def l(p, e):
            total, met = M.chunked_ce_loss(mc, p, ids, labels, tc.ce_chunk_size, engram_e=e)
            return total, met
        (total, met), (grads, ge) = jax.value_and_grad(
            l, argnums=(0, 1), has_aux=True)(params, engram_e)
        return grads, ge, total, met

    @jax.jit
    def apply_step(params, opt_state, grads, lr):
        updates, opt_state = opt.update(grads, opt_state, params)
        updates = jax.tree_util.tree_map(lambda u: u * lr, updates)
        return optax.apply_updates(params, updates), opt_state

    max_hours = args.max_hours if args.max_hours is not None else tc.max_hours
    t0 = time.time()
    tokens_seen = 0
    metrics_path = os.path.join(args.out, "metrics.jsonl")
    np_rng = np.random.default_rng(tc.seed)
    ended = False

    while step < tc.max_steps and not ended:
        accum = S.accum_at(step, tc.grad_accum, tc.batch_ramp_steps)
        grads = jax.tree_util.tree_map(jnp.zeros_like, params)
        loss_sum, ce_sum, z_sum = 0.0, 0.0, 0.0
        eng_ids_parts, eng_grad_parts = [], []   # host engram sparse-grad accumulators
        t_micro = time.time()
        for _ in range(accum):
            ids_np, labels = ds.get_batch(np_rng, tc.global_batch_size, tc.seq_len)
            ids = jax.device_put(jnp.asarray(ids_np), data_sharding)
            labels = jax.device_put(jnp.asarray(labels), data_sharding)
            if engram_table is not None:
                # OFFLOAD: gather this batch's engram embeddings on the HOST (only the
                # touched rows cross to the device), run the step differentiating wrt
                # them, and collect (ids, grad) for ONE sparse scatter per step. E is
                # the SUM over orders 2..order, so every order's ids receive the same
                # d loss/d E; np.add.at sums duplicate rows on scatter. NOTE: ids are
                # mirrored to host with np.asarray — exact for n_dev=1; multi-device
                # TPU gather/shard placement is part of the pending v5e-8 full-scale
                # validation (the mechanism below is shard-agnostic).
                ids_list = [np.asarray(x) for x in
                            M.ngram_ids(ids, mc.ngram_order, mc.ngram_table_rows)]
                e_host = np.zeros(ids_np.shape + (mc.ngram_dim,), dtype=np.float32)
                for x in ids_list:
                    e_host += engram_table.gather(x)
                e_dev = jax.device_put(e_host, data_sharding)
                g, ge, total, met = loss_grad_off(params, ids, labels, e_dev)
                ge_np = np.asarray(ge).reshape(-1, mc.ngram_dim)
                eng_ids_parts.append(np.concatenate([x.reshape(-1) for x in ids_list]))
                eng_grad_parts.append(np.concatenate([ge_np] * len(ids_list), axis=0))
            else:
                g, total, met = loss_grad(params, ids, labels)
            grads = jax.tree_util.tree_map(lambda a, b: a + b, grads, g)
            loss_sum += float(total)
            ce_sum += float(met["ce"])
            z_sum += float(met["z"])
        micro_dt = time.time() - t_micro

        lr, phase = S.lr_at(step, tc.lr, tc.schedule, tc.max_steps,
                            tc.warmup_frac, tc.decay_frac, tc.min_lr_frac)
        if engram_table is not None:
            # one sparse SGD scatter per step (grads accumulated across micro-batches)
            engram_table.sparse_sgd_update(
                np.concatenate(eng_ids_parts), np.concatenate(eng_grad_parts),
                float(lr) * mc.ngram_lr_mult)
        params, opt_state = apply_step(params, opt_state, grads,
                                       jnp.asarray(lr, jnp.float32))
        step += 1
        n_tok = tc.global_batch_size * tc.seq_len * accum
        tokens_seen += n_tok
        tok_s = n_tok / max(micro_dt, 1e-9)
        mfu = 6 * n_params * tok_s / tc.peak_flops

        if step % tc.log_steps == 0 or step == tc.max_steps:
            rec = {"step": step, "loss": loss_sum / accum, "ce": ce_sum / accum,
                   "z": z_sum / accum, "lr": lr, "phase": phase,
                   "tok_per_s": round(tok_s, 1), "mfu_est": round(mfu, 4),
                   "tokens_seen": tokens_seen,
                   "elapsed_h": round((time.time() - t0) / 3600, 3)}
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[step {step}] loss={rec['loss']:.4f} ce={rec['ce']:.4f} "
                  f"lr={lr:.2e} phase={phase} tok/s={rec['tok_per_s']} "
                  f"mfu~{rec['mfu_est']:.3f} seen={tokens_seen/1e9:.3f}B", flush=True)

        if step % tc.eval_steps == 0 or step == tc.max_steps:
            eval_ce = 0.0
            n_eval = 5
            for _ in range(n_eval):
                ids_np, labels = eval_ds.get_eval_batch(np_rng, tc.global_batch_size, tc.seq_len)
                ids = jax.device_put(jnp.asarray(ids_np), data_sharding)
                labels = jax.device_put(jnp.asarray(labels), data_sharding)
                if engram_table is not None:
                    ids_list = [np.asarray(x) for x in
                                M.ngram_ids(ids, mc.ngram_order, mc.ngram_table_rows)]
                    e_host = np.zeros(ids_np.shape + (mc.ngram_dim,), dtype=np.float32)
                    for x in ids_list:
                        e_host += engram_table.gather(x)
                    e_dev = jax.device_put(e_host, data_sharding)
                    _, _, total, met = loss_grad_off(params, ids, labels, e_dev)
                else:
                    _, total, met = loss_grad(params, ids, labels)
                eval_ce += float(met["ce"])
            eval_ce /= n_eval
            print(f"[eval {step}] ppl={np.exp(eval_ce):.2f} ce={eval_ce:.4f}", flush=True)
            with open(metrics_path, "a") as f:
                f.write(json.dumps({"step": step, "eval_ppl": float(np.exp(eval_ce)),
                                    "eval_ce": eval_ce}) + "\n")

        if step % tc.ckpt_steps == 0 or step == tc.max_steps:
            save_ckpt(args.out, step, params, opt_state,
                      {"lr": lr, "tokens_seen": tokens_seen}, tc.keep_ckpt)
            print(f"[ckpt] saved step {step}", flush=True)

        # session guard: save + exit 0 so a Kaggle restart resumes
        if max_hours and (time.time() - t0) / 3600 > max_hours:
            save_ckpt(args.out, step, params, opt_state,
                      {"lr": lr, "tokens_seen": tokens_seen, "session_end": True},
                      tc.keep_ckpt)
            with open(os.path.join(args.out, "session_end.json"), "w") as f:
                json.dump({"step": step, "tokens_seen": tokens_seen,
                           "reason": "time_guard", "elapsed_h": (time.time() - t0) / 3600}, f)
            ended = True
            print(f"[guard] {max_hours}h reached at step {step}; checkpoint saved", flush=True)

    if not ended:
        with open(os.path.join(args.out, "session_end.json"), "w") as f:
            json.dump({"step": step, "tokens_seen": tokens_seen, "reason": "max_steps",
                       "elapsed_h": (time.time() - t0) / 3600}, f)
    print(f"[done] steps={step} tokens={tokens_seen/1e9:.3f}B "
          f"wall={(time.time()-t0)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()