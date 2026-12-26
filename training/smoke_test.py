"""Smoke-test suite for train-kit/training — runs on CPU with the smoke config
(no TPU, no downloads; ~2-4 min). Artifacts land in smoke_work/ next to this file.
Validates: param counts (345M must equal the Tot-360M anchor exactly), Muon
Newton-Schulz, schedules, mix floor, routing, full train loop + checkpoint +
resume, n-gram PLE grads, MoE path, SFT prep render, generate, probe_gen.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))   # train-kit/training
TRAIN = HERE
WORK = os.path.join(HERE, "smoke_work")             # all artifacts land here
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)
sys.path.insert(0, TRAIN)

import numpy as np
import jax
import jax.numpy as jnp

import config as C
import model as M
import optim as O
import schedule as S
import data as D

RESULTS = []


def check(name, cond, extra=""):
    RESULTS.append((name, bool(cond)))
    print(("PASS  " if cond else "FAIL  ") + name + (f"   [{extra}]" if extra != "" else ""),
          flush=True)


# ---- 1. param counts -------------------------------------------------------
n_smoke = M.param_count(C.smoke_tiny())
n_130 = M.param_count(C.cell_130m())
n_345 = M.param_count(C.tot360m_config())
check("param counts computed", n_smoke > 0 and n_130 > 0 and n_345 > 0,
      f"smoke={n_smoke:,} 130M-cell={n_130:,} 345M-ref={n_345:,}")
check("345M ref == Tot-360M anchor exactly", n_345 == 345_359_296, f"{n_345:,}")

# ---- 2. Newton-Schulz ------------------------------------------------------
key = jax.random.PRNGKey(0)
G = jax.random.normal(key, (64, 32))
X = O.newton_schulz(G)
err = float(jnp.max(jnp.abs(X.T @ X - jnp.eye(32))))
check("NS output shape", X.shape == (64, 32))
check("NS near-orthonormal (5 steps)", err < 0.5, f"max|X^T X - I| = {err:.3f}")
G2 = jax.random.normal(key, (16, 128))
X2 = O.newton_schulz(G2)
err2 = float(jnp.max(jnp.abs(X2 @ X2.T - jnp.eye(16))))
check("NS wide-matrix orthonormal", err2 < 0.5, f"max|X X^T - I| = {err2:.3f}")

# ---- 3. schedules ----------------------------------------------------------
lr0, ph0 = S.lr_at(0, 0.02, "wsd", 1000, 0.1, 0.3, 0.1)
lr_s, phs = S.lr_at(200, 0.02, "wsd", 1000, 0.1, 0.3, 0.1)
lr_e, phe = S.lr_at(999, 0.02, "wsd", 1000, 0.1, 0.3, 0.1)
check("wsd warmup start", abs(lr0 - 0.02 / 100) < 1e-9 and ph0 == "warmup", lr0)
check("wsd stable plateau", lr_s == 0.02 and phs == "stable", (lr_s, phs))
check("wsd decay -> min", phe in ("decay", "done") and lr_e < 0.02 * 0.2, (lr_e, phe))
lr_c, _ = S.lr_at(550, 0.02, "cosine", 1000, 0.1, 0.0, 0.1)
check("cosine mid-range", 0.002 < lr_c < 0.02, lr_c)
check("accum ramp", S.accum_at(0, 4, 400) == 1 and S.accum_at(399, 4, 400) == 4
      and S.accum_at(500, 4, 400) == 4)

# ---- 4. mix floor ----------------------------------------------------------
plans, general = D.build_mix_plans({"fineweb-edu": 0.55, "kapcode": 0.30, "megamath": 0.15},
                                   1e9, 0.25)
check("default mix passes floor", len(plans) == 3 and general >= 0.25, f"general={general:.1%}")
try:
    D.build_mix_plans({"kapcode": 0.85, "megamath": 0.15}, 1e9, 0.25)
    check("mix floor enforced", False, "no error raised")
except ValueError as e:
    check("mix floor enforced", True, str(e)[:70])

# ---- 5. routing ------------------------------------------------------------
z2 = jnp.zeros((8, 8))
check("route token_embed->adam", O.route_path("token_embed", z2) == "adam")
check("route 2D->muon", O.route_path("layers_0/attn/q", jnp.zeros((64, 768))) == "muon")
check("route 1D norm->adam", O.route_path("layers_0/attn_norm/scale", jnp.zeros((768,))) == "adam")
check("route ngram->sgd", O.route_path("ngram_shared/table", jnp.zeros((16, 32))) == "sgd")
check("route adamw mode", O.route_path("layers_0/attn/q", z2, use_muon=False) == "adam")

# ---- 6. train loop (synthetic) ---------------------------------------------
CFG = os.path.join(TRAIN, "configs", "smoke_tiny.json")
t0 = time.time()
r = subprocess.run([sys.executable, os.path.join(TRAIN, "train.py"),
                    "--config", CFG, "--synthetic", "--out", "smoke_out"],
                   capture_output=True, text=True, timeout=600)
check("train.py exit 0", r.returncode == 0,
      (r.stderr or "")[-400:] if r.returncode else f"{time.time()-t0:.0f}s")
check("metrics.jsonl written", os.path.exists("smoke_out/metrics.jsonl"))
check("ckpt_latest written", os.path.exists("smoke_out/ckpt_latest.json"))
if os.path.exists("smoke_out/metrics.jsonl"):
    recs = [json.loads(l) for l in open("smoke_out/metrics.jsonl") if '"loss"' in l]
    last = recs[-1] if recs else {}
    check("loss finite", np.isfinite(last.get("loss", np.nan)), last.get("loss"))
    check("tok/s positive", last.get("tok_per_s", 0) > 0, last.get("tok_per_s"))
    check("step count == 30", last.get("step") == 30, last.get("step"))
    check("session_end max_steps", os.path.exists("smoke_out/session_end.json")
          and json.load(open("smoke_out/session_end.json"))["reason"] == "max_steps")

# ---- 7. time guard + resume -------------------------------------------------
import shutil
# deterministic guard config: 200 steps but guard at 3.6 ms fires after step 1
# (step 1 includes jit compile, always > 3.6 ms); resume run has no guard -> 200
gcfg = json.load(open(CFG))
gcfg["train"]["max_steps"] = 200
gcfg["train"]["ckpt_steps"] = 2
json.dump(gcfg, open("smoke_guard.json", "w"))
shutil.rmtree("smoke_out2", ignore_errors=True)
r = subprocess.run([sys.executable, os.path.join(TRAIN, "train.py"),
                    "--config", "smoke_guard.json", "--synthetic", "--out", "smoke_out2",
                    "--max-hours", "0.000001"], capture_output=True, text=True, timeout=600)
guard_ok = r.returncode == 0 and os.path.exists("smoke_out2/session_end.json") \
    and json.load(open("smoke_out2/session_end.json"))["reason"] == "time_guard"
check("time guard saves + exits 0", guard_ok,
      (json.load(open("smoke_out2/session_end.json")) if os.path.exists("smoke_out2/session_end.json")
       else {"rc": r.returncode, "stdout_tail": (r.stdout or "")[-200:], "stderr_tail": (r.stderr or "")[-200:]}))
r = subprocess.run([sys.executable, os.path.join(TRAIN, "train.py"),
                    "--config", "smoke_guard.json", "--synthetic", "--out", "smoke_out2", "--resume"],
                   capture_output=True, text=True, timeout=600)
resumed = r.returncode == 0 and "resumed at step" in (r.stdout or "")
end = json.load(open("smoke_out2/session_end.json")) if os.path.exists("smoke_out2/session_end.json") else {}
check("resume continues to max_steps", resumed and end.get("step") == 200,
      f"resumed={resumed} final_step={end.get('step')}")

# ---- 8. checkpoint roundtrip -------------------------------------------------
from flax import serialization
kit = C.KitConfig.load(CFG)
params = M.init_params(kit.model, 4, seed=0)
blob = serialization.msgpack_serialize(params)
p2 = serialization.msgpack_restore(blob)
leaves_a = jax.tree_util.tree_leaves(params)
leaves_b = jax.tree_util.tree_leaves(p2)
check("params roundtrip exact", len(leaves_a) == len(leaves_b)
      and all(float(jnp.sum(jnp.abs(a - b))) == 0 for a, b in zip(leaves_a, leaves_b)))
opt = O.SplitOptimizer(lr=1.0, lr_adam_mult=0.3, weight_decay=0.1,
                       use_muon=True, ngram_lr_mult=0.1)
st = opt.init(params)


def _walk(t, path="root"):
    """Flag any non-array leaf in an opt_state tree (jit/msgpack hostile)."""
    bad = []
    def rec(t, p):
        if hasattr(t, "dtype"):
            return
        if isinstance(t, dict):
            for k, v in t.items():
                if not isinstance(k, str):
                    bad.append((f"{p}<key>", type(k).__name__))
                rec(v, f"{p}/{k}")
        elif isinstance(t, tuple):
            bad.append((p, "tuple"))
            for i, v in enumerate(t):
                rec(v, f"{p}[{i}]")
        elif isinstance(t, list):
            for i, v in enumerate(t):
                rec(v, f"{p}[{i}]")
        else:
            bad.append((p, type(t).__name__))
    rec(t, path)
    return bad


bad = _walk(st)
check("opt_state is array-only tree", not bad, bad[:5])
blob = serialization.msgpack_serialize(st)
st2 = serialization.msgpack_restore(blob)
check("opt_state roundtrip", set(st2.keys()) == set(st.keys()), list(st2.keys()))

# ---- 8b. NorMuon (row-normalized Muon; muon_variant="normuon") --------------
# NorMuon rescales each orthogonalized update to Muon's Frobenius norm, so the
# effective LR is unchanged: ||upd_normuon||_F == ||upd_muon||_F (wd=0, lr=1).
_nk = "layers_0/attn/q"
_np = {_nk: jnp.asarray(jax.random.normal(jax.random.PRNGKey(0), (64, 32)))}
_ng = {_nk: jnp.asarray(jax.random.normal(jax.random.PRNGKey(1), (64, 32)))}
_mu, _nu = O.muon_tx(1.0, 0.95, True, 0.0, 5), O.normuon_tx(1.0, 0.95, 0.95, True, 0.0, 5)
_mu_upd, _ = _mu.update(_ng, _mu.init(_np), _np)
_nu_upd, _nst = _nu.update(_ng, _nu.init(_np), _np)
check("normuon update finite + shape",
      bool(jnp.all(jnp.isfinite(_nu_upd[_nk]))) and _nu_upd[_nk].shape == (64, 32),
      _nu_upd[_nk].shape)
_fro_m = float(jnp.linalg.norm(_mu_upd[_nk]))
_fro_n = float(jnp.linalg.norm(_nu_upd[_nk]))
check("normuon preserves Muon update norm", abs(_fro_m - _fro_n) < 1e-2 * _fro_m,
      f"muon={_fro_m:.4f} normuon={_fro_n:.4f}")
# SplitOptimizer integration: state stays array-only + msgpack-safe (per-row "v")
sopt = O.SplitOptimizer(lr=1.0, lr_adam_mult=0.3, weight_decay=0.1,
                        use_muon=True, muon_variant="normuon", ngram_lr_mult=0.1)
s_st = sopt.init(params)
s_bad = _walk(s_st)
check("normuon opt_state array-only", not s_bad, s_bad[:5])
s_st_rt = serialization.msgpack_restore(serialization.msgpack_serialize(s_st))
check("normuon opt_state roundtrip", set(s_st_rt.keys()) == set(s_st.keys()), list(s_st_rt.keys()))
s_grads = jax.tree_util.tree_map(lambda p: jnp.ones_like(p) * 0.01, params)
s_upd, _ = sopt.update(s_grads, s_st_rt, params)
check("normuon SplitOptimizer update finite",
      all(bool(jnp.all(jnp.isfinite(jnp.asarray(l))))
          for l in jax.tree_util.tree_leaves(s_upd)))

# ---- 9. n-gram PLE -----------------------------------------------------------
cfg = C.smoke_tiny()
cfg.ngram_order, cfg.ngram_table_rows, cfg.ngram_dim = 3, 1024, 32
cfg.ngram_layers, cfg.ngram_shared_table = (0, 1), True
model = M.ForCausalLM(cfg=cfg)
ids = jnp.array([[5, 17, 233, 991, 42, 7, 128, 64, 9, 3, 55, 201, 88, 12, 6, 4]])
var = model.init(jax.random.PRNGKey(0), ids)
out, aux = model.apply(var, ids)
check("ngram forward shape", out.shape == (1, 16, cfg.vocab_size), f"got {out.shape}")
check("ngram forward finite", bool(jnp.all(jnp.isfinite(out))))
check("shared table present once", "ngram_shared" in var["params"]
      and "table" in var["params"]["ngram_shared"], list(var["params"].keys()))


def _loss(p):
    return jnp.sum(M.ForCausalLM(cfg=cfg).apply({"params": p}, ids)[0])


_, grads = jax.value_and_grad(_loss)(var["params"])
check("ngram table receives grads", "ngram_shared" in grads and "table" in grads["ngram_shared"],
      list(grads.keys()))

# ---- 10. MoE -----------------------------------------------------------------
cfg = C.smoke_tiny()
cfg.num_experts, cfg.num_experts_per_tok = 4, 2
cfg.moe_intermediate_size, cfg.num_shared_experts, cfg.shared_intermediate_size = 64, 1, 64
cfg.aux_loss_coeff = 0.001
model = M.ForCausalLM(cfg=cfg)
var = model.init(jax.random.PRNGKey(0), ids)
out, aux = model.apply(var, ids)
check("moe forward finite", bool(jnp.all(jnp.isfinite(out))) and float(aux) >= 0,
      f"aux={float(aux):.4f}")
check("moe router params", "router" in str(var["params"]["layers_0"]["mlp"].keys()),
      list(var["params"]["layers_0"]["mlp"].keys()))

# ---- 11. SFT prep render ------------------------------------------------------
import prepare_sft as PS
row = {"candidate_id": "x1", "source_id": "s",
       "text": "SYSTEM: be helpful\nUSER: hi\nASSISTANT: hello\nUSER: bye\nASSISTANT: goodbye"}
text, mask = PS.render_row(row, PS.DEFAULT_FIELD_MAP, "blocks", ("assistant",))
check("sft render keeps text", "ASSISTANT: hello" in text and "USER: hi" in text)
check("sft mask length matches", len(text) == len(mask))
n_assist = sum(1 for i, ch in enumerate(text) if mask[i])
check("sft mask only on assistant spans", 0 < n_assist < len(text), f"{n_assist}/{len(text)} chars masked-in")

# chatml renderer for messages/conversations rows (new SFT sources, 2026-12-23)
mrow = {"messages": [{"role": "system", "content": "be helpful"},
                     {"role": "user", "content": "hi"},
                     {"role": "assistant", "content": "hello"}]}
mtext, mmask = PS.render_row(mrow, PS.DEFAULT_FIELD_MAP, "auto", ("assistant",))
check("chatml render", "<|im_start|>assistant" in mtext and "hello" in mtext
      and "<|im_start|>user" in mtext)
_aseg = "<|im_start|>assistant\nhello<|im_end|>\n"
check("chatml mask covers assistant span exactly",
      len(mtext) == len(mmask) and sum(mmask) == len(_aseg),
      f"{sum(mmask)}/{len(mtext)} masked, assistant seg {len(_aseg)}")
crow = {"conversations": [{"from": "human", "value": "q1"}, {"from": "gpt", "value": "a1"}]}
ctext, cmask = PS.render_row(crow, PS.DEFAULT_FIELD_MAP, "auto")
check("chatml conversations format", "<|im_start|>user" in ctext and "<|im_start|>assistant" in ctext
      and len(ctext) == len(cmask))

# ---- 12. tokenizer + generate -------------------------------------------------
from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
tok = Tokenizer(BPE())
tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tr = BpeTrainer(vocab_size=500, min_frequency=1, special_tokens=[])
tok.train_from_iterator(["the quick brown fox jumps over the lazy dog. " * 300 + "\n",
                         "def foo(x):\n    return x + 1\n" * 200], trainer=tr)
tok.save("smoke_tok.json")
check("tiny tokenizer trained",
      tok.get_vocab_size() > 30 and tok.decode(tok.encode("the fox").ids) == "the fox",
      f"vocab={tok.get_vocab_size()}")

# token-level loss mask via char offsets (the prepare_sft pack path)
enc = tok.encode(text, add_special_tokens=False)
tok_mask = [any(mask[s:e]) for s, e in enc.offsets]
check("sft token mask aligned", len(tok_mask) == len(enc.ids) and sum(tok_mask) > 0,
      f"{sum(tok_mask)}/{len(enc.ids)} tokens in loss span")

r = subprocess.run([sys.executable, os.path.join(TRAIN, "generate.py"),
                    "--config", CFG, "--out", "smoke_out", "--tokenizer", "smoke_tok.json",
                    "--prompt", "the", "--max-new", "8", "--temperature", "0"],
                   capture_output=True, text=True, timeout=300)
check("generate.py exit 0", r.returncode == 0, (r.stderr or "")[-300:])
check("generate prints sample", "--- sample 0 ---" in (r.stdout or ""),
      (r.stdout or "")[-120:].replace("\n", " "))

# ---- 13. probe_gen -------------------------------------------------------------
with open("mini_probes.jsonl", "w") as f:
    f.write(json.dumps({"id": "p1", "prompt": "the", "expected": ["the"], "type": "factual"}) + "\n")
    f.write(json.dumps({"id": "p2", "prompt": "def", "expected": ["def"], "type": "tool"}) + "\n")
r = subprocess.run([sys.executable, os.path.join(TRAIN, "probe_gen.py"),
                    "--config", CFG, "--out", "smoke_out", "--tokenizer", "smoke_tok.json",
                    "--probes", "mini_probes.jsonl", "--max-new", "6", "--temperature", "0"],
                   capture_output=True, text=True, timeout=300)
ok = r.returncode == 0 and os.path.exists("smoke_out/results.json")
summary = json.load(open("smoke_out/probe_summary.json")) if ok else {}
check("probe_gen exit 0 + results", ok, (r.stderr or "")[-300:])
check("probe summary has accuracy", "accuracy" in summary, summary)

# ---- gradient checkpointing (remat) must be transparent ---------------------
# Long-context training relies on remat to fit 128K+ (saved-for-backward
# attention otherwise scales O(B*H*S*window) across all layers). Verify the
# remat path produces byte-identical forward + grads vs the dense path.
_gc_off = C.smoke_tiny(); _gc_off.swa_window = 8; _gc_off.swa_period = 1; _gc_off.grad_checkpoint = False
_gc_on = C.smoke_tiny(); _gc_on.swa_window = 8; _gc_on.swa_period = 1; _gc_on.grad_checkpoint = True
_gc_var = M.init_params(_gc_off, seq_len=16, seed=0)
_gc_ids = jax.random.randint(jax.random.PRNGKey(7), (2, 16), 0, _gc_off.vocab_size)
_gc_o_off, _ = M.ForCausalLM(cfg=_gc_off).apply({'params': _gc_var}, _gc_ids)
_gc_o_on, _ = M.ForCausalLM(cfg=_gc_on).apply({'params': _gc_var}, _gc_ids)
_gc_fd = float(jnp.max(jnp.abs(_gc_o_off - _gc_o_on)))
_gc_g_off = jax.grad(lambda p: M.loss_fn(_gc_off, p, _gc_ids, _gc_ids)[0])(_gc_var)
_gc_g_on = jax.grad(lambda p: M.loss_fn(_gc_on, p, _gc_ids, _gc_ids)[0])(_gc_var)
_gc_gd = max(float(jnp.max(jnp.abs(a - b))) for a, b in
             zip(jax.tree_util.tree_leaves(_gc_g_off), jax.tree_util.tree_leaves(_gc_g_on)))
check("grad_checkpoint remat transparent (fwd+grad identical)",
      _gc_fd < 1e-5 and _gc_gd < 1e-4, f"fwd={_gc_fd:.1e} grad={_gc_gd:.1e}")

# ---- chunked CE == full CE (the long-context loss path) ------------------
# train.py trains through chunked_ce_loss; verify it matches the full-logits
# loss_fn on a multi-chunk case (S=32, chunk=12 -> 12/12/8) incl. -100 masking.
_cc = C.smoke_tiny()
_cc_var = M.init_params(_cc, seq_len=32, seed=0)
_cc_ids = jax.random.randint(jax.random.PRNGKey(11), (2, 32), 0, _cc.vocab_size)
_cc_lab = jnp.where(jax.random.uniform(jax.random.PRNGKey(12), (2, 32)) < 0.3, -100, _cc_ids)
_cc_lf, _ = M.loss_fn(_cc, _cc_var, _cc_ids, _cc_lab)
_cc_lch, _ = M.chunked_ce_loss(_cc, _cc_var, _cc_ids, _cc_lab, chunk_size=12)
_cc_fd = float(jnp.abs(_cc_lf - _cc_lch))
_cc_gf = jax.grad(lambda p: M.loss_fn(_cc, p, _cc_ids, _cc_lab)[0])(_cc_var)
_cc_gc = jax.grad(lambda p: M.chunked_ce_loss(_cc, p, _cc_ids, _cc_lab, 12)[0])(_cc_var)
_cc_gd = max(float(jnp.max(jnp.abs(a - b))) for a, b in
             zip(jax.tree_util.tree_leaves(_cc_gf), jax.tree_util.tree_leaves(_cc_gc)))
check("chunked CE == full CE (multi-chunk loss+grad)",
      _cc_fd < 1e-4 and _cc_gd < 1e-4, f"loss={_cc_fd:.1e} grad={_cc_gd:.1e}")

# ---- summary ---------------------------------------------------------------------
n_pass = sum(1 for _, ok in RESULTS if ok)
print(f"\n==== {n_pass}/{len(RESULTS)} checks passed ====")
for name, ok in RESULTS:
    if not ok:
        print("  FAILED:", name)
sys.exit(0 if n_pass == len(RESULTS) else 1)