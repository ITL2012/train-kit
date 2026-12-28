"""Diagnostic: reproduce the multi-GPU device_put sharding failure on the flash T4
kernel WITHOUT data prep/training. Run from training/: python diag_sharding.py.

Tests, in order:
  1) param concreteness (leaf types + any non-jax-array / tracer leaves, with paths)
  2) MULTI-device replicated device_put(params, NamedSharding(mesh, P()))  <- the failing case
  3) SINGLE-device device_put (is the bug multi-device-specific?)
  4) per-leaf device_put workaround (MULTI)
  5) plain device_put(params, devices) baseline (MULTI)
Prints [diag] lines; exit code 0 regardless (we read stdout)."""
import jax, numpy as np
import config as C, model as M
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding

jax.config.update("jax_default_matmul_precision", "highest")
devs = jax.devices(); n = len(devs)
print(f"[diag] devices={n} kinds={[d.device_kind for d in devs]}", flush=True)

mc = C.KitConfig.load("configs/flash_t4_engram.json").model
params = M.init_params(mc, 4, seed=0)
leaves = jax.tree_util.tree_leaves(params)
print(f"[diag] param leaves={len(leaves)} types={sorted(set(type(x).__name__ for x in leaves))}", flush=True)
flat = jax.tree_util.tree_flatten_with_path(params)[0]
sus = [(jax.tree_util.key_path_str(p), type(l).__name__) for p, l in flat if not hasattr(l, "sharding")]
print(f"[diag] suspect (non-jax-array) leaves={len(sus)}: {sus[:20]}", flush=True)


def attempt(tag, fn):
    try:
        fn()
        print(f"[diag] {tag}: OK", flush=True)
        return True
    except Exception as e:
        print(f"[diag] {tag}: FAILED {type(e).__name__}: {str(e)[:220]}", flush=True)
        return False


meshN = Mesh(np.array(devs[:n]).reshape(n), ("data",))
psN = NamedSharding(meshN, P())
attempt("1 MULTI device_put(params,P())", lambda: jax.device_put(params, psN))
if n >= 1:
    mesh1 = Mesh(np.array(devs[:1]).reshape(1), ("data",))
    ps1 = NamedSharding(mesh1, P())
    attempt("2 SINGLE device_put(params,P())", lambda: jax.device_put(params, ps1))
attempt("3 MULTI per-leaf device_put",
        lambda: jax.tree_util.tree_map(lambda x: jax.device_put(x, psN), params))
attempt("4 MULTI device_put(params,devices)", lambda: jax.device_put(params, devs))
print("[diag] done", flush=True)