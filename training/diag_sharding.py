"""Diagnostic v4: pinpoint the DynamicJaxprTracer leaf using a RELIABLE type-name
check. (v3's isinstance(l, jax.Array) proved unreliable — it returned True for the
tracer, reporting 0 non-array leaves so FIX-A never actually replaced it.) Also
isolates whether grad_checkpoint (jax.remat during init) is the source, and
retests ascribe-with-correct-check as a fix."""
import jax, jax.numpy as jnp, numpy as np
from collections import Counter
import config as C, model as M
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding

jax.config.update("jax_default_matmul_precision", "highest")
devs = jax.devices(); n = len(devs)
print(f"[diag] devices={n} kinds={[d.device_kind for d in devs]}", flush=True)

def leaf_types(p):
    return dict(Counter(type(x).__name__ for x in jax.tree_util.tree_leaves(p)))

mc = C.KitConfig.load("configs/flash_t4_engram.json").model
mc.ngram_table_rows = 1 << 20  # reduced so init can't OOM; the bug is size-independent
params = M.init_params(mc, 4, seed=0)
print(f"[diag] grad_checkpoint=True leaf types: {leaf_types(params)}", flush=True)

# (1) pinpoint non-ArrayImpl leaves by TYPE NAME (reliable) + shape/dtype/path
flat = jax.tree_util.tree_flatten_with_path(params)[0]
sus = [(pth, l) for pth, l in flat if type(l).__name__ != "ArrayImpl"]
print(f"[diag] (1) non-ArrayImpl leaves={len(sus)}", flush=True)
for pth, l in sus[:40]:
    try:
        print(f"[diag]     TRACER path={pth} type={type(l).__name__} shape={l.shape} dtype={l.dtype}", flush=True)
    except Exception:
        print(f"[diag]     TRACER path={pth} type={type(l).__name__} (no .shape)", flush=True)

# (2) IS REMAT THE SOURCE? re-init with grad_checkpoint=False
try:
    mc2 = C.KitConfig.load("configs/flash_t4_engram.json").model
    mc2.ngram_table_rows = 1 << 20
    mc2.grad_checkpoint = False
    p2 = M.init_params(mc2, 4, seed=0)
    print(f"[diag] (2) grad_checkpoint=False leaf types: {leaf_types(p2)}", flush=True)
except Exception as e:
    print(f"[diag] (2) grad_checkpoint=False init FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)

# (3) FIX-A': ascribe non-ArrayImpl leaves via the CORRECT (type-name) check, then device_put
meshN = Mesh(np.array(devs[:n]).reshape(n), ("data",))
psN = NamedSharding(meshN, P())
try:
    fixed = jax.tree_util.tree_map(
        lambda x: x if type(x).__name__ == "ArrayImpl" else jnp.asarray(x), params)
    print(f"[diag] (3) after ascribe leaf types: {leaf_types(fixed)}", flush=True)
    jax.device_put(fixed, psN); print("[diag] (3) FIX-A' device_put OK", flush=True)
except Exception as e:
    print(f"[diag] (3) FIX-A' FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)
print("[diag] done", flush=True)