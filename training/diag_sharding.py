"""Diagnostic v3 (robust): pinpoint the DynamicJaxprTracer leaf inside init_params
and test candidate fixes. No key_path_str (absent in jaxlib 0.12.2); every section
is individually try/excepted so one failure can't kill the run. Output is streamed
by the kernel cell, so it survives even a mid-run crash."""
import jax, jax.numpy as jnp, numpy as np
import config as C, model as M
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding

jax.config.update("jax_default_matmul_precision", "highest")
devs = jax.devices(); n = len(devs)
print(f"[diag] devices={n} kinds={[d.device_kind for d in devs]}", flush=True)

mc = C.KitConfig.load("configs/flash_t4_engram.json").model
mc.ngram_table_rows = 1 << 20  # reduced so init can't OOM; the tracer bug is size-independent
params = M.init_params(mc, 4, seed=0)
leaves = jax.tree_util.tree_leaves(params)
print(f"[diag] param leaves={len(leaves)} types={sorted(set(type(x).__name__ for x in leaves))}", flush=True)

# (1) pinpoint non-array (tracer) leaves + their param paths
try:
    flat = jax.tree_util.tree_flatten_with_path(params)[0]
    nonarr = [(p, type(l).__name__) for p, l in flat if not isinstance(l, jax.Array)]
    print(f"[diag] (1) non-array leaves={len(nonarr)}", flush=True)
    for p, t in nonarr[:40]:
        print(f"[diag]     TRACER path={p} type={t}", flush=True)
except Exception as e:
    print(f"[diag] (1) identify FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)

meshN = Mesh(np.array(devs[:n]).reshape(n), ("data",))
psN = NamedSharding(meshN, P())

# (2) reproduce the v3 failure: device_put(whole tree, replicated P())
try:
    jax.device_put(params, psN); print("[diag] (2) device_put(params,P()) OK", flush=True)
except Exception as e:
    print(f"[diag] (2) device_put(params,P()) FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)

# (3) FIX-A: replace non-array leaves with concrete arrays, then device_put
try:
    fixed = jax.tree_util.tree_map(
        lambda x: x if isinstance(x, jax.Array) else jnp.asarray(x), params)
    jax.device_put(fixed, psN); print("[diag] (3) FIX-A ascribe-nonarrays+device_put OK", flush=True)
except Exception as e:
    print(f"[diag] (3) FIX-A FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)

# (4) FIX-B: per-leaf device_put (shard each leaf individually)
try:
    jax.tree_util.tree_map(lambda x: jax.device_put(x, psN), params)
    print("[diag] (4) FIX-B per-leaf device_put OK", flush=True)
except Exception as e:
    print(f"[diag] (4) FIX-B FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)

# (5) baseline: device_put to a SINGLE device (no mesh) — isolates tracer vs sharding
try:
    jax.device_put(params, jax.devices()[0]); print("[diag] (5) device_put(single-dev) OK", flush=True)
except Exception as e:
    print(f"[diag] (5) device_put(single-dev) FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)

print("[diag] done", flush=True)