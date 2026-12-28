"""Diagnostic (v2, lighter + streamed): reproduce the multi-GPU device_put sharding
failure WITHOUT data prep. Uses a REDUCED engram table (2^20 rows ~537MB) so it
doesn't OOM the session like the 2^22 table did. Output is STREAMED (the kernel
cell does not capture), so [diag] lines reach the Kaggle log even if the kernel
dies mid-run.

Tests: (1) param concreteness (leaf types + any non-jax-array/tracer leaves, with
paths), (2) the exact v3 failing call device_put(params, NamedSharding(mesh,P())),
(3) a per-leaf device_put workaround."""
import jax, numpy as np
import config as C, model as M
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding

jax.config.update("jax_default_matmul_precision", "highest")
devs = jax.devices(); n = len(devs)
print(f"[diag] devices={n} kinds={[d.device_kind for d in devs]} platforms={[d.platform for d in devs]}", flush=True)

mc = C.KitConfig.load("configs/flash_t4_engram.json").model
mc.ngram_table_rows = 1 << 20  # reduced for the diagnostic (avoid OOM); sharding bug is size-independent
print(f"[diag] ngram_table_rows={mc.ngram_table_rows} (reduced for diag)", flush=True)

params = M.init_params(mc, 4, seed=0)
leaves = jax.tree_util.tree_leaves(params)
print(f"[diag] param leaves={len(leaves)} types={sorted(set(type(x).__name__ for x in leaves))}", flush=True)
flat = jax.tree_util.tree_flatten_with_path(params)[0]
sus = [(jax.tree_util.key_path_str(p), type(l).__name__) for p, l in flat if not hasattr(l, "sharding")]
print(f"[diag] suspect (non-jax-array) leaves={len(sus)}: {sus[:20]}", flush=True)

meshN = Mesh(np.array(devs[:n]).reshape(n), ("data",))
psN = NamedSharding(meshN, P())
try:
    jax.device_put(params, psN)
    print("[diag] MULTI device_put(params,P()): OK", flush=True)
except Exception as e:
    print(f"[diag] MULTI device_put(params,P()): FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    jax.tree_util.tree_map(lambda x: jax.device_put(x, psN), params)
    print("[diag] MULTI per-leaf device_put: OK", flush=True)
except Exception as e:
    print(f"[diag] MULTI per-leaf device_put: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
print("[diag] done", flush=True)