"""Host-offloaded engram (hashed n-gram) table — the 64B-class offload runtime.

WHY: the dense NGramPLE table is a JAX param updated densely by optax. That is fine
up to ~2^22 rows x 128 on the v5e-8 slice, but a 64B-class engram (~2^29 rows x 128
= 68.7B params, ~256GB fp32 master) cannot fit in HBM (128GiB) nor in host RAM once
optimizer moments are counted. This module keeps the table in HOST RAM ("ram") or an
mmap'd SSD file ("ssd"), gathers only the TOUCHED rows per batch onto the
accelerator, and applies SPARSE SGD updates to those rows only.

DESIGN (external mutable state, NOT a JAX param):
  - The table is excluded from the optax pytree. The backbone (attention/MLP/embed)
    is still trained by optax as usual.
  - Forward: gather(ids) pulls the batch's n-gram rows from the host table; only
    those rows are moved to the accelerator (jnp.asarray on the gathered slice).
  - Update: sparse_sgd_update(ids, grads, lr) scatter-adds -lr*grad into the touched
    rows via np.add.at (handles duplicate ids by summing). lr carries ngram_lr_mult.
  - The gradient wrt the gathered embeddings E (d loss / d E) maps to the table by
    scattering at each order's ids (E is the SUM of per-order gathers, so every order
    contributes the same d loss/d E to its rows).

This is the mechanism the research_64b_engram_128k.json config's ngram_table_backend
= "ram"/"ssd" needs. Validated small-scale in verify_engram_offload.py (gather
correctness, sparse-update locality, host-side memory, loss decreases); full-scale
(2^29 rows / 300GB) requires the v5e-8 slice + host RAM.
"""
from __future__ import annotations

import numpy as np


class OffloadedEngramTable:
    """Host-resident (rows, dim) engram table with sparse gather + sparse SGD.

    backend="ram": table is a numpy array in host RAM.
    backend="ssd": table is an np.memmap on disk (path); pages stream in/out.
    Rows are gathered per batch; only touched rows take updates.
    """

    def __init__(self, rows: int, dim: int, dtype=np.float32,
                 backend: str = "ram", path: str | None = None, seed: int = 0):
        assert backend in ("ram", "ssd"), f"backend must be 'ram' or 'ssd', got {backend!r}"
        self.rows = int(rows)
        self.dim = int(dim)
        self.dtype = np.dtype(dtype)
        self.backend = backend
        self.path = path
        rng = np.random.default_rng(seed)
        if backend == "ssd":
            assert path, "ssd backend requires a path"
            # mode="w+" creates/truncates the mmap file (sparse on most FS)
            self.table = np.memmap(path, dtype=self.dtype, mode="w+",
                                   shape=(self.rows, self.dim))
            self.table[:] = 0
        else:
            self.table = np.zeros((self.rows, self.dim), dtype=self.dtype)
        # small random prefix so lookups are non-degenerate in tests
        pref = min(self.rows, 1 << 16)
        self.table[:pref] = (rng.standard_normal((pref, self.dim)) * 0.02).astype(self.dtype)
        self._updates = 0
        self._row_touches = 0

    # ---- forward: gather ----
    def gather(self, ids):
        """ids: (...,) int array -> (..., dim) embeddings (numpy, host-resident)."""
        ids = np.asarray(ids)
        return self.table[ids]

    def gather_to_device(self, ids, put_fn):
        """Gather then move to accelerator via put_fn (e.g. jax.device_put / sharding).

        Only the gathered rows cross to the device — never the full table.
        """
        return put_fn(self.gather(ids))

    # ---- backward: sparse SGD update ----
    def sparse_sgd_update(self, ids, grads, lr):
        """Scatter -lr*grads into touched rows. ids:(...,) int, grads:(...,dim).

        np.add.at sums gradients for duplicate ids (multiple positions/orders hitting
        the same row), which is the correct sparse gradient for a shared table.
        """
        ids = np.asarray(ids).reshape(-1)
        grads = np.asarray(grads, dtype=self.dtype).reshape(ids.shape[0], self.dim)
        delta = (-np.asarray(lr, dtype=self.dtype) * grads).astype(self.dtype)
        np.add.at(self.table, ids, delta)
        self._updates += 1
        self._row_touches += len(np.unique(ids))

    # ---- stats ----
    def host_bytes(self) -> int:
        return int(self.table.nbytes)

    def stats(self) -> dict:
        return {"backend": self.backend, "rows": self.rows, "dim": self.dim,
                "host_gb": round(self.host_bytes() / 1e9, 3),
                "updates": self._updates, "row_touches": self._row_touches}