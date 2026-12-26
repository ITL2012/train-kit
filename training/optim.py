"""Optimizer: Muon (2D matrices) + AdamW (embeddings/norms/router) + SGD-momentum
(n-gram table), routed by param path.

Muon recipe = the widely-deployed modded-nanogpt version:
  - EMA momentum buffer:  m <- beta*m + (1-beta)*g
  - nesterov blend:       g_eff <- (1-beta)*g + beta*m   (if nesterov)
  - Newton-Schulz quintic (5 steps, coeffs 3.4445/-4.7750/2.0315)
  - scale by sqrt(max(1, rows/cols))
  - decoupled weight decay added to the update

NorMuon IS implemented (normuon_tx, muon_variant="normuon"): Muon + a per-neuron
(row-wise) second-moment normalizer on the orthogonalized update, rescaled so the
update's Frobenius norm matches Muon's (effective LR unchanged). Reported ~21.7%
fewer steps vs AdamW / +11.3pp vs Muon on 1.1B pretraining (arXiv:2510.05491,
ICML'26 spotlight); same lr/momentum defaults as Muon are a good start.
NOT implemented (verify before claiming): cautious weight decay. Batch ramp IS
implemented in schedule.accum_at (train.py honors it).
"""
from __future__ import annotations

import math
from typing import Callable, Dict

import jax
import jax.numpy as jnp
from flax.traverse_util import flatten_dict, unflatten_dict


def newton_schulz(G, steps: int = 5, eps: float = 1e-7):
    """Quintic Newton-Schulz orthogonalization (modded-nanogpt coefficients)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G
    transposed = G.shape[0] > G.shape[1]
    if transposed:
        X = X.T
    X = X / (jnp.linalg.norm(X) + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


def muon_tx(learning_rate: float, momentum: float = 0.95, nesterov: bool = True,
            weight_decay: float = 0.0, ns_steps: int = 5):
    """Custom optax-compatible transformation for the Muon group."""
    def init_fn(params):
        return {"m": jax.tree_util.tree_map(jnp.zeros_like, params)}

    def update_fn(grads, state, params=None):
        m = jax.tree_util.tree_map(
            lambda mm, g: momentum * mm + (1.0 - momentum) * g, state["m"], grads
        )

        def per(p, g, mm):
            g_eff = (1.0 - momentum) * g + momentum * mm if nesterov else mm
            X = newton_schulz(g_eff, ns_steps)
            scale = 1.0
            if p.ndim == 2:
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
            upd = X * scale
            if weight_decay and params is not None:
                upd = upd + weight_decay * p
            return -learning_rate * upd

        updates = jax.tree_util.tree_map(per, params, grads, m)
        return updates, {"m": m}

    return _Tx(init_fn, update_fn)


def normuon_tx(learning_rate: float, momentum: float = 0.95, beta2: float = 0.95,
               nesterov: bool = True, weight_decay: float = 0.0, ns_steps: int = 5,
               eps: float = 1e-8):
    """NorMuon (Neuron-wise Normalized Muon), arXiv:2510.05491 / ICML'26 spotlight.

    Muon orthogonalizes the momentum via Newton-Schulz, but the resulting updates
    have non-uniform per-neuron (row) norms, so a few neurons dominate. NorMuon
    keeps a per-row second moment of the orthogonalized update and divides each row
    by it (Adam-style, row-wise), then RESCALES the whole matrix so its Frobenius
    norm equals what Muon would have produced (||O||_F * aspect-scale). Net: balanced
    per-neuron step sizes at Muon's effective learning rate — same lr/momentum
    defaults transfer. Operates on the flat {path: array} subtree SplitOptimizer
    passes in (muon group == 2D matrices only).
    """
    def init_fn(params):
        m = {k: jnp.zeros_like(v) for k, v in params.items()}
        v = {}
        for k, arr in params.items():
            v[k] = (jnp.zeros((arr.shape[0], 1), arr.dtype) if arr.ndim == 2
                    else jnp.zeros_like(arr))
        return {"m": m, "v": v, "t": jnp.zeros((), jnp.int32)}

    def update_fn(grads, state, params=None):
        t = state["t"] + 1
        bc2 = 1.0 - beta2 ** t.astype(jnp.float32)
        new_m, new_v, updates = {}, {}, {}
        for k, g in grads.items():
            mm, vv = state["m"][k], state["v"][k]
            p = params[k] if params is not None else None
            m_new = momentum * mm + (1.0 - momentum) * g
            new_m[k] = m_new
            g_eff = (1.0 - momentum) * g + momentum * mm if nesterov else mm
            if p is not None and p.ndim == 2:
                rows, cols = p.shape
                O = newton_schulz(g_eff, ns_steps)
                row_sq = jnp.sum(jnp.square(O), axis=1, keepdims=True)   # [rows,1]
                v_new = beta2 * vv + (1.0 - beta2) * row_sq
                O_norm = O / jnp.sqrt(v_new / bc2 + eps)                  # row-wise
                scale = math.sqrt(max(1.0, rows / cols))
                # rescale so ||update||_F matches Muon's (||O||_F * scale)
                target = jnp.linalg.norm(O) * scale
                O_norm = O_norm * (target / (jnp.linalg.norm(O_norm) + eps))
                upd = O_norm
            else:
                v_new = vv
                upd = g_eff            # defensive; router keeps non-2D out of this group
            new_v[k] = v_new
            if weight_decay and p is not None:
                upd = upd + weight_decay * p
            updates[k] = -learning_rate * upd
        return updates, {"m": new_m, "v": new_v, "t": t}

    return _Tx(init_fn, update_fn)


class _Tx:
    """Minimal optax-shaped transformation (init/update)."""
    def __init__(self, init_fn, update_fn):
        self._init, self._update = init_fn, update_fn

    def init(self, params):
        return self._init(params)

    def update(self, grads, state, params=None):
        return self._update(grads, state, params)


def adamw_tx(learning_rate: float, b1: float = 0.9, b2: float = 0.95, eps: float = 1e-8,
             weight_decay: float = 0.0):
    """Manual AdamW with dict state. (optax's namedtuple state breaks msgpack
    serialization and jit arg passing; semantics match optax.adamw: bias-
    corrected moments, decoupled WD, update = -lr*(m_hat/(sqrt(v_hat)+eps) + wd*p).)"""
    def init_fn(params):
        return {"t": jnp.zeros((), jnp.int32),
                "m": jax.tree_util.tree_map(jnp.zeros_like, params),
                "v": jax.tree_util.tree_map(jnp.zeros_like, params)}

    def update_fn(grads, state, params=None):
        t = state["t"] + 1
        bc1 = 1.0 - b1 ** t.astype(jnp.float32)
        bc2 = 1.0 - b2 ** t.astype(jnp.float32)
        m = jax.tree_util.tree_map(lambda mm, g: b1 * mm + (1 - b1) * g,
                                   state["m"], grads)
        v = jax.tree_util.tree_map(lambda vv, g: b2 * vv + (1 - b2) * jnp.square(g),
                                   state["v"], grads)
        upd = jax.tree_util.tree_map(
            lambda mm, vv: (mm / bc1) / (jnp.sqrt(vv / bc2) + eps), m, v)
        if weight_decay and params is not None:
            upd = jax.tree_util.tree_map(lambda u, p: u + weight_decay * p, upd, params)
        updates = jax.tree_util.tree_map(lambda u: -learning_rate * u, upd)
        return updates, {"t": t, "m": m, "v": v}

    return _Tx(init_fn, update_fn)


def sgd_tx(learning_rate: float, momentum: float = 0.9):
    """Heavy-ball SGD with dict state (for the hashed n-gram table group)."""
    def init_fn(params):
        return {"m": jax.tree_util.tree_map(jnp.zeros_like, params)}

    def update_fn(grads, state, params=None):
        m = jax.tree_util.tree_map(lambda mm, g: momentum * mm + g, state["m"], grads)
        return jax.tree_util.tree_map(lambda x: -learning_rate * x, m), {"m": m}

    return _Tx(init_fn, update_fn)


def route_path(path: str, arr, use_muon: bool = True) -> str:
    """Route a param to an optimizer group by path/shape."""
    if not use_muon:
        return "adam"
    if "token_embed" in path:
        return "adam"          # tied embeddings -> AdamW
    if "ngram" in path:
        return "sgd"           # hashed table: dense grads, momentum SGD
    if arr.ndim == 1 or "router" in path or "bias" in path:
        return "adam"
    if arr.ndim == 2:
        return "muon"
    return "adam"


class SplitOptimizer:
    """Splits the param tree into muon/adam/sgd subtrees, applies each group's
    transformation, rejoins updates. Global-norm clip applied before splitting."""

    def __init__(self, lr: float, lr_adam_mult: float = 1.0, ngram_lr_mult: float = 0.1,
                 beta1: float = 0.9, beta2: float = 0.95, eps: float = 1e-8,
                 muon_momentum: float = 0.95, muon_nesterov: bool = True,
                 muon_ns_steps: int = 5, weight_decay: float = 0.1, adam_wd: float = 0.0,
                 clip_grad_norm: float = 0.0, use_muon: bool = True,
                 muon_variant: str = "muon"):
        self.use_muon = use_muon
        self.clip = clip_grad_norm
        adam = adamw_tx(lr * lr_adam_mult, beta1, beta2, eps=eps, weight_decay=adam_wd)
        if muon_variant == "normuon":
            muon_group = normuon_tx(lr, muon_momentum, beta2, muon_nesterov,
                                    weight_decay, muon_ns_steps, eps)
        else:
            muon_group = muon_tx(lr, muon_momentum, muon_nesterov, weight_decay, muon_ns_steps)
        self.tx = {
            "muon": muon_group,
            "adam": adam,
            "sgd": sgd_tx(lr * ngram_lr_mult, 0.9),
        }
        if not use_muon:
            self.tx = {"adam": adam}

    def init(self, params):
        flat = flatten_dict(params, sep='/')
        groups: Dict[str, dict] = {k: {} for k in self.tx}
        self._routes = {}
        for path, arr in flat.items():
            g = route_path(path, arr, self.use_muon)
            groups[g][path] = arr
            self._routes[path] = g
        self._template = params
        # groups live on the instance (NOT in opt_state): opt_state must stay a
        # pure array tree so it survives jax.jit args and msgpack serialization
        self._groups = {g: list(v.keys()) for g, v in groups.items()}
        state = {}
        for g, sub in groups.items():
            if sub:
                state[g] = self.tx[g].init(sub)
        return state

    def update(self, grads, state, params=None):
        if self.clip and self.clip > 0:
            flat_g = flatten_dict(grads, sep='/')
            total = jnp.sqrt(sum(float(jnp.sum(jnp.square(g))) for g in flat_g.values()))
            scale = jnp.minimum(1.0, self.clip / (total + 1e-6))
            grads = jax.tree_util.tree_map(lambda g: g * scale, grads)

        flat_g = flatten_dict(grads, sep='/')
        flat_p = flatten_dict(params, sep='/') if params is not None else None
        updates_flat = {}
        new_state = {}
        for g, paths in self._groups.items():
            if not paths or g not in state:
                continue
            sub_g = {p: flat_g[p] for p in paths}
            sub_p = {p: flat_p[p] for p in paths} if flat_p is not None else None
            upd, st = self.tx[g].update(sub_g, state[g], sub_p)
            updates_flat.update(upd)
            new_state[g] = st
        updates = unflatten_dict(updates_flat, sep='/')
        return updates, new_state