"""From-scratch small-model trainer — model (Flax linen).

Mirrors the Tot-360M anchor architecture (measured 18.1K tok/s on Kaggle
TPU v5e-8): Qwen3-style decoder-only transformer.

  - RMSNorm, fp32 compute, cast back to param dtype
  - RoPE theta 10k, NeoX rotate-half (cat(-x2, x1))
  - GQA with per-head_dim QK-norm (shared 64-dim norm vectors, qwen3.cpp layout)
  - SwiGLU FFN, 8/3 expansion
  - Tied input/output embeddings
  - z-loss on logits

Kit extensions (config-gated, default off):
  - sliding-window attention on a layer pattern
  - fine-grained MoE + shared experts (DENSE-EVAL: all experts computed each
    step; correct + jit-stable, but size experts so total expert FLOPs stay
    ~1.5-2x a dense FFN. Sparse dispatch is a follow-up.)
  - hashed n-gram PLE (Engram-lite): rolling hash of the last n tokens ->
    table lookup -> gated residual injection at selected layers. Dense grads
    (fine for cells up to ~2**22 rows x 128 on a 128 GiB slice; larger tables
    need sparse-optimization work — see README).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.linen.initializers import truncated_normal


# ---------------------------------------------------------------- basics

class RMSNorm(nn.Module):
    eps: float = 1e-6

    @nn.compact
    def __call__(self, x):
        dtype = x.dtype
        xf = x.astype(jnp.float32)
        var = jnp.mean(jnp.square(xf), axis=-1, keepdims=True)
        xf = xf * jax.lax.rsqrt(var + self.eps)
        w = self.param("scale", nn.initializers.ones, (x.shape[-1],), jnp.float32)
        return (w * xf).astype(dtype)


def rope_cache(seq_len: int, head_dim: int, theta: float, dtype):
    """(cos, sin) each (seq_len, head_dim), NeoX layout."""
    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(emb).astype(dtype), jnp.sin(emb).astype(dtype)


def apply_rope(q, k, cos, sin):
    """q: (B, H, S, D), k: (B, Hkv, S, D); cos/sin: (S, D) broadcast."""
    c = cos[None, None]
    s = sin[None, None]

    def rot(x):
        h = x.shape[-1] // 2
        return jnp.concatenate([-x[..., h:], x[..., :h]], axis=-1)

    return q * c + rot(q) * s, k * c + rot(k) * s


def causal_mask(seq_len: int, dtype):
    i = jnp.arange(seq_len)
    keep = i[None, :] <= i[:, None]
    return jnp.where(keep, 0.0, jnp.finfo(dtype).min).astype(dtype)


def swa_mask(seq_len: int, window: int, dtype):
    """Attend to `window` tokens including self (j >= i - window + 1), causal."""
    i = jnp.arange(seq_len)
    keep = (i[None, :] <= i[:, None]) & (i[None, :] >= i[:, None] - window + 1)
    return jnp.where(keep, 0.0, jnp.finfo(dtype).min).astype(dtype)


def chunked_attention(q, k, v, eff_window: int, chunk_size: int, dtype):
    """Memory-efficient causal / sliding-window attention. NEVER materializes (S,S).

    q: (B,H,S,D); k/v: (B,H,S,D) with GQA heads already repeated to H. Loops query
    chunks; for each, gathers only the band of keys it can attend to and builds the
    causal (+window) mask on the fly. eff_window=0 -> full causal; >0 -> sliding
    window (band). Verified equal to dense logits+mask (verify_chunked_attn.py:
    fp32 max|d-c| <= 5e-7). This is what makes seq_len=131072 feasible: dense
    logits at 128K would be ~800GB/layer; the band is O(eff_window+chunk_size).
    """
    B, H, S, D = q.shape
    scale = math.sqrt(D)  # python float -> no dtype promotion (matches dense path)
    out = jnp.zeros_like(q)
    n_chunks = (S + chunk_size - 1) // chunk_size
    for c in range(n_chunks):
        q0 = c * chunk_size
        q1 = min(q0 + chunk_size, S)
        k0 = max(q0 - eff_window + 1, 0) if eff_window > 0 else 0
        k1 = q1
        qc = q[:, :, q0:q1, :]
        kc = k[:, :, k0:k1, :]
        vc = v[:, :, k0:k1, :]
        logits = (qc @ kc.transpose(0, 1, 3, 2)) / scale
        qpos = jnp.arange(q0, q1)
        kpos = jnp.arange(k0, k1)
        keep = kpos[None, :] <= qpos[:, None]
        if eff_window > 0:
            keep = keep & (kpos[None, :] >= qpos[:, None] - eff_window + 1)
        m = jnp.where(keep, 0.0, jnp.finfo(dtype).min).astype(dtype)[None, None]
        logits = logits + m
        attn = jax.nn.softmax(logits.astype(jnp.float32), axis=-1).astype(logits.dtype)
        out = out.at[:, :, q0:q1, :].set((attn @ vc).astype(dtype))
    return out


# ---------------------------------------------------------------- FFN

class SwiGLU(nn.Module):
    intermediate_size: int

    @nn.compact
    def __call__(self, x):
        gate = nn.Dense(self.intermediate_size, use_bias=False, name="gate_proj")(x)
        up = nn.Dense(self.intermediate_size, use_bias=False, name="up_proj")(x)
        down = nn.Dense(x.shape[-1], use_bias=False, name="down_proj")(
            nn.silu(gate) * up
        )
        return down


class MoEMLP(nn.Module):
    """Fine-grained MoE + shared experts. DENSE-EVAL (see module docstring)."""
    num_experts: int
    top_k: int
    num_shared: int
    expert_inter: int
    shared_inter: int
    hidden_size: int

    @nn.compact
    def __call__(self, x):
        b, s, h = x.shape
        router_logits = nn.Dense(self.num_experts, use_bias=False, name="router")(x)
        probs = jax.nn.softmax(router_logits.astype(jnp.float32), axis=-1)
        topv, topi = jax.lax.top_k(probs, self.top_k)
        topv = topv / (jnp.sum(topv, axis=-1, keepdims=True) + 1e-9)
        # (B, S, E) router weight per expert (0 when not top-k)
        oh = jax.nn.one_hot(topi, self.num_experts)
        w = jnp.sum(oh * topv[..., None], axis=2)

        y = jnp.zeros_like(x)
        for e in range(self.num_experts):
            ye = SwiGLU(intermediate_size=self.expert_inter, name=f"expert_{e}")(x)
            y = y + w[:, :, e:e + 1] * ye
        for e in range(self.num_shared):
            y = y + SwiGLU(intermediate_size=self.shared_inter, name=f"shared_{e}")(x)

        # switch-style load-balance aux loss: E * sum_e f_e * P_e
        counts = jnp.sum(jax.nn.one_hot(jnp.argmax(probs, axis=-1), self.num_experts),
                         axis=(0, 1))
        f = counts / (b * s)
        p = jnp.mean(probs, axis=(0, 1))
        aux = self.num_experts * jnp.sum(f * p)
        return y, aux


# ---------------------------------------------------------------- attention

class Attention(nn.Module):
    n_heads: int
    n_kv_heads: int
    head_dim: int
    use_qk_norm: bool
    eps: float
    chunk_size: int = 4096         # query-chunk size for the memory-efficient path

    @nn.compact
    def __call__(self, x, cos, sin, eff_window):
        b, s, _ = x.shape
        q = nn.Dense(self.n_heads * self.head_dim, use_bias=False, name="q")(x)
        k = nn.Dense(self.n_kv_heads * self.head_dim, use_bias=False, name="k")(x)
        v = nn.Dense(self.n_kv_heads * self.head_dim, use_bias=False, name="v")(x)
        q = q.reshape(b, s, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, s, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, s, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        if self.use_qk_norm:
            q = RMSNorm(eps=self.eps, name="q_norm")(q)
            k = RMSNorm(eps=self.eps, name="k_norm")(k)

        q, k = apply_rope(q, k, cos, sin)

        if self.n_heads != self.n_kv_heads:
            rep = self.n_heads // self.n_kv_heads
            k = jnp.repeat(k, rep, axis=1)
            v = jnp.repeat(v, rep, axis=1)

        # memory-efficient chunked attention (no (S,S) logits/mask — scales to 128K)
        cs = min(self.chunk_size, s)
        out = chunked_attention(q, k, v, eff_window, cs, q.dtype)
        out = out.transpose(0, 2, 1, 3).reshape(b, s, self.n_heads * self.head_dim)
        return nn.Dense(x.shape[-1], use_bias=False, name="o_proj")(out)


# ---------------------------------------------------------------- n-gram PLE

def ngram_ids(input_ids, order: int, rows: int):
    """Rolling hashed n-gram ids for orders 2..order. Returns list of (B, S) int32.

    Position s uses tokens [s-n+1 .. s]; left-padded with 0 for s < n-1.
    Hash: FNV-1a in uint32 with intentional wraparound (no x64 needed, no
    int32 overflow). Collisions are expected and acceptable — this is Engram-
    style hashed addressing; rows must be <= 2**31.
    """
    b, s = input_ids.shape
    basis = jnp.uint32(2166136261)
    prime = jnp.uint32(16777619)
    r = jnp.uint32(rows)
    ids = []
    for n in range(2, order + 1):
        h = jnp.full((b, s), basis, dtype=jnp.uint32)
        for i in range(n):
            shift = n - 1 - i
            tok = jnp.pad(input_ids, ((0, 0), (shift, 0)))[:, :s].astype(jnp.uint32)
            h = (h ^ tok) * prime
        h = h ^ (h >> jnp.uint32(13))
        h = h * jnp.uint32(0x5bd1E995)
        h = h ^ (h >> jnp.uint32(15))
        ids.append((h % r).astype(jnp.int32))
    return ids


class NGramPLE(nn.Module):
    """Engram-lite: hashed n-gram embedding + gated residual injection.

    offload=False (dense): the (rows, dim) table is a JAX parameter — fine for
    small tables, but a 64B-class engram (2^29 rows x 128 = ~256GB) cannot live in
    HBM. offload=True: the table is host-resident (engram_offload.
    OffloadedEngramTable) and stays OUT of the optax pytree; the caller gathers the
    batch's summed embeddings `e` (B, S, dim) on the host and passes them in, so
    only touched rows cross to the device. The backward grad wrt `e` is scattered
    back into the host table by the caller (sparse SGD). proj + gate remain
    trainable parameters in both modes.
    """
    order: int
    rows: int
    dim: int
    hidden_size: int
    gate_init: float = -3.0
    table_init_std: float = 0.02
    offload: bool = False

    @nn.compact
    def __call__(self, h, input_ids, e=None):
        b, s, _ = h.shape
        if self.offload:
            if e is None:
                raise ValueError(
                    "offloaded NGramPLE requires pre-gathered embeddings `e` "
                    "(B, S, dim) from the host table — the table is not a param here")
            emb = e  # host-gathered outside jit; the full table never materializes
        else:
            ids = ngram_ids(input_ids, self.order, self.rows)
            table = self.param(
                "table",
                lambda k, shape, *a: truncated_normal(self.table_init_std)(k, shape),
                (self.rows, self.dim),
            )
            embs = [jnp.take(table, id_flat.reshape(-1), axis=0).reshape(b, s, self.dim)
                    for id_flat in ids]
            emb = jnp.sum(jnp.stack(embs), axis=0)
        proj = nn.Dense(self.hidden_size, use_bias=False, name="proj")(emb)
        gate = jax.nn.sigmoid(
            self.param("gate", lambda k, shape, *a: jnp.full(shape, self.gate_init, jnp.float32), ())
        )
        return h + gate * proj


# ---------------------------------------------------------------- body

class DecoderLayer(nn.Module):
    cfg: object  # ModelConfig (static attr)

    @nn.compact
    def __call__(self, x, cos, sin, eff_window):
        h = RMSNorm(eps=self.cfg.rms_norm_eps, name="attn_norm")(x)
        attn = Attention(
            n_heads=self.cfg.num_attention_heads,
            n_kv_heads=self.cfg.num_key_value_heads,
            head_dim=self.cfg.head_dim,
            use_qk_norm=self.cfg.use_qk_norm,
            eps=self.cfg.rms_norm_eps,
            name="attn",
        )(h, cos, sin, eff_window)
        x = x + attn

        h = RMSNorm(eps=self.cfg.rms_norm_eps, name="mlp_norm")(x)
        if self.cfg.num_experts > 0:
            mlp, aux = MoEMLP(
                num_experts=self.cfg.num_experts,
                top_k=self.cfg.num_experts_per_tok,
                num_shared=self.cfg.num_shared_experts,
                expert_inter=self.cfg.moe_intermediate_size,
                shared_inter=self.cfg.shared_intermediate_size,
                hidden_size=self.cfg.hidden_size,
                name="mlp",
            )(h)
        else:
            mlp = SwiGLU(intermediate_size=self.cfg.intermediate_size, name="mlp")(h)
            aux = jnp.float32(0.0)
        x = x + mlp
        return x, aux


class ForCausalLM(nn.Module):
    cfg: object  # ModelConfig

    @nn.compact
    def __call__(self, input_ids, return_hidden=False, engram_e=None):
        cfg = self.cfg
        b, s = input_ids.shape
        dtype = jnp.bfloat16 if cfg.dtype == "bfloat16" else jnp.float32

        emb = self.param(
            "token_embed",
            lambda k, shape, *a: truncated_normal(0.02)(k, shape),
            (cfg.vocab_size, cfg.hidden_size),
            dtype,
        )
        x = jnp.take(emb, input_ids, axis=0)

        cos, sin = rope_cache(s, cfg.head_dim, cfg.rope_theta, dtype)
        # NOTE: no precomputed (S,S) masks — chunked_attention builds per-chunk
        # causal/window masks on the fly, so seq_len=131072 never materializes S*S.

        total_aux = jnp.float32(0.0)
        # engram table backend: "dense" = table is a JAX param; anything else
        # (ram/ssd) = host-resident OffloadedEngramTable whose embeddings `engram_e`
        # are gathered by the caller OUTSIDE jit and passed in (table stays out of
        # the optax pytree). See engram_offload.py + research_64b_engram_128k.json.
        ngram_offload = getattr(cfg, "ngram_table_backend", "dense") != "dense"
        # shared n-gram table: ONE module instance, called at each injection
        # layer (linen reuses its params across calls); per-layer: fresh names
        ngram_shared_mod = None
        if cfg.ngram_order > 0 and len(cfg.ngram_layers) > 0 and cfg.ngram_shared_table:
            ngram_shared_mod = NGramPLE(
                order=cfg.ngram_order, rows=cfg.ngram_table_rows, dim=cfg.ngram_dim,
                hidden_size=cfg.hidden_size, gate_init=cfg.ngram_gate_init,
                offload=ngram_offload, name="ngram_shared",
            )
        for i in range(cfg.num_hidden_layers):
            # n-gram injection BEFORE layer i (Engram injects at layer inputs)
            if cfg.ngram_order > 0 and i in cfg.ngram_layers:
                if ngram_shared_mod is not None:
                    x = ngram_shared_mod(x, input_ids, e=engram_e)
                else:
                    x = NGramPLE(
                        order=cfg.ngram_order, rows=cfg.ngram_table_rows,
                        dim=cfg.ngram_dim, hidden_size=cfg.hidden_size,
                        gate_init=cfg.ngram_gate_init, offload=ngram_offload,
                        name=f"ngram_l{i}",
                    )(x, input_ids, e=engram_e)
            use_swa = cfg.swa_period > 0 and cfg.swa_window > 0 and (i % cfg.swa_period == 0)
            eff_window = cfg.swa_window if use_swa else 0
            if getattr(cfg, "grad_checkpoint", False):
                # gradient checkpointing: forward saves only the layer input, backward
                # recomputes internals. Wrap the CALL in a function (remat cannot hash a
                # Flax module instance). Bind i/eff_window as DEFAULT args (by value):
                # (a) each layer's backward-recompute uses its own values, not the loop
                # variable's final value; (b) remat traces only x/cos/sin, leaving
                # eff_window concrete for chunked_attention's static band slicing +
                # `if eff_window > 0` branch.
                def _run(x, cos, sin, _i=i, _w=eff_window):
                    return DecoderLayer(cfg=cfg, name=f"layers_{_i}")(x, cos, sin, _w)
                x, aux = jax.remat(_run)(x, cos, sin)
            else:
                x, aux = DecoderLayer(cfg=cfg, name=f"layers_{i}")(x, cos, sin, eff_window)
            total_aux = total_aux + aux

        x = RMSNorm(eps=cfg.rms_norm_eps, name="final_norm")(x)
        if return_hidden:
            # hidden states before the tied lm_head — lets the loss chunk the
            # (S, vocab) projection instead of materializing full (B,S,V) logits.
            return x, total_aux
        if cfg.tie_word_embeddings:
            logits = x @ emb.T
        else:
            raise NotImplementedError("untied head not implemented (Tot anchor ties)")
        return logits, total_aux


def init_params(cfg: ModelConfig, seq_len: int, seed: int = 0, dtype_override: Optional[str] = None):
    import jax.random as random
    model = ForCausalLM(cfg=cfg)
    ids = jnp.zeros((1, seq_len), dtype=jnp.int32)
    # offloaded engram: the host table is NOT a param, but the forward still needs
    # an `e` to trace proj/gate. Pass a dummy (values irrelevant — proj/gate init
    # from their own inits, not from `e`). Dense path leaves engram_e=None.
    engram_e = None
    if getattr(cfg, "ngram_table_backend", "dense") != "dense" and cfg.ngram_order > 0:
        engram_e = jnp.zeros((1, seq_len, cfg.ngram_dim), dtype=jnp.float32)
    # jax.remat (grad_checkpoint) during init breaks Flax param collection: the
    # remat-wrapped DecoderLayer params come back as DynamicJaxprTracers (not
    # concrete arrays), which then fail jax.device_put ("... is not a valid JAX
    # type"). Disable remat for the INIT call ONLY — params are bit-identical
    # (remat is a training-time memory optimization; it never changes init
    # values). The caller's cfg keeps grad_checkpoint=True for training.
    _saved_gc = getattr(cfg, "grad_checkpoint", False)
    cfg.grad_checkpoint = False
    try:
        var = model.init(random.PRNGKey(seed), ids, engram_e=engram_e)
    finally:
        cfg.grad_checkpoint = _saved_gc
    return var["params"]


def param_count(cfg: ModelConfig) -> int:
    import jax.random as random
    model = ForCausalLM(cfg=cfg)
    ids = jnp.zeros((1, 4), dtype=jnp.int32)
    # offloaded engram: host table is not a param, but the forward still needs an
    # `e` to trace. Counts backbone + proj/gate (dense params -> MFU); the host
    # engram table is reported separately (rows x dim), not part of this count.
    engram_e = None
    if getattr(cfg, "ngram_table_backend", "dense") != "dense" and cfg.ngram_order > 0:
        engram_e = jnp.zeros((1, 4, cfg.ngram_dim), dtype=jnp.float32)
    var = jax.eval_shape(lambda: model.init(random.PRNGKey(0), ids, engram_e=engram_e))
    leaves = jax.tree_util.tree_leaves(var["params"])
    return sum(int(jnp.size(l)) for l in leaves)


def loss_fn(cfg: ModelConfig, params, input_ids, labels):
    """CE with -100 label masking + z-loss (+ MoE aux if provided)."""
    model = ForCausalLM(cfg=cfg)
    logits, total_aux = model.apply({"params": params}, input_ids)
    logits = logits.astype(jnp.float32)
    logp = jax.nn.log_softmax(logits, axis=-1)
    tok_loss = -jnp.take_along_axis(logp, labels[..., None].astype(jnp.int32), axis=-1)[..., 0]
    valid = labels != -100
    n_valid = jnp.sum(valid.astype(jnp.float32))
    ce = jnp.sum(tok_loss * valid.astype(jnp.float32)) / jnp.maximum(n_valid, 1.0)
    lse = jax.nn.logsumexp(logits, axis=-1)
    z = jnp.mean(jnp.square(lse))
    total = ce + cfg.z_loss_weight * z
    if cfg.num_experts > 0 and cfg.aux_loss_coeff > 0:
        total = total + cfg.aux_loss_coeff * total_aux
    return total, {"ce": ce, "z": z, "aux": total_aux, "logits_lse": lse}


def chunked_ce_loss(cfg: ModelConfig, params, input_ids, labels, chunk_size: int = 4096,
                    engram_e=None):
    """Memory-efficient CE + z-loss for long context.

    loss_fn materializes full (B,S,vocab) fp32 logits + log_softmax — at
    seq_len=131072 that is ~31GB/device and is the REAL memory wall (attention
    is already bounded by chunked_attention + grad_checkpoint). This projects
    hidden->logits in S-chunks and remats each chunk so backward RECOMPUTES it
    instead of saving every chunk's (B,chunk,V). Mathematically identical to
    loss_fn (per-position CE/z-loss are independent along S):
      ce = sum(-log_softmax(logits)[label] * valid) / sum(valid)
      z  = mean(logsumexp(logits)^2)
    Peak (S,vocab) memory is one chunk (~chunk_size*vocab*4B), not the sequence.
    Requires ForCausalLM(..., return_hidden=True) + tied embeddings.
    """
    model = ForCausalLM(cfg=cfg)
    hidden, aux = model.apply({"params": params}, input_ids, return_hidden=True,
                              engram_e=engram_e)
    emb = params["token_embed"]                      # tied lm_head (vocab, hidden)
    b, s = input_ids.shape

    def _recon(hc, lc, emb):
        lg = (hc @ emb.T).astype(jnp.float32)        # (B, cs, V)
        lse = jax.nn.logsumexp(lg, axis=-1)          # (B, cs)
        tok = lse - jnp.take_along_axis(            # == -log_softmax(lg)[lc]
            lg, lc[..., None].astype(jnp.int32), axis=-1)[..., 0]
        valid = (lc != -100).astype(jnp.float32)
        return jnp.sum(tok * valid), jnp.sum(valid), jnp.sum(jnp.square(lse))

    _recon_rc = jax.remat(_recon)
    n_chunks = (s + chunk_size - 1) // chunk_size
    ce_num = jnp.float32(0.0)
    n_valid = jnp.float32(0.0)
    z_sum = jnp.float32(0.0)
    for c in range(n_chunks):
        s0 = c * chunk_size
        s1 = min(s0 + chunk_size, s)
        a, nv, zc = _recon_rc(hidden[:, s0:s1, :], labels[:, s0:s1], emb)
        ce_num = ce_num + a
        n_valid = n_valid + nv
        z_sum = z_sum + zc
    ce = ce_num / jnp.maximum(n_valid, 1.0)
    z = z_sum / jnp.float32(b * s)
    total = ce + cfg.z_loss_weight * z
    if cfg.num_experts > 0 and cfg.aux_loss_coeff > 0:
        total = total + cfg.aux_loss_coeff * aux
    return total, {"ce": ce, "z": z, "aux": aux}