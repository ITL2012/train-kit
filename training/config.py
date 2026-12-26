"""Model + training configuration for the small-model training kit.

Architecture baseline mirrors the measured Tot-360M anchor (345,359,296 params,
Kaggle TPU v5e-8, ~18,100 tok/s @ seq 1024): Qwen3-style decoder, RMSNorm
(fp32 compute), RoPE theta 10k (NeoX rotate-half), GQA, per-head_dim QK-norm,
SwiGLU 8/3, tied embeddings, z-loss.

Kit extensions are config-gated and default OFF (dense baseline):
  - MoE (fine-grained experts + shared experts; dense-eval implementation)
  - hashed n-gram PLE injection (Engram-lite) at selected layers
  - sliding-window attention on a layer pattern
  - vocab 32K vs 64K (Phase-0 decision; never retokenize mid-program)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple


@dataclass
class ModelConfig:
    # --- core (Tot-360M mirror defaults scaled to a 130M cell) ---
    vocab_size: int = 32000
    hidden_size: int = 768
    intermediate_size: int = 2048
    num_hidden_layers: int = 18
    num_attention_heads: int = 12
    num_key_value_heads: int = 4          # GQA 3:1
    head_dim: int = 64
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    use_qk_norm: bool = True
    z_loss_weight: float = 1e-4
    dtype: str = "float32"               # master-weight dtype; compute precision via TrainConfig.matmul_precision (bf16 on TPU)

    # --- sliding-window attention pattern (0 = full attention everywhere) ---
    swa_window: int = 0                   # tokens attended (incl. self) when SWA on
    swa_period: int = 0                   # layer i uses SWA when i % swa_period == 0
    # per-layer jax.remat gradient checkpointing: forward saves only the layer input,
    # backward recomputes internals. Cuts saved-activation memory ~layers-fold.
    # REQUIRED for long context: without it the chunked kernel still SAVES each
    # layer's attention softmax (O(B*H*S*window)) -> max ~6K seq on a 16GB chip;
    # with it, ~285K. Outputs are identical (remat is transparent); costs ~30% compute.
    grad_checkpoint: bool = False

    # --- MoE (num_experts = 0 -> dense FFN) ---
    num_experts: int = 0
    num_experts_per_tok: int = 0         # top-k routed
    num_shared_experts: int = 0          # always-on, weight 1
    moe_intermediate_size: int = 0       # per-expert FFN width
    shared_intermediate_size: int = 0
    aux_loss_coeff: float = 0.0          # load-balance loss weight (switch-style)
    # NOTE: dense-eval implementation computes ALL experts every step. Size so
    #   num_experts * moe_intermediate_size ~= 1.5-2x intermediate_size, or the
    #   cells run slower than dense. True sparse dispatch (texmex-style) is a
    #   follow-up; see training/README.md.

    # --- hashed n-gram PLE (Engram-lite); ngram_order = 0 -> off ---
    ngram_order: int = 0                 # max n-gram order (injects orders 2..order)
    ngram_table_rows: int = 0            # e.g. 2**20 for cells
    ngram_dim: int = 128
    ngram_layers: Tuple[int, ...] = ()  # layer indices to inject at (e.g. (2, 6))
    ngram_shared_table: bool = True     # one table shared across injection layers
    ngram_gate_init: float = -3.0       # sigmoid gate logit init (~0.047 open)
    ngram_lr_mult: float = 0.1          # SGD lr multiplier for the table group
    # --- engram table backend (64B-class offload path) ---
    # "dense" = in-HBM jnp.take table (validated ceiling ~2^22 rows x 128 on v5e-8).
    # "ram"/"ssd" = offloaded table for 64B-class engrams (~2^29 rows x 128 = 64B
    #   params, ~256GB fp32 master): table lives in host RAM / mmap'd SSD, rows are
    #   gathered per-batch and only touched rows take sparse updates. OFFLOAD RUNTIME
    #   IS THE PENDING BUILD — only "dense" is wired in model.py today.
    ngram_table_backend: str = "dense"
    ngram_offload_budget_gb: float = 0.0   # host-RAM budget when backend="ram"

    def num_experts_per_tok_ok(self) -> bool:
        return self.num_experts == 0 or (1 <= self.num_experts_per_tok <= self.num_experts)


@dataclass
class TrainConfig:
    # --- budget ---
    max_steps: int = 10000
    seq_len: int = 1024                  # Tot-360M anchor trained at 1024
    global_batch_size: int = 256         # tokens-per-step across all devices * seq? no: sequences
    grad_accum: int = 1
    ce_chunk_size: int = 4096            # chunked-CE S-chunk: bounds (chunk,vocab) logits memory at long seq_len
    max_hours: float = 8.5               # Kaggle session guard: save + exit cleanly
    # --- optimizer ---
    optimizer: str = "muon"              # "muon" | "normuon" | "adamw"
    lr: float = 3e-3                     # peak LR (muon group scale applied inside)
    lr_adam_mult: float = 1.0            # adam/embedding LR = lr * mult
    beta1: float = 0.9
    beta2: float = 0.95
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    weight_decay: float = 0.1
    adam_wd: float = 0.0                 # decoupled WD on adam group (0 = none)
    clip_grad_norm: float = 0.0          # 0 = no clipping (muon is NS-normalized)
    # NOTE: NorMuon IS implemented (optimizer="normuon"; arXiv:2510.05491). Cautious
    # weight decay is NOT implemented; batch ramp IS (schedule.accum_at, train.py).
    # --- schedule ---
    schedule: str = "wsd"                # "wsd" | "wsd_cos" | "cosine"
    warmup_frac: float = 0.02            # of max_steps
    decay_frac: float = 0.5              # of max_steps (stable = 1 - warmup - decay)
    min_lr_frac: float = 0.1
    batch_ramp_steps: int = 0            # 0 = off; else grad-accum ramps to target over N steps
    # --- logging / eval ---
    log_steps: int = 10
    ckpt_steps: int = 500
    eval_steps: int = 500
    keep_ckpt: int = 2                   # checkpoints retained on the 20 GB disk
    peak_flops: float = 8 * 197e12       # v5e-8 slice bf16 peak (for MFU logging)
    # --- misc ---
    seed: int = 0
    matmul_precision: str = "bfloat16"   # "bfloat16" on TPU; "highest" on CPU smoke


@dataclass
class DataConfig:
    # CPT mix recipe (A2). Sources registered in data.py; weights are token fractions.
    mix: dict = field(default_factory=lambda: {
        "fineweb-edu": 0.55,
        "kapcode": 0.30,
        "megamath": 0.15,
    })
    general_floor: float = 0.25          # min fraction of tokens from general/web sources
    total_tokens: float = 3e9            # CPT budget (A2: 2-5B)
    tokenizer: str = ""                  # path to existing tokenizer.json; "" = train new
    tokenizer_vocab: int = 32000         # used when training a new BPE
    tokenizer_sample_chars: int = 1e8    # chars sampled to train the tokenizer
    cache_dir: str = "/kaggle/working/data"
    cache_budget_gb: float = 6.0         # packed-shard budget (20 GB disk shared w/ ckpts)
    num_workers: int = 4


@dataclass
class KitConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    @staticmethod
    def load(path: str) -> "KitConfig":
        with open(path) as f:
            d = json.load(f)
        def sec(name):
            return {k: v for k, v in d.get(name, {}).items() if not k.startswith("_")}
        return KitConfig(
            model=ModelConfig(**sec("model")),
            train=TrainConfig(**sec("train")),
            data=DataConfig(**sec("data")),
        )

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


# --- frozen reference configs (plan §3 / Appendix A) -------------------------

def tot360m_config() -> ModelConfig:
    """Exact Tot-360M anchor spec (345,359,296 params) for comparability."""
    return ModelConfig(
        vocab_size=32000, hidden_size=960, intermediate_size=2560,
        num_hidden_layers=32, num_attention_heads=15, num_key_value_heads=5,
        head_dim=64, max_position_embeddings=4096, tie_word_embeddings=True,
        use_qk_norm=True, z_loss_weight=1e-4,
    )


def cell_130m(**over) -> ModelConfig:
    """130M dense cell baseline (18L x 768, GQA 3:1, SwiGLU 8/3-ish, tied 32K)."""
    c = ModelConfig(
        vocab_size=32000, hidden_size=768, intermediate_size=2048,
        num_hidden_layers=18, num_attention_heads=12, num_key_value_heads=4,
        head_dim=64, max_position_embeddings=4096, tie_word_embeddings=True,
        use_qk_norm=True, z_loss_weight=1e-4,
    )
    for k, v in over.items():
        setattr(c, k, v)
    return c


def smoke_tiny() -> ModelConfig:
    """CPU smoke-test config (< 1M params)."""
    return ModelConfig(
        vocab_size=999, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, max_position_embeddings=512, dtype="float32",
        z_loss_weight=1e-4,
    )