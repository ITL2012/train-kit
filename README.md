# train-kit — training code + check kit for the small-model program

Companion to `small-model-final-plan-2026-12.md`. Two parts:

- `training/` — the from-scratch trainer (JAX/Flax, Kaggle TPU v5e-8 target).
  Lands as a nested `training/` tree — Kaggle expands zip uploads server-side.
  Mount path (new-style): `/kaggle/input/datasets/isaacleiderisaac/train-kit-small-model/`
  — the legacy `/kaggle/input/<slug>` path does NOT exist. Verified by kernel.
- check-kit files at this level (`probe_eval.py`, `probes.example.jsonl`,
  `serve_engram.sh`) — the §5 evaluation protocol.

The operator runs everything; nothing here trains on the Mac.

## training/ — what it is

A single-stack JAX + Flax trainer mirroring the measured Tot-360M v5e-8
anchor (345,359,296 params exactly — `smoke_test.py` asserts it): Qwen3-style
decoder, RMSNorm (fp32 compute), RoPE 10k NeoX, GQA, per-head_dim QK-norm,
SwiGLU, tied embeddings, z-loss. Muon (quintic Newton–Schulz) for 2-D matrices,
manual AdamW for embeddings/norms/router, SGD-momentum for the n-gram table.
WSD schedule default; fp32 master weights + bf16 matmul precision.

All extensions are config-gated and OFF by default (ablate before combining):
SWA layer pattern, dense-eval MoE + shared experts, hashed n-gram PLE
(FNV-1a uint32 addressing, Engram-style), vocab 32K/64K.

### Files

| file | role |
|---|---|
| `config.py` | ModelConfig/TrainConfig/DataConfig + presets (`smoke_tiny`, `cell_130m`, `tot360m_config`) |
| `model.py` | Flax linen `ForCausalLM`, MoE, n-gram PLE, `param_count`, `init_params`, `loss_fn` |
| `optim.py` | Muon + AdamW + SGD-momentum `SplitOptimizer` (msgpack-safe: array-only state, `sep='/'` flattening) |
| `schedule.py` | WSD / WSD+cosine / cosine LR + batch ramp |
| `data.py` | `SOURCES` registry (§1.3–1.4 CPT shortlist incl. UltraData-Math), streaming → packed uint16 shards, BPE tokenizer training, general-text floor |
| `train.py` | SPMD loop, msgpack ckpt/resume, `--max-hours` session guard, `metrics.jsonl`, est-MFU |
| `generate.py` | greedy/nucleus sampling from a ckpt (no KV cache; sanity/probe spot-tests) |
| `prepare_sft.py` | A3 prep: v10.3 + v2 + frontier-synthetic repos (aai-sft, solace, fable5-premium-v2) → packed shards; blocks or chatml rendering, token-level assistant-span masking via offsets |
| `inspect_sources.py` | prints each source's schema + HF hub metadata — run BEFORE any big download |
| `probe_gen.py` | ollama-free probe generation/scoring from kit ckpts (paired A/B for the §0 promotion rule) |
| `smoke_test.py` | 47-check CPU suite (no TPU, no downloads, ~3 min); artifacts in `smoke_work/` |
| `requirements-v5e8.txt` | pinned deps (check what the Kaggle image preinstalls first) |

### Configs

| config | purpose |
|---|---|
| `smoke_tiny.json` | CPU validation (vocab 999, 2 layers, 30 steps) |
| `cell_130m_muon_wsd.json` | Track-B baseline cell: 130M, Muon, WSD, 1B tok |
| `cell_130m_adamw_cos.json` | control arm (AdamW + cosine) |
| `cell_130m_ngram.json` | B3: + hashed n-gram PLE (2^20 rows × 128, layers 2+6) |
| `ref_345m.json` | the Tot-360M anchor replica (345,359,296 params, 3B tok) |
| `cpt_mix_a2.json` | A2 CPT mix recipe (3B tok, ≥25% general floor) |
| `t4_test.json` | Kaggle T4 GPU validation: 130M arch, fp32, seq 512, 150 steps, guard 1.5 h |
| `sft_long_16k.json` | A3 long-context anneal: seq 16384, rope_theta 500k, lr 0.005 (plan §9) |

### Kaggle quickstart (TPU v5e-8)

```bash
# 0. check what the image already has (often preinstalls jax + libtpu)
python -c "import jax; print(jax.__version__, jax.device_count())"
pip install -r requirements-v5e8.txt   # only if needed

# 1. validate the dataset specs (columns/configs are best-guess from HF cards)
python inspect_sources.py fineweb-edu kapcode megamath

# 2. CPU smoke (optional, ~3 min): 47/47 must pass before burning TPU hours
python smoke_test.py

# 3. pack data (tokenizer trains from the sample; shards cache under the
#    config's data.cache_dir, e.g. /kaggle/working/data)
python data.py --config configs/cell_130m_muon_wsd.json --pack

# 4. train (sessions ≤ 8.5 h; the guard saves + exits 0, --resume continues)
python train.py --config configs/cell_130m_muon_wsd.json \
    --data-dir /kaggle/working/data --out /kaggle/working/run1 \
    --max-hours 8.5
python train.py --config configs/cell_130m_muon_wsd.json \
    --data-dir /kaggle/working/data --out /kaggle/working/run1 \
    --resume --max-hours 8.5          # next session

# 5. sanity + probes
python generate.py --config configs/cell_130m_muon_wsd.json \
    --out /kaggle/working/run1 --tokenizer /kaggle/working/data/tokenizer.json \
    --prompt "def merge_sort" --max-new 64
python probe_gen.py --config configs/cell_130m_muon_wsd.json \
    --out /kaggle/working/run1 --tokenizer /kaggle/working/data/tokenizer.json \
    --probes ../probes.frozen.jsonl --max-new 128 --temperature 0
```

`--synthetic` on train.py runs the loop on random tokens (CI without data).

### SFT (A3) — the user's frontier corpora

```bash
python prepare_sft.py --inspect --inspect-which v10.3   # verify field names first
# new frontier-synthetic SFT repos: aai-sft (438K rows/7.3B tok, decontaminated),
# solace (multi-teacher), fable5-premium-v2 (100K agent traces) — inspect each
# before download; --template auto renders messages rows as chatml
HF_TOKEN=*** python prepare_sft.py --which v2 \
    --tokenizer /kaggle/working/data/tokenizer.json \
    --out /kaggle/working/sft --limit 1000          # then full run (or --which both)
# field names differ? override: --field-map '{"text": "***"}'

# train SFT mode instead of CPT:
python train.py --config configs/cell_130m_muon_wsd.json \
    --data-dir /kaggle/working/data --out /kaggle/working/run-sft \
    --sft-dir /kaggle/working/sft/v2 --max-hours 8.5
```

Train from the hub checkpoints, not local `work/shards/`. Exclude
`openai/gsm8k`, `meta-math/MetaMathQA`, `open-r1/OpenR1-Math-220k`,
`open-r1/codeforces-cots` from the probe set (contamination).

### Known limits (documented in code)

- MoE is dense-eval (all experts every step); no sparse dispatch.
- n-gram table grads are dense (fine to ~2^22 rows × 128 on a 128 GiB slice).
- No NorMuon / cautious weight decay (batch ramp only).
- Source column/config names are best-guess from HF cards — `inspect_sources.py`
  is the gate before any large download.
- No KV cache in generate/probe_gen (short generations only).

## check kit (this level)

- `probe_eval.py` — paired probe evaluation against ollama. Wilson 95% CIs,
  paired differences vs baseline, per-type breakdowns. Writes `report.md` +
  `results.json` + `completions.json` to `--out`.
- `probes.example.jsonl` — schema example (6 generic probes). Phase 0 replaces
  these with ≥300 domain probes from held-out corpus slices: same fields, zero
  train/eval overlap.
- `serve_engram.sh` — grounded command lines for the §4 Engram experiments
  (Strata packs, llama.cpp `--ple`, `.plepatch` notes). Env placeholders;
  nothing downloads automatically.

## Probe schema

{"id": "d001", "prompt": "...", "expected": ["accepted a", "accepted b"],
 "source_doc": "doc_042", "type": "factual|tool|reasoning"}

Scoring is case/space-normalized substring: any accepted string found in
the completion scores 1.0. For open-ended probes, add regex or LLM-judge
scorers before Track A3 (plan §5 caveat — judge bias is a known failure mode).

## Usage

Smoke test (works against a local ollama):

    python3 probe_eval.py --probes probes.example.jsonl \
        --models qwen3.5:4b-mlx --out results/smoke

Real run (Phase-0 frozen set, A2 vs A1 base):

    python3 probe_eval.py --probes probes.frozen.jsonl \
        --models a2-cpt:latest,a3-distilled:latest,a4-int4:latest \
        --baseline a1-base:latest --out results/week-06

Engram serving:

    TRUNK_GGUF=/models/trunk-Q4_K_M.gguf \
    ENGRAM_GGUF=/models/engram-Q8_0.gguf bash serve_engram.sh

## Hard-won harness rules (baked into probe_eval.py)

- `/api/chat` with `think: false` — thinking models otherwise burn the
  whole token budget in the reasoning block (phase-1 RAG scored 0% before
  this fix).
- Retry on `done_reason=load` (cold MLX loads) — up to 40 attempts, 2 s
  sleeps, plus a context-matched warm-up call before timing.
- `temperature: 0`, bounded `num_predict` (default 128).
- Keep runs under the 420 s tool cap when driving from an agent; batch
  probes across calls for large sets.