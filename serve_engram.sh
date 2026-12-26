#!/usr/bin/env bash
# Engram serving experiments — final plan §4.
# Grounded flags: Strata packs (Compact 11.49 GB / Balanced 22.64 GB) [160],
# Mac M1+/macOS 15+ [159], Intel Arc Linux support [166], llama.cpp external
# PLE table via --ple + -ot per_layer_token_embd=CPU [162], .plepatch [109].
# This script downloads nothing — set the weight paths first.
set -uo pipefail

TRUNK_GGUF="${TRUNK_GGUF:-}"     # Qwen4-35B-A3B trunk GGUF (your download)
ENGRAM_GGUF="${ENGRAM_GGUF:-}"   # engram table: IQ4_NL 11.52 GB or Q8_0 21.76 GB [162]
PORT="${PORT:-8080}"
CTX="${CTX:-8192}"

echo "== Strata packs (easiest path; Mac M1+/macOS 15+, or Arc Linux) =="
echo "  strata serve Qwen4-35B-A3B-Compact    # 11.49 GB — starts on a 16 GB Mac [160][159]"
echo "  strata serve Qwen4-35B-A3B-Balanced   # 22.64 GB — 2x B580 / 24 GB VRAM [160][166]"
echo

if [ -n "$TRUNK_GGUF" ] && [ -n "$ENGRAM_GGUF" ]; then
  echo "== llama.cpp with external PLE table (table stays in system RAM) =="
  cat <<EOF
llama-server -m '$TRUNK_GGUF' --ple '$ENGRAM_GGUF' \\
  -ot per_layer_token_embd=CPU -ngl 99 -c $CTX --port $PORT
EOF
  echo
  echo "Notes:"
  echo " - Fact experiments: prefer Q8_0/BF16 tables. IQ4_NL keeps 0.997"
  echo "   row-cosine vs BF16; coding suites within noise (88.4-90.9"
  echo "   HumanEval+) but fact recall was not measured there [164]."
  echo " - Domain facts at serve time: .plepatch injection writes hashed"
  echo "   rows per request; the base table is never rewritten [109]."
  echo " - Shared-PLE + NoPLE trunks save 10.7-20.3 GiB per variant [163]."
else
  echo "Set TRUNK_GGUF and ENGRAM_GGUF to print the llama.cpp command line."
  echo "Tables: unsloth/Qwen4-35B-A3B-GGUF engram/ folder [162];"
  echo "license: Qwen4 Apache-2.0 [96], re-quants carry their own tags [164]."
fi