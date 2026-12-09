#!/usr/bin/env bash
# Run ONE benchmark model on Vast.ai with minimal disk use.
#
# Minimum container disk (approx.):
#   MediPhi, MedGemma4B     ~40 GB  (venv ~12 GB + ~10 GB weights + headroom)
#   7B models (Meerkat, …)  ~80 GB  (full safetensors ~28 GB before 4-bit)
#   8B–9B (Llama, Gemma)    ~90 GB
#
# Usage (after venv + deps installed):
#   export HF_TOKEN=...
#   ./vast_one_model.sh Meerkat7B
#   ./vast_one_model.sh BioMistral7B --prune-prev Meerkat7B
#
# Copy vast_l4_results/ between instances if you change machines.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL="${1:-}"
PRUNE_PREV="${2:-}"
OUTPUT_DIR="${OUTPUT_DIR:-./vast_l4_results}"
SEED="${SEED:-42}"
HF_CACHE="${HF_CACHE:-/workspace/hf_cache}"

if [[ -z "$MODEL" ]]; then
  echo "Usage: $0 <ModelShortName> [--prune-prev PrevModelShortName]"
  echo "  e.g. $0 Meerkat7B"
  echo "  e.g. $0 BioMistral7B --prune-prev Meerkat7B"
  echo ""
  echo "Short names: MediPhi MedGemma4B Meerkat7B BioMistral7B Internist7B Mistral7B Llama31_8B Gemma2_9B"
  exit 1
fi

if [[ "${2:-}" == "--prune-prev" && -n "${3:-}" ]]; then
  PRUNE_PREV="$3"
fi

# Map short name -> hub id for cache cleanup
declare -A MODEL_IDS=(
  [MediPhi]="microsoft/MediPhi-Instruct"
  [MedGemma4B]="google/medgemma-4b-it"
  [Meerkat7B]="dmis-lab/meerkat-7b-v1.0"
  [BioMistral7B]="BioMistral/BioMistral-7B-DARE"
  [Internist7B]="internistai/base-7b-v0.2"
  [Mistral7B]="mistralai/Mistral-7B-Instruct-v0.3"
  [Llama31_8B]="meta-llama/Llama-3.1-8B-Instruct"
  [Gemma2_9B]="google/gemma-2-9b-it"
)

hub_slug() {
  echo "models--${1//\//--}"
}

mkdir -p "$HF_CACHE/hub"
export HF_HOME="$HF_CACHE"
export HUGGINGFACE_HUB_CACHE="$HF_CACHE/hub"
export TRANSFORMERS_CACHE="$HF_CACHE/hub"
export GP_RAG_PAPER_556="${GP_RAG_PAPER_556:-1}"
export USE_UNSLOTH="${USE_UNSLOTH:-1}"

echo "=== Disk before cleanup ==="
df -h / /workspace 2>/dev/null || df -h /

if [[ -n "$PRUNE_PREV" ]]; then
  PREV_ID="${MODEL_IDS[$PRUNE_PREV]:-}"
  if [[ -n "$PREV_ID" ]]; then
    SLUG="$(hub_slug "$PREV_ID")"
    for ROOT in "$HF_CACHE/hub" "$HOME/.cache/huggingface/hub"; do
      if [[ -d "$ROOT/$SLUG" ]]; then
        echo "Removing previous model cache: $ROOT/$SLUG"
        rm -rf "$ROOT/$SLUG"
      fi
    done
  fi
fi

find "$HF_CACHE" "$HOME/.cache/huggingface" -name "*.incomplete" -delete 2>/dev/null || true

echo "=== Disk after cleanup ==="
df -h / /workspace 2>/dev/null || df -h /

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "WARNING: HF_TOKEN not set (gated models will fail)."
fi

echo "=== Running $MODEL (seed=$SEED) ==="
python run_vast_l4_benchmarks.py \
  --models "$MODEL" \
  --datasets all \
  --configs all \
  --max_items 1000 \
  --exclude_models MedGemma4B \
  --output_dir "$OUTPUT_DIR" \
  --seed "$SEED"

# Prune this model's weights to free disk for the next model
CUR_ID="${MODEL_IDS[$MODEL]:-}"
if [[ -n "$CUR_ID" ]]; then
  SLUG="$(hub_slug "$CUR_ID")"
  for ROOT in "$HF_CACHE/hub" "$HOME/.cache/huggingface/hub"; do
    if [[ -d "$ROOT/$SLUG" ]]; then
      echo "Pruning completed model cache: $ROOT/$SLUG"
      rm -rf "$ROOT/$SLUG"
    fi
  done
fi

echo "=== Done $MODEL ==="
df -h / /workspace 2>/dev/null || df -h /
echo "Results: $OUTPUT_DIR/${MODEL}_*_predictions.csv"
