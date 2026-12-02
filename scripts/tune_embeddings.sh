#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
    shift
fi
if [[ $# -gt 2 ]]; then
    echo "Usage: bash scripts/tune_embeddings.sh [--dry-run] [config.yaml] [output-dir]" >&2
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
CONFIG="${1:-src/configs/cnn_embed_config.yaml}"
OUTPUT_DIR="${2:-data/tuning/embeddings-accuracy}"
export PYTHONUNBUFFERED=1

if [[ ! -f "$CONFIG" ]]; then
    echo "Configuration not found: $CONFIG" >&2
    exit 1
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Python interpreter not found: $PYTHON_BIN" >&2
    exit 1
fi

if [[ "$DRY_RUN" == false ]]; then
    "$PYTHON_BIN" - "$CONFIG" <<'PY'
import sys

from src.cnn_embed import load_class_embeddings, normalize_embeddings
from src.utils.enums.embedding_enums import Embedding
from src.utils.load_config import load_config

config = load_config(sys.argv[1])
for embedding in Embedding:
    tensor = normalize_embeddings(load_class_embeddings(embedding, config))
    print(f"Validated {embedding.value} embeddings: {tuple(tensor.shape)}")
PY
fi

COMMON_ARGS=(
    --config "$CONFIG"
    --trials 20
    --batch-sizes 8 16
    --lr-min 1e-5 --lr-max 1e-2
    --weight-decay-min 1e-6 --weight-decay-max 1e-2
    --lr-schedules constant cosine
    --label-smoothing-min 0.0 --label-smoothing-max 0.2
)

for EMBEDDING in word2vec bert; do
    case "$EMBEDDING" in
        word2vec) EMBEDDING_CHOICE=1 ;;
        bert) EMBEDDING_CHOICE=2 ;;
    esac
    for LOSS in cross_entropy cosine; do
        case "$LOSS" in
            cross_entropy) LOSS_CHOICE=1 ;;
            cosine) LOSS_CHOICE=2 ;;
        esac
        COMMAND=(
            "$PYTHON_BIN" -u -m src.tune cnn_embed
            --embedding "$EMBEDDING_CHOICE" --loss "$LOSS_CHOICE"
            "${COMMON_ARGS[@]}"
            --output-dir "$OUTPUT_DIR/${EMBEDDING}_${LOSS}"
        )
        printf 'Running %s + %s (20 additional trials)\n' "$EMBEDDING" "$LOSS"
        if [[ "$DRY_RUN" == true ]]; then
            printf '%q ' "${COMMAND[@]}"
            printf '\n'
        else
            "${COMMAND[@]}"
        fi
    done
done
