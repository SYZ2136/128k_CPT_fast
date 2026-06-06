#!/bin/bash -l
set -euo pipefail

# Run HELMET evaluation on a local HuggingFace-compatible 512K model.
# HELMET currently supports benchmark inputs up to 128K, so this script uses
# the standard HELMET configs to evaluate the 512K model at up to 128K length.
# Example:
#   MODEL=/path/to/checkpoint bash run_helmet_512k.sh
#   MODEL=/path/to/checkpoint CHAT=false bash run_helmet_512k.sh
#   MODEL=/path/to/checkpoint TASKS="recall rag" bash run_helmet_512k.sh

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
HELMET_DIR=${HELMET_DIR:-"$ROOT_DIR/helmet"}
MODEL=${MODEL:-""}
OUTDIR=${OUTDIR:-"$HELMET_DIR/output/$(basename "${MODEL:-unset-model}")-helmet128k"}
TAG=${TAG:-"eval_512k_model"}
TASKS=${TASKS:-"recall rag rerank cite longqa summ icl"}
CHAT=${CHAT:-"true"}
SEED=${SEED:-42}
EXTRA_ARGS=${EXTRA_ARGS:-""}

if [ -z "$MODEL" ]; then
    echo "Please set MODEL to your local model/checkpoint path."
    echo "Example: MODEL=/path/to/your/prolong-512k-instruct bash run_helmet_512k.sh"
    exit 1
fi

if [ ! -d "$HELMET_DIR" ]; then
    echo "HELMET directory not found: $HELMET_DIR"
    echo "Clone it first, e.g. git clone https://github.com/princeton-nlp/helmet.git \"$HELMET_DIR\""
    exit 1
fi

if [ ! -f "$HELMET_DIR/eval.py" ]; then
    echo "HELMET eval.py not found under: $HELMET_DIR"
    exit 1
fi

mkdir -p "$OUTDIR"

cd "$HELMET_DIR"

echo "HELMET_DIR=$HELMET_DIR"
echo "MODEL=$MODEL"
echo "OUTDIR=$OUTDIR"
echo "TAG=$TAG"
echo "TASKS=$TASKS"
echo "CHAT=$CHAT"
echo "SEED=$SEED"
echo "NOTE: HELMET currently benchmarks up to 128K inputs; this evaluates your 512K model on HELMET's available 128K tasks."

for task in $TASKS; do
    config="configs/${task}.yaml"
    if [ ! -f "$config" ]; then
        echo "Missing config: $config"
        exit 1
    fi

    echo "Running task: $task"
    python eval.py \
        --config "$config" \
        --model_name_or_path "$MODEL" \
        --output_dir "$OUTDIR" \
        --tag "$TAG" \
        --seed "$SEED" \
        --use_chat_template "$CHAT" \
        $EXTRA_ARGS

done

echo "Done. Results are in: $OUTDIR"
