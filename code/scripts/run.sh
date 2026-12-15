#!/usr/bin/env bash
# ST-AaT with the configuration of the paper (Table 8): frozen GPT-2 (3 layers), M = 128
# compressed tokens, K_s = 64 anchor clusters, lambda_anc = 0.05, AdamW lr 1e-3, batch 64,
# up to 500 epochs with early-stopping patience 50.
#
#   bash code/scripts/run.sh PEMS08                    # seeds 1 2 3
#   SEEDS="1" bash code/scripts/run.sh PEMS04
#   VARIANT=woSPA bash code/scripts/run.sh PEMS08      # ablation, see below
#   LLM_PATH=/path/to/gpt2 bash code/scripts/run.sh PEMS07
#
# VARIANT (paper Sec. V-C):
#   full     ST-AaT (default)
#   woSPA    w/o Spatial Anchor        : no anchor stream and no anchor loss
#   woLOSS   w/o Spatial Anchor Loss   : anchor tokens kept, lambda_anc = 0
#   woMFTT   w/o MFTT                  : MFTT replaced by a single temporal projection
#   woPLM    trainable 3-layer Transformer instead of the frozen GPT-2
#
# Data: data/traffic/<DATASET>/<DATASET>.npz and .csv (see data/README.md).
# Results: code/logs/<time>_<desc>_<id>/ and one row per run in code/logs/experiment_results.csv.

set -u
DATASET=${1:-PEMS08}
SEEDS=(${SEEDS:-1 2 3})
VARIANT=${VARIANT:-full}
LLM_PATH=${LLM_PATH:-gpt2}
EXTRA=${EXTRA:-}          # extra flags appended last (argparse: the last value wins)

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR/../src" || exit 1

MODEL=gpt2; TT="--time_token"; SPA="--use_anchor_spa"; LAMBDA=0.05
case $VARIANT in
  full)   ;;
  woSPA)  SPA=""; LAMBDA=0 ;;
  woLOSS) LAMBDA=0 ;;
  woMFTT) TT="" ;;
  woPLM)  MODEL=transformer ;;
  *) echo "unknown VARIANT: $VARIANT" >&2; exit 2 ;;
esac

for SEED in "${SEEDS[@]}"; do
  DESC="${DATASET}_${VARIANT}_seed${SEED}"
  echo "===== $DESC ====="
  python main.py \
    --dataset "${DATASET}FLOW" \
    --data_path "../../data/traffic/${DATASET}/${DATASET}.npz" \
    --adj_filename "../../data/traffic/${DATASET}/${DATASET}.csv" \
    --desc "$DESC" \
    --seed "$SEED" \
    --sample_len 12 --predict_len 12 \
    --input_dim 1 --output_dim 1 \
    --train_ratio 0.6 --val_ratio 0.2 \
    --model "$MODEL" --llm_path "$LLM_PATH" --llm_layers 3 --causal 0 \
    --node_embedding $TT \
    --t_dim 64 --node_emb_dim 64 --trunc_k 64 \
    --token_dim 256 --sag_dim 256 --sag_tokens 128 \
    --dropout 0.05 \
    $SPA --anchor_loss_weight "$LAMBDA" \
    --spa_clusters 64 --spa_stride 12 --spa_emb_dim 32 \
    --lr 0.001 --weight_decay 0 --batch_size 64 \
    --lr_factor 0.1 --lr_patience 10 --min_lr 1e-6 \
    --epoch 500 --patience 50 --val_epoch 1 --test_epoch 5 \
    $EXTRA || echo "!!!! FAILED: $DESC"
done
