#!/usr/bin/env bash
# Ablation study (paper Sec. V-C): every variant on PEMS04, PEMS07 and PEMS08.
#   bash code/scripts/ablation.sh                    # all datasets, seeds 1 2 3
#   DATASETS="PEMS08" SEEDS="1" bash code/scripts/ablation.sh
DIR="$(dirname "${BASH_SOURCE[0]}")"
for ds in ${DATASETS:-PEMS04 PEMS07 PEMS08}; do
  for v in woSPA woLOSS woMFTT woPLM; do
    VARIANT=$v bash "$DIR/run.sh" "$ds"
  done
done
