#!/bin/bash -l
#SBATCH --job-name=st-aat
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1

# conda activate staat

bash code/scripts/pems08.sh
# bash code/scripts/pems04.sh
# bash code/scripts/pems07.sh
# bash code/scripts/ablation.sh
