#!/bin/bash
#SBATCH --job-name=cdc_se3
#SBATCH --partition=gnodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.log

# One job: data preparation, training, calibration, closed-loop tests, tables and figures.
set -e
cd "$HOME/cdc_se3"
source "$HOME/venvs/cdc/bin/activate"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1

python cdc_se3.py \
    --data flights.zip \
    --params parameters.csv \
    --out results \
    --seeds 5 \
    --epochs 80 \
    --max-cases 1500
