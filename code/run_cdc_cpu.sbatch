#!/bin/bash
#SBATCH --job-name=cdc_se3
#SBATCH --partition=cnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/home/g700901/ananth/wind/logs/%x_%j.log

# CPU version of the single job: data preparation, training, calibration, closed-loop tests, tables and figures.
set -e
BASE=/home/g700901/ananth/wind
for f in "$BASE/data/flights.zip" "$BASE/data/parameters.csv" "$BASE/code/cdc_se3.py"; do
    [ -f "$f" ] || { echo "MISSING FILE: $f"; exit 1; }
done
source "$HOME/venvs/cdc/bin/activate"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""

python "$BASE/code/cdc_se3.py" \
    --data "$BASE/data/flights.zip" \
    --params "$BASE/data/parameters.csv" \
    --out "$BASE/results" \
    --seeds 5 \
    --epochs 80 \
    --max-cases 1500
