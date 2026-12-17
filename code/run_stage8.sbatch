#!/bin/bash
#SBATCH --job-name=cdc_stage8
#SBATCH --partition=cnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/home/g700901/ananth/wind/logs/%x_%j.log

# Stage 8 in one job: published vehicle values, proved controller, with/without the learned wind model, fair baselines.
set -e
BASE=/home/g700901/ananth/wind
for f in "$BASE/data/flights.zip" "$BASE/data/parameters.csv" "$BASE/code/cdc_se3.py" "$BASE/code/certificate.py" "$BASE/code/cdc_stage8.py" "$BASE/results/tcn_seed0.pt" "$BASE/results/tcn_seed4.pt"; do
    [ -f "$f" ] || { echo "MISSING FILE: $f"; exit 1; }
done
grep -q "ROTOR" "$BASE/code/cdc_se3.py" || { echo "OLD FILE: upload the new cdc_se3.py to $BASE/code"; exit 1; }
grep -q "ctau" "$BASE/code/certificate.py" || { echo "OLD FILE: upload the new certificate.py to $BASE/code"; exit 1; }
source "$HOME/venvs/cdc/bin/activate"
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""

python "$BASE/code/cdc_stage8.py" \
    --data "$BASE/data/flights.zip" \
    --params "$BASE/data/parameters.csv" \
    --models "$BASE/results" \
    --out "$BASE/results_stage8" \
    --seeds 5 \
    --cases 100 \
    --workers 8
