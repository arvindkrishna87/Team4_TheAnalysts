#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=long
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=STAIN_EVAL
#SBATCH --output=/home/wtq4672/Presentation4_base_code/logs/%x_%j.out
#SBATCH --error=/home/wtq4672/Presentation4_base_code/logs/%x_%j.err

set -e

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

cd /home/wtq4672/Presentation4_base_code || exit 1

echo "Start time: $(date)"
echo "Host: $(hostname)"

python3 -u stain_analysis_evaluate.py

echo "End time: $(date)"