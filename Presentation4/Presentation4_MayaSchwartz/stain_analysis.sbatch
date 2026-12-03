#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=long
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-4
#SBATCH --job-name=STAIN_ANALYSIS
#SBATCH --output=/home/wtq4672/Presentation4_base_code/logs/%x_%A_%a.out
#SBATCH --error=/home/wtq4672/Presentation4_base_code/logs/%x_%A_%a.err

set -e

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

cd /home/wtq4672/Presentation4_base_code || exit 1

FOLDS=(A B C D E)
OUTER=${FOLDS[$SLURM_ARRAY_TASK_ID]}

echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Training outer fold: $OUTER"

python3 -u stain_analysis_train.py \
    --outer_fold "$OUTER"

echo "End time: $(date)"