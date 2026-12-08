#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=long
#SBATCH --time=120:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-4%2
#SBATCH --job-name=ANALYST1_FULL
#SBATCH --output=/home/kgl8232/STAT390_Presentation4/Presentation4_base_code/Analyst_Choice1_Ensembling/logs/full_%A_%a.out
#SBATCH --error=/home/kgl8232/STAT390_Presentation4/Presentation4_base_code/Analyst_Choice1_Ensembling/logs/full_%A_%a.err

set -euo pipefail

cd /home/kgl8232/STAT390_Presentation4/Presentation4_base_code

export PYTHONPATH="$PWD"

PYTHON=/projects/e32998/env/bin/python
FOLDS=(A B C D E)
FOLD=${FOLDS[$SLURM_ARRAY_TASK_ID]}

echo "Full experiment: outer fold $FOLD"
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"

"$PYTHON" -u Analyst_Choice1_Ensembling/scripts/nested_cv_ensemble.py \
    --outer_fold "$FOLD" \
    --groups_npz nested_groups.npz \
    --embeddings_dir /projects/e32998/patch_embeddings \
    --labels_csv /projects/e32998/STAT390_Fall2026/Team6_InstructionalTeam/Code/Presentation4_base_code/extra_benign_case_grade_match.csv \
    --patches_dir /projects/e32998/patch_images \
    --output_dir Analyst_Choice1_Ensembling/results/full \
    --n_trials 40 \
    --epochs 30 \
    --batch_size 1 \
    --num_workers 2 \
    --per_slice_cap 500 \
    --max_slices_per_stain 5 \
    --seed 42

echo "Completed outer fold $FOLD at $(date)"
