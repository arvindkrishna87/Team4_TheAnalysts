#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=long
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=ANALYST1_TEST
#SBATCH --output=/home/kgl8232/STAT390_Presentation4/Presentation4_base_code/Analyst_Choice1_Ensembling/logs/benchmark_%j.out
#SBATCH --error=/home/kgl8232/STAT390_Presentation4/Presentation4_base_code/Analyst_Choice1_Ensembling/logs/benchmark_%j.err

set -e

cd /home/kgl8232/STAT390_Presentation4/Presentation4_base_code

export PYTHONPATH="$PWD"

PYTHON=/projects/e32998/env/bin/python

echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo "Host: $(hostname)"

$PYTHON -u Analyst_Choice1_Ensembling/scripts/nested_cv_ensemble.py \
    --outer_fold A \
    --groups_npz nested_groups.npz \
    --embeddings_dir /projects/e32998/patch_embeddings \
    --labels_csv /projects/e32998/STAT390_Fall2026/Team6_InstructionalTeam/Code/Presentation4_base_code/extra_benign_case_grade_match.csv \
    --patches_dir /projects/e32998/patch_images \
    --output_dir Analyst_Choice1_Ensembling/results/benchmark \
    --n_trials 1 \
    --sobol_startup_trials 1 \
    --epochs 3 \
    --min_epochs 1 \
    --patience 2 \
    --batch_size 1 \
    --num_workers 2 \
    --per_slice_cap 500 \
    --max_slices_per_stain 5 \
    --seed 42

echo "End time: $(date)"
