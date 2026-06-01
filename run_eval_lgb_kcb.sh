#!/bin/bash
#SBATCH --job-name=eval_lgb_kcb
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium
#SBATCH --output=%j_eval_lgb_kcb.out
#SBATCH --error=%j_eval_lgb_kcb.err

cd ~/my_submission
source ~/venv_rnn/bin/activate
python eval_lgb_kcb_ic.py