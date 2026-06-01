#!/bin/bash
#SBATCH --job-name=eval_all_kcb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium
#SBATCH --output=%j_eval_all_kcb.out
#SBATCH --error=%j_eval_all_kcb.err

cd ~/my_submission
source ~/venv_rnn/bin/activate
python eval_all_kcb.py