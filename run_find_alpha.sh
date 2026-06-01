#!/bin/bash
#SBATCH --job-name=findalpha
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium
#SBATCH --output=%j_findalpha.out
#SBATCH --error=%j_findalpha.err

cd ~/my_submission
source ~/venv_rnn/bin/activate
python -u find_alpha.py --data_dir ../A股数据 --n_days 5
