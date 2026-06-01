#!/bin/bash
#SBATCH --job-name=predict
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium
#SBATCH --output=%j_predict.out
#SBATCH --error=%j_predict.err

cd ~/my_submission
source ~/venv_rnn/bin/activate
python daily_predict.py --data_dir ../A股数据 --date 20260601 --n_hold 20 --k_trade 3 --alpha_nn 1.0 --alpha_lgb 1.0 --capital 1000000
