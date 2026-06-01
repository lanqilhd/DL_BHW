#!/bin/bash
#SBATCH --job-name=backtest
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium
#SBATCH --output=%j_backtest.out
#SBATCH --error=%j_backtest.err

cd ~/my_submission
source ~/venv_rnn/bin/activate
python backtest.py --data_dir ../A股数据 --n_hold 20 --k_trade 3