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

# 尝试 20260601，不存在则回退到最近交易日
DATE="20260601"
AVAIL=$(ls ../A股数据/daily/${DATE}.csv 2>/dev/null)
if [ -z "$AVAIL" ]; then
    DATE=$(ls ../A股数据/daily/2026*.csv | sort | tail -1 | sed 's/.*\/\(.*\)\.csv/\1/')
    echo "20260601 not available, using latest: $DATE"
fi

python daily_predict.py --data_dir ../A股数据 --date $DATE --n_hold 20 --k_trade 3 --alpha_nn 1.0 --alpha_lgb 1.0 --capital 1000000
