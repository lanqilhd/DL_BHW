#!/bin/bash
#SBATCH --job-name=lgb_train
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium
#SBATCH --output=%j_lgb_train.out
#SBATCH --error=%j_lgb_train.err

cd ~/my_submission
source ~/venv_rnn/bin/activate

echo "=== Training Enhanced LightGBM Model ==="
echo "Parameters: n_estimators=500, max_depth=10, learning_rate=0.01"
echo "Start time: $(date)"

python -u train_lgb_reg.py \
    --data_dir ../A股数据 \
    --output_dir . \
    --n_estimators 500 \
    --max_depth 10

echo "Training completed at: $(date)"
echo "Model saved to model_lgb_reg.txt"