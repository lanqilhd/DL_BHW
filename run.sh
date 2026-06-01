#!/bin/bash
#SBATCH --job-name=stockmlp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium
#SBATCH --output=%j_stockmlp.out
#SBATCH --error=%j_stockmlp.err

cd ~/my_submission
source ~/venv_rnn/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== Step 1: Train extreme classifier ==="
python -u train_extreme.py --data_dir ../A股数据 --output_dir .

echo "=== Step 2: Train regression LightGBM ==="
python -u train_lgb_reg.py --data_dir ../A股数据 --output_dir .

echo "=== Step 3: Train market-specific models ==="
python -u train.py \
    --data_dir ../A股数据 \
    --output_dir . \
    --markets "主板,创业板,科创板" \
    --epochs 30 \
    --lr 1e-4 \
    --hidden 512 \
    --depth 4 \
    --dropout 0.25 \
    --weight_decay 1e-3 \
    --patience 3 \
    --batch_size 8192
