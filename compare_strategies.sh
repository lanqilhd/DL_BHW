#!/bin/bash
#SBATCH --job-name=compare
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium
#SBATCH --output=%j_compare.out
#SBATCH --error=%j_compare.err

cd ~/my_submission
source ~/venv_rnn/bin/activate

echo "============================================================"
echo "策略对比实验"
echo "============================================================"

echo ""
echo "[1/3] 纯 StockMLP (所有板块 alpha=0)..."
python backtest.py --data_dir ../A股数据 --n_hold 20 --k_trade 3 --alpha_nn 0.0 --alpha_lgb 0.0 2>&1 | tee result_pure_mlp.txt

echo ""
echo "[2/3] 纯 LGB (所有板块 alpha=1)..."
python backtest.py --data_dir ../A股数据 --n_hold 20 --k_trade 3 --alpha_nn 1.0 --alpha_lgb 1.0 2>&1 | tee result_pure_lgb.txt

echo ""
echo "[3/3] 当前策略 (主板=NN, 创业板/科创板=LGB)..."
python backtest.py --data_dir ../A股数据 --n_hold 20 --k_trade 3 --alpha_nn 0.0 --alpha_lgb 1.0 2>&1 | tee result_hybrid.txt

echo ""
echo "============================================================"
echo "对比汇总"
echo "============================================================"
echo ""
echo "策略                    IC Mean    ICIR      Total Return"
echo "─────────────────────────────────────────────────────────"
grep "IC Mean:" result_pure_mlp.txt | head -1 | awk '{printf "纯 StockMLP           %-10s", $3}'
grep "ICIR:" result_pure_mlp.txt | head -1 | awk '{printf " %-8s", $3}'
grep "Total Return:" result_pure_mlp.txt | head -1 | awk '{print " " $3}'

grep "IC Mean:" result_pure_lgb.txt | head -1 | awk '{printf "纯 LGB                %-10s", $3}'
grep "ICIR:" result_pure_lgb.txt | head -1 | awk '{printf " %-8s", $3}'
grep "Total Return:" result_pure_lgb.txt | head -1 | awk '{print " " $3}'

grep "IC Mean:" result_hybrid.txt | head -1 | awk '{printf "当前策略(分板块)      %-10s", $3}'
grep "ICIR:" result_hybrid.txt | head -1 | awk '{printf " %-8s", $3}'
grep "Total Return:" result_hybrid.txt | head -1 | awk '{print " " $3}'
echo "─────────────────────────────────────────────────────────"
