# StockMLP + LightGBM 集成选股模型

## 项目简介

基于 **StockMLP（ResNet MLP + Dataset Embedding）** 与 **LightGBM** 集成的 A 股次日收益率预测模型。核心思路：对每只股票当日截面特征生成收益率预测，结合极端分类器特征 `p_ext` 增强 NN 表达力，再按板块内截面 z-score 排序选股，每日买入预测最高的 20 只股票，等权配置。

## 模型架构

```
StockMLP（ResNet MLP + Dataset Embedding）

输入: (B, n_feat)                  # 每只股票的特征向量 (284/285维)
      ds_ids: (B,)                 # dataset id (0~29)
        │
        ▼
  ds_ids → nn.Embedding(30, 32) → (B, 32)
        │              concat
        ▼
  BatchNorm1d(n_feat + 32)
        │
        ▼
  InputProj: Linear → LayerNorm → GELU → Dropout(0.25)  → (B, 512)
        │
        ▼
  ResBlock ×4 ──────────────────────────────────────────┐
  │  Linear(512, 512)                                   │
  │  LayerNorm → GELU → Dropout(0.2)                     │
  │  Linear(512, 512) → LayerNorm                       │
  │  └── 残差连接 (x + block(x)) ───────────────────────┘
        │
        ▼
  Head: Linear(512, 1) → squeeze → (B,)  预测收益率
```

### 极端分类器 p_ext

额外训练 LightGBM 二分类器，标签为每日收益率 top 20%（正）和 bottom 20%（负），输出概率 `p_ext` 作为额外特征拼入 StockMLP 输入，将特征维度从 284 提升至 285。

### LightGBM 回归模型

直接使用原始 229 维量价因子训练 LGBMRegressor，预测次日收益率。与 StockMLP 通过加权集成：

```
final_pred = (1 - α) × NN_pred + α × LGB_pred
```

## 特征工程

### 特征组成

| 类别 | 来源 | 维度 | 说明 |
|------|------|------|------|
| 量价因子 | `generate_factors()` | 262 | MACD/RSI/布林带/动量/波动率等 |
| 基本面 | `metric/` | 11 | PE/PB/PS/市值/换手率/量比等 |
| 资金流 | `moneyflow/` | 5 | 主力买卖/净流入等 |
| 相对强度 | 创业板/沪深300 | 2 | 相对指数收益 |
| 市场状态 | 创业板指数 | 3 | 20日均值/标准差、60日均值 |
| p_ext (可选) | `model_extreme.txt` | 1 | 极端分类器概率 |

### 截面标准化

所有特征在板块内进行截面 z-score 归一化，处理不同市场板块的特征分布差异。

## 数据与训练

### 股票池

- 来源：`basic.csv`
- 过滤：排除 ST 股、北交所
- 按板块训练：**主板** / **创业板** / **科创板** 各独立训练一个模型

### 时间范围

- 2016-01-01 起至最新数据
- 按时序划分：训练集 65% / 验证集 15% / 测试集 20%
- 严禁随机打乱，确保未来信息不泄漏

### 训练策略

| 策略 | 说明 |
|------|------|
| 损失函数 | **IC Loss**：直接最大化预测值与真实收益的 Pearson 相关系数 |
| 优化器 | AdamW，lr=1e-4，weight_decay=1e-3 |
| 学习率调度 | ReduceLROnPlateau |
| 梯度裁剪 | clip_grad_norm=1.0 |
| 早停 | patience=3，Val IC 不再提升时停止 |
| 混合精度 | 默认启用 AMP |

### 超参数

| 参数 | 默认值 |
|------|--------|
| hidden | 512 |
| depth | 4 |
| dropout | 0.25 |
| ds_embed_dim | 32 |
| batch_size | 8192 |
| epochs | 30 |
| lr | 1e-4 |

## LGB 模型参数

| 参数 | 值 |
|------|-----|
| n_estimators | 350 |
| max_depth | 10 |
| learning_rate | 0.01 |
| num_leaves | 511 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| min_child_samples | 30 |

## 评估指标

| 指标 | 说明 |
|------|------|
| IC Mean | 每日预测值与真实收益的截面 Pearson 相关系数均值 |
| IC Std | IC 的标准差 |
| ICIR | IC Mean / IC Std |
| IC>0 (%) | IC 为正的天数占比 |
| Rank IC | 排名相关系数 |
| 累计收益 | 策略累计收益 |
| 年化收益 | 年化收益率 |
| 夏普比率 | 风险调整收益 |
| 最大回撤 | 最大亏损幅度 |

## 项目结构

```
my_submission/
├── model.py                  # StockMLP 模型定义 (ResBlock + StockMLP)
├── train.py                  # NN 训练脚本
├── train_extreme.py          # LightGBM 极端分类器训练
├── train_lgb_reg.py          # LightGBM 回归模型训练
├── factor.py                 # 262 维量价因子生成
├── predict.py                # 推理接口 (generate_signals)
├── daily_predict.py          # 每日预测 + 选股 (NN+LGB 加权集成)
├── backtest.py               # 历史回测 + 交易模拟
├── eval_all_kcb.py           # 三大板块评估 (纯NN/纯LGB/混合)
├── eval_lgb_kcb_ic.py        # LGB 科创板块 IC 评估
├── find_alpha.py             # 最优集成权重搜索
├── model_extreme.txt         # 极端分类器模型
├── model_lgb_reg.txt         # LGB 回归模型
├── rnn_gat2_best.pt          # NN 模型权重 (全体)
├── rnn_gat2_best_主板.pt     # NN 模型权重 (主板)
├── rnn_gat2_best_创业板.pt   # NN 模型权重 (创业板)
├── rnn_gat2_best_科创板.pt   # NN 模型权重 (科创板)
├── run.sh                    # 完整训练流程 (extreme → LGB → NN×3)
├── run_predict.sh            # 每日预测提交脚本
├── run_predict_smart.sh      # 每日预测 (自动回退最新日期)
├── run_eval_all_kcb.sh       # 三板块评估提交脚本
├── run_backtest.sh           # 回测提交脚本
├── requirements.txt          # Python 依赖
└── README.md                 # 本说明
```

## 每日交易策略

1. 第一天：等权买入预测得分最高的 20 只股票
2. 之后每天：卖出持仓中得分最低的 k 只，买入市场中得分最高的 k 只（k=3）
3. 换手率低，交易成本友好

## 环境配置

### 依赖

```
numpy, pandas, torch, lightgbm, bottleneck, matplotlib
```

### SLURM 集群

```bash
# 创建虚拟环境
python3 -m venv ~/venv_rnn
source ~/venv_rnn/bin/activate
pip install numpy pandas lightgbm bottleneck matplotlib
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# 完整训练
cd ~/my_submission
sbatch run.sh

# 每日预测
sbatch run_predict.sh

# 三板块评估
sbatch run_eval_all_kcb.sh
```
