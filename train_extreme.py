"""
极端分类器训练 (LightGBM)
标签: ret1 top 20% → 1, bottom 20% → 0
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import sys
sys.path.insert(0, str(Path(__file__).parent))
from factor import generate_factors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="../A股数据")
    p.add_argument("--output_dir", type=str, default=".")
    p.add_argument("--n_estimators", type=int, default=200)
    p.add_argument("--max_depth", type=int, default=7)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    cal = pd.read_csv(data_dir / "trade_cal.csv")
    cal["cal_date"] = cal["cal_date"].astype(str)
    all_dates = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())

    daily_dir = data_dir / "daily"
    trade_dates = [d for d in all_dates if (daily_dir / f"{d}.csv").exists() and d >= "20160101"]

    basic = pd.read_csv(data_dir / "basic.csv")
    mask = ~basic["name"].str.contains("ST", na=False)
    mask &= basic["market"] != "北交所"
    codes = basic[mask]["ts_code"].tolist()

    T = len(trade_dates)
    N = len(codes)
    code_to_idx = {c: i for i, c in enumerate(codes)}

    ohlcv = np.full((N, T, 5), np.nan, dtype=np.float32)
    for t, d in enumerate(trade_dates):
        if t % 500 == 0:
            print(f"OHLCV {t}/{T}")
        fp = daily_dir / f"{d}.csv"
        if not fp.exists():
            continue
        df = pd.read_csv(fp, usecols=["ts_code", "open", "high", "low", "close", "vol"])
        arr = df[["ts_code", "open", "high", "low", "close", "vol"]].values
        for row in arr:
            idx = code_to_idx.get(row[0])
            if idx is not None:
                ohlcv[idx, t, :] = row[1:].astype(np.float32)

    N_COLS_FOR_EXTREME = 229
    X_all, y_all, w_all = [], [], []

    for si in range(N):
        if si % 500 == 0:
            print(f"Factor {si}/{N}")
        data = ohlcv[si]
        if np.isnan(data[:, 3]).sum() > T - 60:
            continue
        factors = generate_factors(f"dataset{si % 30}", data)
        mL = min(factors.shape[0], T)

        close_arr = data[:mL, 3]
        ret1 = np.full(mL, np.nan, dtype=np.float32)
        ret1[1:] = close_arr[1:] / close_arr[:-1] - 1

        for t in range(60, mL - 1):
            if np.isnan(ret1[t]) or np.isnan(ret1[t+1]):
                continue
            X_all.append(factors[t, :N_COLS_FOR_EXTREME])
            y_all.append(ret1[t+1])
            w_all.append(float(np.log1p(max(data[t, 4], 1))))

    X_all = np.nan_to_num(np.array(X_all, dtype=np.float32), nan=0.0, posinf=10.0, neginf=-10.0)
    y_all = np.array(y_all, dtype=np.float32)
    w_all = np.array(w_all, dtype=np.float32)

    n_total = len(y_all)
    n_train = int(n_total * 0.65)

    X_tr, y_tr, w_tr = X_all[:n_train], y_all[:n_train], w_all[:n_train]
    X_va, y_va = X_all[n_train:], y_all[n_train:]

    cutoff_high = np.percentile(y_tr, 80)
    cutoff_low = np.percentile(y_tr, 20)
    mask = (y_tr >= cutoff_high) | (y_tr <= cutoff_low)
    X_tr_bin = X_tr[mask]
    y_tr_bin = (y_tr[mask] >= cutoff_high).astype(int)
    w_tr_bin = w_tr[mask]

    print(f"Train samples: {len(y_tr_bin):,} | Val: {len(y_va):,}")

    model = lgb.LGBMClassifier(
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=0.05, num_leaves=127, subsample=0.8,
        colsample_bytree=0.8, min_child_samples=50, random_state=42, verbose=-1,
    )
    model.fit(X_tr_bin, y_tr_bin, sample_weight=w_tr_bin)

    model.booster_.save_model(str(Path(args.output_dir) / "model_extreme.txt"))
    print("model_extreme.txt saved")


if __name__ == "__main__":
    main()
