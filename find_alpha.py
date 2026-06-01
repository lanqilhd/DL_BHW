"""
搜索最优集成权重 alpha（用 IC 评估）

用法: python find_alpha.py --data_dir ../A股数据 --n_days 3
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch, lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parent))
from factor import generate_factors
from model import StockMLP
from train import (N_FACTOR_COLS, N_METRIC, N_MFLOW, N_REL, N_MARKET_STATE,
                   METRIC_COLS, MFLOW_COLS, _preload_csv, compute_rank_ic)
from daily_predict import build_features, lgb_raw_features


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="../A股数据")
    p.add_argument("--n_days", type=int, default=3, help="test last N trading days")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    cal = pd.read_csv(data_dir / "trade_cal.csv")
    cal["cal_date"] = cal["cal_date"].astype(str)
    all_dates = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())

    daily_dir = data_dir / "daily"
    available = [d for d in all_dates if (daily_dir / f"{d}.csv").exists() and d >= "20240101"]
    test_dates = available[-max(args.n_days, 1):]

    basic = pd.read_csv(data_dir / "basic.csv")
    code_markets = dict(zip(basic["ts_code"], basic["market"]))
    mask = ~basic["name"].str.contains("ST", na=False) & (basic["market"] != "北交所")
    codes = basic[mask]["ts_code"].tolist()

    model_dir = Path(__file__).parent
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lgb_path = model_dir / "model_lgb_reg.txt"
    has_lgb = lgb_path.exists()
    if has_lgb:
        print("Loading LGB regression model...", flush=True)
        lgb_model = lgb.Booster(model_file=str(lgb_path))
    else:
        print("model_lgb_reg.txt not found, evaluating MLP only", flush=True)
        lgb_model = None

    all_results = {}
    for di, day in enumerate(test_dates):
        print(f"  [{di+1}/{len(test_dates)}] Evaluating {day}...", flush=True)
        feature_seqs = build_features(data_dir, codes, day)
        lgb_feats = lgb_raw_features(data_dir, codes, day) if has_lgb else {}

        valid_codes = list(feature_seqs.keys())
        market_groups = {}
        for c in valid_codes:
            mkt = code_markets.get(c, "all")
            market_groups.setdefault(mkt, []).append(c)

        mlp_preds_total = np.full(len(valid_codes), np.nan, dtype=np.float32)
        lgb_preds_total = np.full(len(valid_codes), np.nan, dtype=np.float32)

        for mkt, grp_codes in market_groups.items():
            X = np.stack([feature_seqs[c] for c in grp_codes], axis=0)
            mean = X.mean(axis=0, keepdims=True); std = X.std(axis=0, keepdims=True) + 1e-8
            X = (X - mean) / std

            model_path = model_dir / f"rnn_gat2_best_{mkt}.pt"
            if not model_path.exists(): model_path = model_dir / "rnn_gat2_best.pt"
            if not model_path.exists(): continue
            ckpt = torch.load(str(model_path), map_location=dev, weights_only=False)
            model = StockMLP(ckpt["n_feat"]).to(dev)
            model.load_state_dict(ckpt["state_dict"]); model.eval()

            ds_ids = np.array([valid_codes.index(c) % 30 for c in grp_codes], dtype=np.int64)
            with torch.no_grad():
                mlp_preds = model(torch.from_numpy(X).to(dev),
                                  torch.from_numpy(ds_ids).to(dev)).cpu().numpy()

            if has_lgb and len(lgb_feats) > 0:
                X_lgb = np.stack([lgb_feats.get(c, np.zeros(229, dtype=np.float32)) for c in grp_codes], axis=0)
                lgb_preds = lgb_model.predict(X_lgb).astype(np.float32)

            for j, c in enumerate(grp_codes):
                idx = valid_codes.index(c)
                mlp_preds_total[idx] = mlp_preds[j]
                if has_lgb and len(lgb_feats) > 0:
                    lgb_preds_total[idx] = lgb_preds[j]

        day_idx = available.index(day)
        if day_idx + 1 >= len(available):
            continue
        next_day = available[day_idx + 1]

        N = len(valid_codes)
        ret1 = np.full(N, np.nan, dtype=np.float32)
        fp_today = data_dir / "daily" / f"{day}.csv"
        fp_next = data_dir / "daily" / f"{next_day}.csv"
        if not fp_today.exists() or not fp_next.exists():
            continue
        df_today = pd.read_csv(fp_today, usecols=["ts_code", "close"])
        df_next = pd.read_csv(fp_next, usecols=["ts_code", "close"])
        close_today = dict(zip(df_today["ts_code"], df_today["close"].values.astype(np.float32)))
        close_next = dict(zip(df_next["ts_code"], df_next["close"].values.astype(np.float32)))
        for i, c in enumerate(valid_codes):
            c0 = close_today.get(c, np.nan)
            c1 = close_next.get(c, np.nan)
            if c0 > 0 and not np.isnan(c1):
                ret1[i] = float(c1 / c0 - 1)

        all_results[day] = (mlp_preds_total.copy(), lgb_preds_total.copy(), ret1)

    print(f"\n  Alpha sweep across {len(all_results)} days:")
    print(f"  {'Alpha':<8} {'IC Mean':<10}")
    print(f"  {'─'*20}")
    best_alpha = 0.5; best_ic = -float('inf')
    for alpha in [x/20 for x in range(0, 21, 1)]:
        daily_ics = []
        for day, (mlp, lgb_p, ret) in all_results.items():
            if has_lgb:
                final = (1 - alpha) * mlp + alpha * lgb_p
            else:
                final = mlp
            keep = ~np.isnan(final) & ~np.isnan(ret)
            if keep.sum() >= 5:
                daily_ics.append(compute_rank_ic(final[keep], ret[keep]))
        if daily_ics:
            avg_ic = np.mean(daily_ics)
            if avg_ic > best_ic:
                best_ic = avg_ic; best_alpha = alpha
            marker = " ★" if abs(alpha - 0.5) < 0.001 else ""
            print(f"  {alpha:.2f}     {avg_ic:.4f}{marker}")

    print(f"\n  Best alpha: {best_alpha:.2f} (IC={best_ic:.4f})")
    print(f"  Use: python daily_predict.py --alpha_nn 0.0 --alpha_lgb {best_alpha:.2f} --date YYYYMMDD")


if __name__ == "__main__":
    main()
