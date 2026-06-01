"""
StockMLP 全特征训练（ResNet MLP + 截面预测）

架构:
  StockMLP: 280维特征 + 32维dataset_embedding → 4层ResNet → ret1预测

特征:
  262(量价因子) + 11(metric) + 5(moneyflow) + 2(相对强度) + p_ext(可选)
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import lightgbm as lgb

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent))
from factor import generate_factors
from model import StockMLP

SEQ_LEN = 60
N_METRIC = 11
N_MFLOW = 5
N_REL = 2
N_MARKET_STATE = 3
N_FACTOR_COLS = 262
N_COLS_FOR_EXTREME = 229
DS_ID_COL = 228

METRIC_COLS = ["pe_ttm", "pb", "ps_ttm", "dv_ttm", "turnover_rate",
               "turnover_rate_f", "volume_ratio", "total_mv", "circ_mv",
               "total_share", "float_share"]
MFLOW_COLS = ["buy_lg_vol", "sell_lg_vol", "buy_elg_vol", "sell_elg_vol",
              "net_mf_vol", "net_mf_amount"]


def ic_loss(pred, target):
    pred_c = pred - pred.mean()
    target_c = target - target.mean()
    num = (pred_c * target_c).sum()
    den = torch.sqrt((pred_c ** 2).sum() * (target_c ** 2).sum() + 1e-10)
    return -num / (den + 1e-10)


def compute_rank_ic(pred_np, target_np):
    keep = ~np.isnan(pred_np) & ~np.isnan(target_np)
    if keep.sum() < 2:
        return float("nan")
    return float(np.corrcoef(pred_np[keep], target_np[keep])[0, 1])


def _preload_csv(data_dir, subdir, codes, trade_dates, cols):
    data_dir = Path(data_dir)
    N, T_code = len(codes), len(trade_dates)
    code_to_idx = {c: i for i, c in enumerate(codes)}
    result = np.full((N, T_code, len(cols)), np.nan, dtype=np.float32)
    for t, d in enumerate(trade_dates):
        fp = data_dir / subdir / f"{d}.csv"
        if not fp.exists():
            continue
        df = pd.read_csv(fp, usecols=["ts_code"] + cols)
        arr = df[["ts_code"] + cols].values
        for row in arr:
            idx = code_to_idx.get(row[0])
            if idx is not None:
                result[idx, t, :] = row[1:].astype(np.float32)
    return result


def build_dataset(data_dir, market_filter=None):
    data_dir = Path(data_dir)

    cal = pd.read_csv(data_dir / "trade_cal.csv")
    cal["cal_date"] = cal["cal_date"].astype(str)
    all_trade_dates = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())

    daily_dir = data_dir / "daily"
    trade_dates = [d for d in all_trade_dates if (daily_dir / f"{d}.csv").exists() and d >= "20160101"]

    basic = pd.read_csv(data_dir / "basic.csv")
    mask = ~basic["name"].str.contains("ST", na=False)
    mask &= basic["market"] != "北交所"
    if market_filter:
        mask &= basic["market"] == market_filter
    codes = basic[mask]["ts_code"].tolist()

    T = len(trade_dates)
    N = len(codes)

    print(f"Loading {N} stocks × {T} days ({trade_dates[0]}~{trade_dates[-1]})...", flush=True)
    t0 = time.time()

    code_to_idx = {c: i for i, c in enumerate(codes)}

    ohlcv = np.full((N, T, 5), np.nan, dtype=np.float32)
    for t, d in enumerate(trade_dates):
        if t % 500 == 0:
            print(f"  OHLCV {t}/{T}", flush=True)
        fp = daily_dir / f"{d}.csv"
        if not fp.exists():
            continue
        df = pd.read_csv(fp, usecols=["ts_code", "open", "high", "low", "close", "vol"])
        arr = df[["ts_code", "open", "high", "low", "close", "vol"]].values
        for row in arr:
            idx = code_to_idx.get(row[0])
            if idx is not None:
                ohlcv[idx, t, :] = row[1:].astype(np.float32)
    print(f"  OHLCV: {time.time()-t0:.0f}s", flush=True)

    print("  Loading metric/moneyflow...", flush=True)
    metric_raw = _preload_csv(data_dir, "metric", codes, trade_dates, METRIC_COLS)
    mflow_raw = _preload_csv(data_dir, "moneyflow", codes, trade_dates, MFLOW_COLS)

    market_dir = data_dir / "market"
    cyb_map, hs_map = {}, {}
    if (market_dir / "399006.SZ.csv").exists():
        cyb = pd.read_csv(market_dir / "399006.SZ.csv", parse_dates=["trade_date"])
        cyb_map = dict(zip(cyb["trade_date"].dt.strftime("%Y%m%d"), cyb["close"].values))
    if (market_dir / "000300.SH.csv").exists():
        hs300 = pd.read_csv(market_dir / "000300.SH.csv", parse_dates=["trade_date"])
        hs_map = dict(zip(hs300["trade_date"].dt.strftime("%Y%m%d"), hs300["close"].values))

    cyb_ret = np.full(T, np.nan, dtype=np.float32)
    hs_ret = np.full(T, np.nan, dtype=np.float32)
    for t in range(1, T):
        dc, dp = trade_dates[t], trade_dates[t-1]
        if dc in cyb_map and dp in cyb_map and cyb_map[dp] != 0:
            cyb_ret[t] = cyb_map[dc] / cyb_map[dp] - 1
        if dc in hs_map and dp in hs_map and hs_map[dp] != 0:
            hs_ret[t] = hs_map[dc] / hs_map[dp] - 1

    cyb_ret_filled = np.nan_to_num(cyb_ret, nan=0.0)
    mkt_state = np.column_stack([
        pd.Series(cyb_ret_filled).rolling(20, min_periods=5).mean().values.astype(np.float32),
        pd.Series(cyb_ret_filled).rolling(20, min_periods=5).std().values.astype(np.float32),
        pd.Series(cyb_ret_filled).rolling(60, min_periods=10).mean().values.astype(np.float32),
    ])
    mkt_state = np.nan_to_num(mkt_state, nan=0.0)

    n_feat = N_FACTOR_COLS + N_METRIC + N_MFLOW + N_REL + N_MARKET_STATE
    print(f"  Total features: {n_feat}", flush=True)

    X_samples = []
    y_samples = []
    ds_samples = []
    t_samples = []

    t_factor = time.time()
    for si in range(N):
        if si % 500 == 0:
            print(f"  Factor {si}/{N} ({time.time()-t_factor:.0f}s)", flush=True)

        data = ohlcv[si]
        if np.isnan(data[:, 3]).sum() > T - 60:
            continue

        factors = generate_factors(f"dataset{si % 30}", data)
        mL = min(factors.shape[0], T)

        factor_cols = list(range(DS_ID_COL)) + list(range(DS_ID_COL + 1, factors.shape[1]))
        f_all = np.nan_to_num(factors[:, factor_cols], nan=0.0, posinf=10.0, neginf=-10.0)

        pe = metric_raw[si, :mL, 0]
        pb = metric_raw[si, :mL, 1]
        ps_ttm = metric_raw[si, :mL, 2]
        dv = metric_raw[si, :mL, 3]
        turnover = metric_raw[si, :mL, 4]
        turnover_f = metric_raw[si, :mL, 5]
        vol_ratio = metric_raw[si, :mL, 6]
        total_mv = metric_raw[si, :mL, 7]
        circ_mv = metric_raw[si, :mL, 8]
        total_share = metric_raw[si, :mL, 9]
        float_share = metric_raw[si, :mL, 10]

        buy_lg = mflow_raw[si, :mL, 0]
        sell_lg = mflow_raw[si, :mL, 1]
        buy_elg = mflow_raw[si, :mL, 2]
        sell_elg = mflow_raw[si, :mL, 3]
        net_mf_vol = mflow_raw[si, :mL, 4]
        vol_daily = data[:mL, 4]

        metric_feat = np.column_stack([
            np.where(pe > 0, 1.0 / pe, 0.0),
            np.where(pb > 0, 1.0 / pb, 0.0),
            np.where(ps_ttm > 0, 1.0 / ps_ttm, 0.0),
            np.log(np.clip(np.nan_to_num(total_mv, nan=1e6), 1e4, None)),
            np.log(np.clip(np.nan_to_num(circ_mv, nan=1e6), 1e4, None)),
            np.nan_to_num(turnover),
            np.nan_to_num(turnover_f),
            np.nan_to_num(vol_ratio),
            np.nan_to_num(dv),
            np.where(total_share > 0, float_share / np.where(total_share > 0, total_share, 1.0), 0.0),
            np.where(circ_mv > 0, total_mv / np.where(circ_mv > 0, circ_mv, 1.0), 1.0),
        ]).astype(np.float32)

        main_buy = np.nan_to_num(buy_lg + buy_elg)
        main_sell = np.nan_to_num(sell_lg + sell_elg)
        mflow_feat = np.column_stack([
            np.where(vol_daily > 0, np.nan_to_num(net_mf_vol) / np.where(vol_daily > 0, vol_daily, 1.0), 0.0),
            np.where(vol_daily > 0, main_buy / np.where(vol_daily > 0, vol_daily, 1.0), 0.0),
            np.where(vol_daily > 0, main_sell / np.where(vol_daily > 0, vol_daily, 1.0), 0.0),
            np.where(vol_daily > 0, (main_buy - main_sell) / np.where(vol_daily > 0, vol_daily, 1.0), 0.0),
            np.where(vol_daily > 0, np.nan_to_num(net_mf_vol) / np.where(vol_daily > 0, vol_daily, 1.0), 0.0),
        ]).astype(np.float32)

        close_arr = data[:mL, 3]
        stock_ret1 = np.full(mL, np.nan, dtype=np.float32)
        stock_ret1[1:] = close_arr[1:] / close_arr[:-1] - 1
        rel_feat = np.column_stack([
            np.nan_to_num(stock_ret1 - cyb_ret[:mL]),
            np.nan_to_num(stock_ret1 - hs_ret[:mL]),
        ]).astype(np.float32)

        full_feat = np.concatenate([f_all[:mL], metric_feat[:mL], mflow_feat[:mL], rel_feat[:mL], mkt_state[:mL]], axis=1)

        for t in range(max(5, 60), mL - 1):
            if np.isnan(close_arr[t]) or np.isnan(close_arr[t+1]) or close_arr[t] == 0:
                continue
            ret1_val = close_arr[t+1] / close_arr[t] - 1.0
            if np.isnan(ret1_val) or np.isinf(ret1_val):
                continue

            X_samples.append(full_feat[t])
            y_samples.append(ret1_val)
            ds_samples.append(si % 30)
            t_samples.append(t)

    print(f"  Factors done in {time.time()-t_factor:.0f}s, samples: {len(y_samples):,}", flush=True)

    X_data = np.array(X_samples, dtype=np.float32)
    y_data = np.array(y_samples, dtype=np.float32)
    ds_data = np.array(ds_samples, dtype=np.int64)
    t_data = np.array(t_samples, dtype=np.int32)

    print(f"  Computing cross-sectional z-score normalization...", flush=True)
    unique_ts = np.unique(t_data)
    t_to_idx = {t: np.where(t_data == t)[0] for t in unique_ts}
    for t, idx in t_to_idx.items():
        X_day = X_data[idx]
        mean = X_day.mean(axis=0, keepdims=True)
        std = X_day.std(axis=0, keepdims=True) + 1e-8
        X_data[idx] = (X_day - mean) / std
    print(f"  Done, {len(unique_ts)} unique days normalized.", flush=True)

    t_max = t_data.max()
    t_train_cut = int(t_max * 0.65)
    t_val_cut = int(t_max * 0.80)

    train_mask = t_data <= t_train_cut
    val_mask = (t_data > t_train_cut) & (t_data <= t_val_cut)

    return (X_data[train_mask], y_data[train_mask], ds_data[train_mask],
            X_data[val_mask], y_data[val_mask], ds_data[val_mask],
            codes)


def train_one(args, market_filter=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    market_label = market_filter or "all"
    print(f"\n{'='*60}")
    print(f"Training: {market_label} ({'cuda' if str(device)!='cpu' else 'cpu'})")
    print(f"{'='*60}", flush=True)

    print("Building dataset...", flush=True)
    X_tr, y_tr, ds_tr, X_va, y_va, ds_va, codes = build_dataset(args.data_dir, market_filter)

    n_feat = X_tr.shape[1]
    pext = None

    ext_path = Path(args.output_dir) / "model_extreme.txt"
    if ext_path.exists():
        print("Loading p_ext model...", flush=True)
        booster = lgb.Booster(model_file=str(ext_path))
        n_fe = booster.num_feature()
        pe = booster.predict(X_tr[:, :n_fe]).astype(np.float32)
        pe_va = booster.predict(X_va[:, :n_fe]).astype(np.float32)
        X_tr = np.column_stack([X_tr, pe.reshape(-1, 1)])
        X_va = np.column_stack([X_va, pe_va.reshape(-1, 1)])
        n_feat += 1
        pext = True
        print(f"  p_ext added, feat_dim={n_feat}", flush=True)

    X_tr_t = torch.from_numpy(X_tr).float()
    y_tr_t = torch.from_numpy(y_tr).float()
    ds_tr_t = torch.from_numpy(ds_tr).long()

    X_va_t = torch.from_numpy(X_va).float()
    y_va_t = torch.from_numpy(y_va).float()
    ds_va_t = torch.from_numpy(ds_va).long()

    print(f"Train: {len(y_tr):,} samples | Val: {len(y_va):,} | Feat: {n_feat}", flush=True)

    model = StockMLP(n_feat, hidden=args.hidden, depth=args.depth,
                     dropout=args.dropout).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                   weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=max(1, args.epochs // 4), T_mult=2)

    best_ic = -float("inf")
    best_state = None
    patience = 0
    best_epoch = 0

    n_tr = len(y_tr)
    n_va = len(y_va)

    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n_tr)
        total_loss = 0.0
        n_batches = 0
        t_epoch = time.time()

        for start in range(0, n_tr, args.batch_size):
            end = min(start + args.batch_size, n_tr)
            idx = perm[start:end]

            xb = X_tr_t[idx].to(device)
            yb = y_tr_t[idx].to(device)
            db = ds_tr_t[idx].to(device)

            pred = model(xb, db)
            keep = ~torch.isnan(yb) & ~torch.isinf(yb)
            if keep.sum() < 10:
                continue

            optimizer.zero_grad()
            loss = ic_loss(pred[keep], yb[keep])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)

        model.eval()
        all_preds, all_ys = [], []
        with torch.no_grad():
            for start in range(0, n_va, args.batch_size):
                end = min(start + args.batch_size, n_va)
                xb = X_va_t[start:end].to(device)
                yb = y_va_t[start:end].to(device)
                db = ds_va_t[start:end].to(device)
                pred = model(xb, db).cpu().numpy()
                yb_np = yb.cpu().numpy()
                keep = ~np.isnan(yb_np) & ~np.isinf(yb_np)
                all_preds.append(pred[keep])
                all_ys.append(yb_np[keep])

        if all_preds:
            preds_v = np.concatenate(all_preds)
            ys_v = np.concatenate(all_ys)
            val_ic = compute_rank_ic(preds_v, ys_v)
        else:
            val_ic = float("nan")

        print(f"Epoch {epoch+1:3d}/{args.epochs} | Loss: {avg_loss:.4f} | "
              f"Val IC: {val_ic:.4f} | {time.time()-t_epoch:.0f}s", flush=True)

        if not np.isnan(val_ic) and val_ic > best_ic:
            best_ic = val_ic
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
            patience = 0
        else:
            patience += 1

        if patience >= args.patience:
            print(f"Early stopping at epoch {epoch+1}", flush=True)
            break

    print(f"  [{market_label}] Best Val IC: {best_ic:.4f} (epoch {best_epoch})", flush=True)

    suffix = f"_{market_label}"
    if best_state is not None:
        torch.save({"state_dict": best_state, "n_feat": n_feat,
                     "market": market_label, "best_ic": float(best_ic),
                     "N_FACTOR_COLS": N_FACTOR_COLS, "N_METRIC": N_METRIC,
                     "N_MFLOW": N_MFLOW, "N_REL": N_REL},
                    Path(args.output_dir) / f"rnn_gat2_best{suffix}.pt")
        print(f"Model saved: rnn_gat2_best{suffix}.pt", flush=True)

    return float(best_ic), market_label, len(codes)


def train(args):
    markets = [m.strip() for m in args.markets.split(",")] if args.markets else []
    results = []

    if not markets:
        best_ic, label, n_stocks = train_one(args, None)
        results.append((best_ic, label, n_stocks))
    else:
        for mkt in markets:
            best_ic, label, n_stocks = train_one(args, mkt)
            results.append((best_ic, label, n_stocks))

    if len(results) > 1:
        print(f"\n{'='*60}")
        print("MARKET COMPARISON")
        print(f"{'='*60}")
        print(f"  {'Market':<12} {'Stocks':<8} {'Best Val IC':<12}")
        print(f"  {'─'*35}")
        best_result = max(results, key=lambda x: x[0])
        for ic, label, n_stocks in results:
            star = " ★" if label == best_result[1] else ""
            print(f"  {label:<12} {n_stocks:<8} {ic:.4f}{star}")
        print(f"  Best model: rnn_gat2_best_{best_result[1]}.pt")
        print(f"{'='*60}", flush=True)

        best_state_all = None
        best_pt_path = Path(args.output_dir) / f"rnn_gat2_best_{best_result[1]}.pt"
        if best_pt_path.exists():
            ckpt = torch.load(str(best_pt_path), map_location="cpu", weights_only=False)
            ckpt["state_dict"] = {k: v for k, v in ckpt["state_dict"].items()}
            torch.save(ckpt, Path(args.output_dir) / "rnn_gat2_best.pt")
            print(f"Best model copied to: rnn_gat2_best.pt", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="../A股数据")
    p.add_argument("--output_dir", type=str, default=".")
    p.add_argument("--markets", type=str, default="",
                   help="Comma-separated market list, e.g. '主板,创业板,科创板'. Empty = all")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=8192)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
