"""
每日预测 + 选股（StockMLP 截面版）

用法:
    python daily_predict.py --data_dir ../A股数据 --date 20260601 --n_hold 20 --k_trade 3
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sys
sys.path.insert(0, str(Path(__file__).parent))
from factor import generate_factors
from model import StockMLP
import lightgbm as lgb

DS_ID_COL = 228
N_COLS_FOR_EXTREME = 229
N_FACTOR_COLS = 262


def build_features(data_dir, codes, latest_date):
    data_dir = Path(data_dir)
    cal = pd.read_csv(data_dir / "trade_cal.csv")
    cal["cal_date"] = cal["cal_date"].astype(str)
    all_dates = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())
    idx = all_dates.index(latest_date)

    from train import METRIC_COLS, MFLOW_COLS, N_METRIC, N_MFLOW, N_REL, N_MARKET_STATE

    window_size = min(1500, idx)
    window_dates = all_dates[max(0, idx - window_size): idx + 1]
    T = len(window_dates)
    N = len(codes)
    code_to_idx = {c: i for i, c in enumerate(codes)}

    ohlcv = np.full((N, T, 5), np.nan, dtype=np.float32)
    print(f"  Loading OHLCV: {len(window_dates)} days...", flush=True)
    for t, d in enumerate(window_dates):
        if t % 200 == 0:
            print(f"    OHLCV {t}/{len(window_dates)}", flush=True)
        fp = data_dir / "daily" / f"{d}.csv"
        if not fp.exists():
            continue
        df = pd.read_csv(fp, usecols=["ts_code", "open", "high", "low", "close", "vol"])
        arr = df[["ts_code", "open", "high", "low", "close", "vol"]].values
        for row in arr:
            idx2 = code_to_idx.get(row[0])
            if idx2 is not None:
                ohlcv[idx2, t, :] = row[1:].astype(np.float32)

    metric_raw = np.full((N, T, N_METRIC), np.nan, dtype=np.float32)
    mflow_raw = np.full((N, T, len(MFLOW_COLS)), np.nan, dtype=np.float32)
    print(f"  Loading metric/moneyflow...", flush=True)
    for t, d in enumerate(window_dates):
        for sub, cols, store in [("metric", METRIC_COLS, metric_raw), ("moneyflow", MFLOW_COLS, mflow_raw)]:
            fp = data_dir / sub / f"{d}.csv"
            if not fp.exists():
                continue
            df = pd.read_csv(fp, usecols=["ts_code"] + cols)
            arr = df[["ts_code"] + cols].values
            for row in arr:
                idx2 = code_to_idx.get(row[0])
                if idx2 is not None:
                    store[idx2, t, :] = row[1:].astype(np.float32)

    market_dir = data_dir / "market"
    cyb_map, hs_map = {}, {}
    for fname, mp in [("399006.SZ.csv", cyb_map), ("000300.SH.csv", hs_map)]:
        fp = market_dir / fname
        if fp.exists():
            df = pd.read_csv(fp, parse_dates=["trade_date"])
            for _, r in df.iterrows():
                mp[r["trade_date"].strftime("%Y%m%d")] = r["close"]

    cyb_ret = np.full(T, np.nan, dtype=np.float32)
    hs_ret = np.full(T, np.nan, dtype=np.float32)
    for t in range(1, T):
        dc, dp = window_dates[t], window_dates[t-1]
        if dc in cyb_map and dp in cyb_map and cyb_map[dp] != 0:
            cyb_ret[t] = cyb_map[dc] / cyb_map[dp] - 1
        if dc in hs_map and dp in hs_map and hs_map[dp] != 0:
            hs_ret[t] = hs_map[dc] / hs_map[dp] - 1

    cyb_filled = np.nan_to_num(cyb_ret, nan=0.0)
    mkt_state = np.column_stack([
        pd.Series(cyb_filled).rolling(20, min_periods=5).mean().values.astype(np.float32),
        pd.Series(cyb_filled).rolling(20, min_periods=5).std().values.astype(np.float32),
        pd.Series(cyb_filled).rolling(60, min_periods=10).mean().values.astype(np.float32),
    ])
    mkt_state = np.nan_to_num(mkt_state, nan=0.0)

    ext_path = Path(__file__).parent / "model_extreme.txt"
    has_p_ext = ext_path.exists()
    ext_cls = None
    if has_p_ext:
        with open(ext_path, "r", encoding="utf-8") as f:
            ext_cls = lgb.Booster(model_str=f.read())

    features = {}
    print(f"  Computing factors for {N} stocks...", flush=True)
    for si in range(N):
        if si % 500 == 0:
            print(f"    Factor {si}/{N}", flush=True)
        data = ohlcv[si]
        if np.isnan(data[:, 3]).sum() > T - 5:
            continue
        factors = generate_factors(f"dataset{si % 30}", data)
        mL = min(factors.shape[0], T)
        if mL < 5:
            continue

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

        metric_feat = np.column_stack([
            np.where(pe > 0, 1.0 / pe, 0.0),
            np.where(pb > 0, 1.0 / pb, 0.0),
            np.where(ps_ttm > 0, 1.0 / ps_ttm, 0.0),
            np.log(np.clip(np.nan_to_num(total_mv, nan=1e6), 1e4, None)),
            np.log(np.clip(np.nan_to_num(circ_mv, nan=1e6), 1e4, None)),
            np.nan_to_num(turnover), np.nan_to_num(turnover_f),
            np.nan_to_num(vol_ratio), np.nan_to_num(dv),
            np.where(total_share > 0, float_share / np.where(total_share > 0, total_share, 1.0), 0.0),
            np.where(circ_mv > 0, total_mv / np.where(circ_mv > 0, circ_mv, 1.0), 1.0),
        ]).astype(np.float32)

        buy_lg = mflow_raw[si, :mL, 0]; sell_lg = mflow_raw[si, :mL, 1]
        buy_elg = mflow_raw[si, :mL, 2]; sell_elg = mflow_raw[si, :mL, 3]
        net_mf_vol = mflow_raw[si, :mL, 4]; vol_daily = data[:mL, 4]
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

        full_feat = np.nan_to_num(np.concatenate([f_all[-1:], metric_feat[-1:], mflow_feat[-1:], rel_feat[-1:], mkt_state[-1:]], axis=1),
                                   nan=0.0, posinf=10.0, neginf=-10.0)

        if has_p_ext:
            pe = ext_cls.predict(factors[-1:, :N_COLS_FOR_EXTREME]).astype(np.float32)
            full_feat = np.concatenate([full_feat, pe.reshape(1, -1)], axis=1)

        features[codes[si]] = full_feat[0].astype(np.float32)

    return features


def lgb_raw_features(data_dir, codes, latest_date):
    """提取每只股票当天原始的 229 维因子（给 LGB 用）"""
    data_dir = Path(data_dir)
    cal = pd.read_csv(data_dir / "trade_cal.csv")
    cal["cal_date"] = cal["cal_date"].astype(str)
    all_dates = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())
    idx = all_dates.index(latest_date)
    window_size = min(1500, idx)
    window_dates = all_dates[max(0, idx - window_size): idx + 1]
    T = len(window_dates)
    N = len(codes)
    code_to_idx = {c: i for i, c in enumerate(codes)}

    ohlcv = np.full((N, T, 5), np.nan, dtype=np.float32)
    for t, d in enumerate(window_dates):
        fp = data_dir / "daily" / f"{d}.csv"
        if not fp.exists(): continue
        df = pd.read_csv(fp, usecols=["ts_code", "open", "high", "low", "close", "vol"])
        arr = df[["ts_code", "open", "high", "low", "close", "vol"]].values
        for row in arr:
            idx2 = code_to_idx.get(row[0])
            if idx2 is not None: ohlcv[idx2, t, :] = row[1:].astype(np.float32)

    result = {}
    for si in range(N):
        data = ohlcv[si]
        if np.isnan(data[:, 3]).sum() > T - 5: continue
        factors = generate_factors(f"dataset{si % 30}", data)
        if factors.shape[0] < 1: continue
        result[codes[si]] = np.nan_to_num(factors[-1, :229], nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    return result


def predict_and_rank(feature_seqs, lgb_feats, code_markets, alpha_map):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_codes = list(feature_seqs.keys())
    model_dir = Path(__file__).parent

    market_groups = {}
    for c in all_codes:
        mkt = code_markets.get(c, "all")
        market_groups.setdefault(mkt, []).append(c)

    all_scored = []
    lgb_model = None
    lgb_path = model_dir / "model_lgb_reg.txt"
    if lgb_path.exists():
        with open(lgb_path, "r", encoding="utf-8") as f:
            lgb_model = lgb.Booster(model_str=f.read())

    for mkt, grp_codes in market_groups.items():
        X = np.stack([feature_seqs[c] for c in grp_codes], axis=0)
        N = X.shape[0]

        mean = X.mean(axis=0, keepdims=True)
        std = X.std(axis=0, keepdims=True) + 1e-8
        X = (X - mean) / std

        model_path = model_dir / f"rnn_gat2_best_{mkt}.pt"
        if not model_path.exists():
            model_path = model_dir / "rnn_gat2_best.pt"
        ckpt = torch.load(str(model_path), map_location=dev, weights_only=False)
        n_feat = ckpt.get("n_feat", X.shape[1])
        ds_ids = np.array([all_codes.index(c) % 30 for c in grp_codes], dtype=np.int64)

        model = StockMLP(n_feat).to(dev)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        with torch.no_grad():
            xb = torch.from_numpy(X).to(dev)
            db = torch.from_numpy(ds_ids).to(dev)
            mlp_preds = model(xb, db).cpu().numpy()

        alpha = alpha_map.get(mkt, 0.5)
        if lgb_model is not None and alpha > 0:
            X_lgb = np.stack([lgb_feats.get(c, np.zeros(229, dtype=np.float32)) for c in grp_codes], axis=0)
            lgb_preds = lgb_model.predict(X_lgb).astype(np.float32)
            final_preds = (1 - alpha) * mlp_preds + alpha * lgb_preds
        else:
            final_preds = mlp_preds

        p_mean = final_preds.mean()
        p_std = final_preds.std() + 1e-8
        final_preds = (final_preds - p_mean) / p_std

        for c, p in zip(grp_codes, final_preds):
            all_scored.append((c, float(p)))

    all_scored.sort(key=lambda x: x[1], reverse=True)
    return all_scored


def daily_trade_decision(scored_stocks, prev_holdings, n_hold=20, k_trade=3):
    ranked_codes = [c for c, _ in scored_stocks]
    if len(prev_holdings) == 0:
        new_holdings = set(ranked_codes[:n_hold])
        return new_holdings, list(new_holdings), []
    hold_scores = {c: s for c, s in scored_stocks if c in prev_holdings}
    sorted_hold = sorted(hold_scores.items(), key=lambda x: x[1])
    n_sell = min(k_trade, len(sorted_hold) - 1) if len(sorted_hold) > 1 else 0
    to_sell = [c for c, _ in sorted_hold[:n_sell]]
    keep = prev_holdings - set(to_sell)
    external = [c for c in ranked_codes if c not in keep and c not in set(to_sell)]
    to_buy = external[:n_sell]
    return keep | set(to_buy), to_buy, to_sell


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="../A股数据")
    p.add_argument("--date", type=str, required=True)
    p.add_argument("--n_hold", type=int, default=20)
    p.add_argument("--k_trade", type=int, default=3)
    p.add_argument("--holdings_file", type=str, default="today_holdings.txt")
    p.add_argument("--alpha_nn", type=float, default=0.0, help="alpha for 主板 (0=纯MLP)")
    p.add_argument("--alpha_lgb", type=float, default=1.0, help="alpha for 创业板/科创板 (1=纯LGB)")
    p.add_argument("--capital", type=float, default=0, help="总资金(元), 0=不计算股数")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    basic = pd.read_csv(data_dir / "basic.csv")
    code_markets = dict(zip(basic["ts_code"], basic["market"]))
    mask = ~basic["name"].str.contains("ST", na=False)
    mask &= basic["market"] != "北交所"
    codes = basic[mask]["ts_code"].tolist()

    print(f"\n{'='*60}\n  每日预测 | 日期: {args.date} | 股票池: {len(codes)} 只\n{'='*60}\n")

    feature_seqs = build_features(data_dir, codes, args.date)
    lgb_feats = lgb_raw_features(data_dir, codes, args.date)

    alpha_map = {"主板": args.alpha_nn, "创业板": args.alpha_lgb, "科创板": args.alpha_lgb}
    scored = predict_and_rank(feature_seqs, lgb_feats, code_markets, alpha_map)

    prev_holdings = set()
    hp = Path(args.holdings_file)
    if hp.exists():
        prev_holdings = set(hp.read_text().strip().split("\n"))
        print(f"昨日持仓: {len(prev_holdings)} 只")
    else:
        print("首次运行")

    new_holdings, to_buy, to_sell = daily_trade_decision(scored, prev_holdings, args.n_hold, args.k_trade)

    print(f"\nTop 10:")
    for i, (code, score) in enumerate(scored[:10]):
        print(f"  {i+1}. {code}  {score:.6f}")
    if to_sell:
        print(f"\n卖出 ({len(to_sell)}):")
        for c in to_sell:
            print(f"  {c}")
    if to_buy:
        print(f"\n买入 ({len(to_buy)}):")
        for c in to_buy:
            print(f"  {c}")

    weight = 1.0 / args.n_hold
    print(f"\n持仓: {len(new_holdings)} 只 (各 {weight*100:.1f}%)")
    for c in sorted(new_holdings):
        s = dict(scored).get(c, 0)
        print(f"  {c}  {s:.6f}")

    if args.capital > 0:
        df_day = pd.read_csv(data_dir / "daily" / f"{args.date}.csv",
                             usecols=["ts_code", "close"])
        price_map = dict(zip(df_day["ts_code"], df_day["close"].values))
        per_stock = args.capital / args.n_hold
        print(f"\n实际买卖 (总资金 ¥{args.capital:,.0f}, 每只 ¥{per_stock:,.0f}):")
        print(f"  {'代码':<12} {'现价':>10} {'股数(手)':>10} {'金额':>12} {'操作'}")
        print(f"  {'─'*50}")
        for c in sorted(new_holdings):
            price = price_map.get(c, 0)
            if price <= 0: continue
            shares = int(per_stock / price / 100) * 100
            amount = shares * price
            action = "买入" if c in to_buy else "持有"
            print(f"  {c:<12} {price:>10.2f} {shares:>10} {amount:>12.0f} {action}")

    hp.write_text("\n".join(new_holdings))
    df = pd.DataFrame([(c, s, weight if c in new_holdings else 0.0)
                       for c, s in scored], columns=["ts_code", "pred_score", "weight"])
    df.to_csv(f"predictions_{args.date}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
