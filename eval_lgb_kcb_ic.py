"""
评估 LGB 模型在科创板上的 IC 值（纯 LGB，不混合 NN）
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parent))
from backtest import build_full_dataset
from train import compute_rank_ic


def main():
    data_dir = Path(__file__).parent.parent / "A股数据"
    model_dir = Path(__file__).parent

    print("=" * 60)
    print("LGB 科创板 IC 评估（纯 LGB，alpha=1.0）")
    print("=" * 60)

    # 1. 构建完整数据集
    print("\n[1/3] 加载数据...", flush=True)
    t0 = time.time()
    preds_per_stock, codes, all_markets, raw_dates = build_full_dataset(str(data_dir))
    T_raw = len(raw_dates)
    T_out = T_raw - 60
    test_start_raw = int(T_raw * 0.80)
    print(f"  数据加载完成：{time.time() - t0:.0f}s")
    print(f"  测试区间：{raw_dates[test_start_raw]} ~ {raw_dates[-1]} ({T_raw - test_start_raw} 天)")

    # 2. 加载 LGB 模型
    print("\n[2/3] 加载 LGB 模型...", flush=True)
    lgb_path = model_dir / "model_lgb_reg.txt"
    if not lgb_path.exists():
        print("  ERROR: 找不到 model_lgb_reg.txt")
        return
    lgb_model = lgb.Booster(model_file=str(lgb_path))
    print(f"  LGB 模型加载完成")

    # 3. 只预测科创板股票
    print("\n[3/3] 评估科创板 IC...", flush=True)
    kcb_indices = [si for si in preds_per_stock if all_markets[si] == "科创板"]
    print(f"  科创板股票数：{len(kcb_indices)}")

    N = len(codes)
    all_preds = np.full((N, T_out), np.nan, dtype=np.float32)
    all_y = np.full((N, T_out), np.nan, dtype=np.float32)

    for si in kcb_indices:
        Xi, yi, vt, lgb_xi = preds_per_stock[si]
        vt_arr = np.array(vt, dtype=np.int32)
        mask_test = vt_arr >= test_start_raw
        tp = np.where(mask_test)[0]
        if len(tp) < 5:
            continue
        X_lgb = np.nan_to_num(lgb_xi[tp], nan=0.0, posinf=10.0, neginf=-10.0)
        lgb_preds = lgb_model.predict(X_lgb).astype(np.float32)
        for j, pos in enumerate(tp):
            tt = int(vt_arr[pos]) - 60
            if 0 <= tt < T_out:
                all_preds[si, tt] = lgb_preds[j]
                all_y[si, tt] = yi[tp[j]]

    # 4. 按天计算科创板 IC
    daily_ics = []
    for t in range(T_out - 1):
        p_day = all_preds[kcb_indices, t]
        r_day = all_y[kcb_indices, t]
        keep = ~np.isnan(p_day) & ~np.isnan(r_day) & ~np.isinf(r_day)
        if keep.sum() >= 5:
            ic = compute_rank_ic(p_day[keep], r_day[keep])
            if not np.isnan(ic):
                daily_ics.append(ic)

    daily_ics = np.array(daily_ics)
    icir = daily_ics.mean() / (daily_ics.std(ddof=1) + 1e-10) if len(daily_ics) > 5 else 0.0

    # 5. 输出结果
    print("\n" + "=" * 60)
    print("  科创板 LGB IC 评估结果")
    print("=" * 60)
    print(f"  IC Mean:              {daily_ics.mean():.4f}")
    print(f"  IC Std:               {daily_ics.std(ddof=1):.4f}")
    print(f"  ICIR:                 {icir:.4f}")
    print(f"  IC > 0 Ratio:         {(daily_ics > 0).mean() * 100:.1f}%")
    print(f"  Valid IC Days:        {len(daily_ics)}")
    print("=" * 60)

    # 更简单的对比：计算每个板块的 IC
    print("\n  各板块纯 LGB IC 对比：")
    for mkt_name in ["主板", "创业板", "科创板"]:
        mkt_indices = [si for si in preds_per_stock if all_markets[si] == mkt_name]
        if not mkt_indices:
            continue
        print(f"\n  --- {mkt_name}（{len(mkt_indices)} 只）---")
        
        mkt_preds = np.full((N, T_out), np.nan, dtype=np.float32)
        for si in mkt_indices:
            Xi, yi, vt, lgb_xi = preds_per_stock[si]
            vt_arr = np.array(vt, dtype=np.int32)
            mask_test = vt_arr >= test_start_raw
            tp = np.where(mask_test)[0]
            if len(tp) < 5:
                continue
            X_lgb = np.nan_to_num(lgb_xi[tp], nan=0.0, posinf=10.0, neginf=-10.0)
            lgb_preds = lgb_model.predict(X_lgb).astype(np.float32)
            for j, pos in enumerate(tp):
                tt = int(vt_arr[pos]) - 60
                if 0 <= tt < T_out:
                    mkt_preds[si, tt] = lgb_preds[j]

        mkt_ics = []
        for t in range(T_out - 1):
            p_day = mkt_preds[mkt_indices, t]
            r_day = all_y[mkt_indices, t]
            keep = ~np.isnan(p_day) & ~np.isnan(r_day) & ~np.isinf(r_day)
            if keep.sum() >= 5:
                ic = compute_rank_ic(p_day[keep], r_day[keep])
                if not np.isnan(ic):
                    mkt_ics.append(ic)
        mkt_ics = np.array(mkt_ics)
        if len(mkt_ics) > 0:
            mkt_icir = mkt_ics.mean() / (mkt_ics.std(ddof=1) + 1e-10)
            print(f"    IC Mean:  {mkt_ics.mean():.4f}")
            print(f"    ICIR:     {mkt_icir:.4f}")
            print(f"    IC>0:     {(mkt_ics > 0).mean() * 100:.1f}%")
            print(f"    Days:     {len(mkt_ics)}")


if __name__ == "__main__":
    main()