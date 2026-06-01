"""
一次性评估三个模块在科创板上的 IC 值
数据集自动缓存，避免重复加载
"""
import sys, time, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch; torch.set_num_threads(4)
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parent))
from backtest import build_full_dataset
from model import StockMLP
from train import compute_rank_ic

CACHE_FILE = Path(__file__).parent / ".dataset_cache.pkl"
CACHE_VERSION = 3  # 版本号：缓存维度改变时需 +1


def get_dataset(data_dir):
    if CACHE_FILE.exists():
        print("  发现缓存，直接加载...", flush=True)
        t0 = time.time()
        try:
            with open(CACHE_FILE, "rb") as f:
                cached_version, preds_per_stock, codes, all_markets, raw_dates = pickle.load(f)
        except ValueError:
            # 旧缓存格式不包含版本号，删除重建
            print("  旧格式缓存，删除重建...", flush=True)
            CACHE_FILE.unlink()
            return get_dataset(data_dir)
        if cached_version != CACHE_VERSION:
            print(f"  缓存版本 {cached_version} ≠ 当前 {CACHE_VERSION}，删除重建...", flush=True)
            CACHE_FILE.unlink()
            return get_dataset(data_dir)
        print(f"  缓存加载完成：{time.time() - t0:.0f}s", flush=True)
        return preds_per_stock, codes, all_markets, raw_dates

    print("  无缓存，重新构建数据集...", flush=True)
    t0 = time.time()
    preds_per_stock, codes, all_markets, raw_dates = build_full_dataset(str(data_dir))
    print(f"  数据集构建完成：{time.time() - t0:.0f}s", flush=True)

    print("  保存缓存...", flush=True)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump((CACHE_VERSION, preds_per_stock, codes, all_markets, raw_dates), f)
    print(f"  缓存已保存到 {CACHE_FILE.name}", flush=True)
    return preds_per_stock, codes, all_markets, raw_dates


def predict_nn(preds_per_stock, all_markets, codes, test_start_raw, T_out, device, model_dir):
    """纯 NN 预测（根据模型自动检测是否需要 p_ext）"""
    N = len(codes)
    all_preds = np.full((N, T_out), np.nan, dtype=np.float32)
    all_y = np.full((N, T_out), np.nan, dtype=np.float32)

    # 加载极端分类器（用于添加 p_ext 特征）
    ext_path = Path(__file__).parent / "model_extreme.txt"
    has_p_ext_model = ext_path.exists()
    ext_cls = None
    N_COLS_FOR_EXTREME = 229  # 与 backtest.py 保持一致
    if has_p_ext_model:
        print("    Loading p_ext model for NN...", flush=True)
        ext_cls = lgb.Booster(model_file=str(ext_path))

    market_groups = {}
    for si in preds_per_stock:
        market_groups.setdefault(all_markets[si], []).append(si)

    for mkt, si_list in market_groups.items():
        print(f"    NN 预测 {mkt}：{len(si_list)} 只...", flush=True)
        mp = model_dir / f"rnn_gat2_best_{mkt}.pt"
        if not mp.exists():
            mp = model_dir / "rnn_gat2_best.pt"
        ckpt = torch.load(str(mp), map_location=device, weights_only=False)
        # 从 state_dict 推断真实 n_feat（bn_in.running_mean 维度 - ds_embed_dim）
        real_n_feat = ckpt["state_dict"]["bn_in.running_mean"].shape[0] - 32
        model_n_feat = ckpt.get("n_feat", real_n_feat)
        if model_n_feat != real_n_feat:
            print(f"    Warning: n_feat metadata={model_n_feat}, actual weights={real_n_feat}, using correct value", flush=True)
            model_n_feat = real_n_feat
        model = StockMLP(model_n_feat).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        
        # 获取样本数据的特征维度（用于判断是否需要添加 p_ext）
        sample_si = next(iter(si_list))
        Xi_sample, _, _, _ = preds_per_stock[sample_si]
        data_n_feat = Xi_sample.shape[1]
        
        # 判断是否需要添加 p_ext
        need_p_ext = (model_n_feat > data_n_feat) and has_p_ext_model
        print(f"    Model n_feat={model_n_feat}, Data n_feat={data_n_feat}, need_p_ext={need_p_ext}", flush=True)
        
        for si in si_list:
            Xi, yi, vt, lgb_xi = preds_per_stock[si]
            vt_arr = np.array(vt, dtype=np.int32)
            mask_test = vt_arr >= test_start_raw
            tp = np.where(mask_test)[0]
            if len(tp) < 5:
                continue
            Xt = Xi[tp]
            yt = yi[tp]
            
            # 确保特征维度与模型匹配
            if Xt.shape[1] > model_n_feat:
                # 数据特征数超过模型，截断多余列（可能是 p_ext）
                print(f"      Warning: Data has {Xt.shape[1]} features, model expects {model_n_feat}, truncating...", flush=True)
                Xt = Xt[:, :model_n_feat]
            elif Xt.shape[1] < model_n_feat and need_p_ext:
                # 数据特征数不足且需要 p_ext，则添加
                lgb_Xt = lgb_xi[tp]
                pe_ext = ext_cls.predict(lgb_Xt[:, :N_COLS_FOR_EXTREME]).astype(np.float32)
                Xt = np.column_stack([Xt, pe_ext])
            
            ds = np.full(len(Xt), si % 30, dtype=np.int64)
            mn = Xt.mean(axis=0, keepdims=True)
            sd = Xt.std(axis=0, keepdims=True) + 1e-8
            Xn = (Xt - mn) / sd
            with torch.no_grad():
                preds = model(torch.from_numpy(Xn).to(device),
                              torch.from_numpy(ds).to(device)).cpu().numpy()
            for j, pos in enumerate(tp):
                tt = int(vt_arr[pos]) - 60
                if 0 <= tt < T_out:
                    all_preds[si, tt] = preds[j]
                    all_y[si, tt] = yt[j]

    # 板块内截面 z-score
    t_test_start_out = test_start_raw - 60
    for t in range(t_test_start_out, T_out - 1):
        for mkt, si_list in market_groups.items():
            si_valid = [si for si in si_list if not np.isnan(all_preds[si, t])]
            if len(si_valid) < 3:
                continue
            vals = all_preds[si_valid, t]
            mu, std = vals.mean(), vals.std() + 1e-8
            all_preds[si_valid, t] = (vals - mu) / std

    return all_preds, all_y


def predict_lgb(preds_per_stock, all_markets, codes, test_start_raw, T_out, lgb_model):
    """纯 LGB 预测"""
    N = len(codes)
    all_preds = np.full((N, T_out), np.nan, dtype=np.float32)
    all_y = np.full((N, T_out), np.nan, dtype=np.float32)

    market_groups = {}
    for si in preds_per_stock:
        market_groups.setdefault(all_markets[si], []).append(si)

    for si in preds_per_stock:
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

    # 板块内截面 z-score
    t_test_start_out = test_start_raw - 60
    for t in range(t_test_start_out, T_out - 1):
        for mkt, si_list in market_groups.items():
            si_valid = [si for si in si_list if not np.isnan(all_preds[si, t])]
            if len(si_valid) < 3:
                continue
            vals = all_preds[si_valid, t]
            mu, std = vals.mean(), vals.std() + 1e-8
            all_preds[si_valid, t] = (vals - mu) / std

    return all_preds, all_y


def predict_hybrid(preds_per_stock, all_markets, codes, test_start_raw, T_out, device, model_dir, lgb_model):
    """当前混合策略：主板=纯NN, 创业板/科创板=纯LGB"""
    # 先用 NN 预测全部
    nn_preds, all_y = predict_nn(preds_per_stock, all_markets, codes, test_start_raw, T_out, device, model_dir)

    N = len(codes)
    all_preds = nn_preds.copy()

    market_groups = {}
    for si in preds_per_stock:
        market_groups.setdefault(all_markets[si], []).append(si)

    # 对创业板/科创板用 LGB 替换
    lgb_mkts = {"创业板", "科创板"}
    for mkt, si_list in market_groups.items():
        if mkt not in lgb_mkts:
            continue
        print(f"    Hybrid 用 LGB 替换 {mkt}...", flush=True)
        for si in si_list:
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

    # 板块内截面 z-score
    t_test_start_out = test_start_raw - 60
    for t in range(t_test_start_out, T_out - 1):
        for mkt, si_list in market_groups.items():
            si_valid = [si for si in si_list if not np.isnan(all_preds[si, t])]
            if len(si_valid) < 3:
                continue
            vals = all_preds[si_valid, t]
            mu, std = vals.mean(), vals.std() + 1e-8
            all_preds[si_valid, t] = (vals - mu) / std

    return all_preds, all_y


def compute_market_ic(all_preds, all_y, market_indices, T_out):
    """计算指定板块的每日 IC"""
    daily_ics = []
    for t in range(T_out - 1):
        p_day = all_preds[market_indices, t]
        r_day = all_y[market_indices, t]
        keep = ~np.isnan(p_day) & ~np.isnan(r_day) & ~np.isinf(r_day)
        if keep.sum() >= 5:
            ic = compute_rank_ic(p_day[keep], r_day[keep])
            if not np.isnan(ic):
                daily_ics.append(ic)
    daily_ics = np.array(daily_ics)
    icir = daily_ics.mean() / (daily_ics.std(ddof=1) + 1e-10) if len(daily_ics) > 5 else 0.0
    return daily_ics, icir


def print_ic_table(results):
    """打印三个板块 × 三个策略的 IC 对比表"""
    print("\n" + "=" * 70)
    print(f"{'策略':<12} {'板块':<8} {'IC Mean':<10} {'ICIR':<10} {'IC>0':<8} {'天数':<6}")
    print("=" * 70)
    for strategy, data in results.items():
        for i, (mkt, ic_mean, icir, ic_pos_ratio, days) in enumerate(data):
            prefix = strategy if i == 0 else ""
            print(f"{prefix:<12} {mkt:<8} {ic_mean:<10.4f} {icir:<10.4f} {ic_pos_ratio:<8.1f} {days:<6}")
    print("=" * 70)


def main():
    data_dir = Path(__file__).parent.parent / "A股数据"
    model_dir = Path(__file__).parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # ===== 1. 加载/缓存数据集 =====
    print("\n" + "=" * 60)
    print("1. 数据集加载（自动缓存）")
    print("=" * 60)
    t0 = time.time()
    preds_per_stock, codes, all_markets, raw_dates = get_dataset(data_dir)
    T_raw = len(raw_dates)
    T_out = T_raw - 60
    test_start_raw = int(T_raw * 0.80)
    print(f"   测试区间：{raw_dates[test_start_raw]} ~ {raw_dates[-1]} ({T_raw - test_start_raw} 天)")

    # 各板块索引
    mkt_indices = {
        "主板": [si for si in preds_per_stock if all_markets[si] == "主板"],
        "创业板": [si for si in preds_per_stock if all_markets[si] == "创业板"],
        "科创板": [si for si in preds_per_stock if all_markets[si] == "科创板"],
    }
    for mkt, idx_list in mkt_indices.items():
        print(f"   {mkt}：{len(idx_list)} 只")
    print(f"   总耗时：{time.time() - t0:.0f}s", flush=True)

    # ===== 2. 加载模型 =====
    print("\n" + "=" * 60)
    print("2. 加载模型")
    print("=" * 60)
    lgb_path = model_dir / "model_lgb_reg.txt"
    lgb_model = lgb.Booster(model_file=str(lgb_path))
    print("   LGB 模型加载完成", flush=True)
    print("   NN 模型在预测时按板块动态加载", flush=True)

    # ===== 3. 三种策略评估 =====
    results = {}
    strategies = [
        ("纯 NN", lambda: predict_nn(preds_per_stock, all_markets, codes, test_start_raw, T_out, device, model_dir)),
        ("纯 LGB", lambda: predict_lgb(preds_per_stock, all_markets, codes, test_start_raw, T_out, lgb_model)),
        ("混合策略", lambda: predict_hybrid(preds_per_stock, all_markets, codes, test_start_raw, T_out, device, model_dir, lgb_model)),
    ]

    for strategy_name, predict_fn in strategies:
        print(f"\n" + "-" * 60)
        print(f"  预测：{strategy_name}")
        print("-" * 60)
        t1 = time.time()
        all_preds, all_y = predict_fn()
        print(f"   预测完成：{time.time() - t1:.0f}s", flush=True)

        # 计算各板块 IC
        strategy_results = []
        for mkt in ["主板", "创业板", "科创板"]:
            idx_arr = np.array(mkt_indices[mkt], dtype=np.int32)
            daily_ics, icir = compute_market_ic(all_preds, all_y, idx_arr, T_out)
            if len(daily_ics) > 0:
                strategy_results.append((
                    mkt,
                    float(daily_ics.mean()),
                    float(icir),
                    float((daily_ics > 0).mean() * 100),
                    len(daily_ics)
                ))
            else:
                strategy_results.append((mkt, 0.0, 0.0, 0.0, 0))
        results[strategy_name] = strategy_results

    # ===== 4. 打印汇总对比表 =====
    print("\n" + "\n" + "=" * 70)
    print("  科创板三个模块 IC 对比汇总")
    print("=" * 70)
    print_ic_table(results)

    # 科创板专项对比
    print("\n" + "=" * 70)
    print("  科创板专项对比")
    print("=" * 70)
    print(f"{'策略':<12} {'IC Mean':<12} {'ICIR':<12} {'IC>0':<10} {'天数':<8}")
    print("-" * 70)
    for strategy_name, data in results.items():
        for mkt, ic_mean, icir, ic_pos, days in data:
            if mkt == "科创板":
                print(f"{strategy_name:<12} {ic_mean:<12.4f} {icir:<12.4f} {ic_pos:<10.1f} {days:<8}")
    print("=" * 70)

    # 最佳策略推荐
    print("\n  推荐：")
    best_ic = -999
    best_name = ""
    for strategy_name, data in results.items():
        for mkt, ic_mean, icir, ic_pos, days in data:
            if mkt == "科创板" and ic_mean > best_ic:
                best_ic = ic_mean
                best_name = strategy_name
    print(f"    科创板 IC 最佳策略：{best_name}（IC={best_ic:.4f}）")
    print()


if __name__ == "__main__":
    main()