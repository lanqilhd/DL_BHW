"""
历史回测脚本 v2 — 简化正确的交易逻辑
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch; torch.set_num_threads(4)
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parent))
from factor import generate_factors
from model import StockMLP
from train import (N_FACTOR_COLS, N_METRIC, N_MFLOW, N_REL, N_MARKET_STATE, METRIC_COLS, MFLOW_COLS, _preload_csv, compute_rank_ic)

SEQ_LEN = 60; DS_ID_COL = 228; N_COLS_FOR_EXTREME = 229


def build_full_dataset(data_dir):
    data_dir = Path(data_dir)
    cal = pd.read_csv(data_dir / "trade_cal.csv"); cal["cal_date"] = cal["cal_date"].astype(str)
    all_trade_dates = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())
    daily_dir = data_dir / "daily"
    trade_dates = [d for d in all_trade_dates if (daily_dir / f"{d}.csv").exists() and d >= "20160101"]

    basic = pd.read_csv(data_dir / "basic.csv")
    code_markets = dict(zip(basic["ts_code"], basic["market"]))
    mask = ~basic["name"].str.contains("ST", na=False) & (basic["market"] != "北交所")
    codes = basic[mask]["ts_code"].tolist()
    all_markets = [code_markets.get(c, "其他") for c in codes]
    N, T_code = len(codes), len(trade_dates)
    code_to_idx = {c: i for i, c in enumerate(codes)}

    print(f"Loading {N} stocks × {T_code} days...", flush=True)
    t0 = time.time()
    ohlcv = np.full((N, T_code, 5), np.nan, dtype=np.float32)
    for t, d in enumerate(trade_dates):
        if t % 500 == 0: print(f"  OHLCV {t}/{T_code} ({time.time()-t0:.0f}s)", flush=True)
        fp = daily_dir / f"{d}.csv"
        if not fp.exists(): continue
        df = pd.read_csv(fp, usecols=["ts_code", "open", "high", "low", "close", "vol"])
        arr = df[["ts_code", "open", "high", "low", "close", "vol"]].values
        for row in arr:
            idx = code_to_idx.get(row[0])
            if idx is not None: ohlcv[idx, t, :] = row[1:].astype(np.float32)
    print(f"  OHLCV: {time.time()-t0:.0f}s"); t0 = time.time()

    metric_raw = _preload_csv(data_dir, "metric", codes, trade_dates, METRIC_COLS)
    mflow_raw = _preload_csv(data_dir, "moneyflow", codes, trade_dates, MFLOW_COLS)

    market_dir = data_dir / "market"; cyb_map, hs_map = {}, {}
    if (market_dir / "399006.SZ.csv").exists():
        cyb = pd.read_csv(market_dir / "399006.SZ.csv", parse_dates=["trade_date"])
        cyb_map = dict(zip(cyb["trade_date"].dt.strftime("%Y%m%d"), cyb["close"].values))
    if (market_dir / "000300.SH.csv").exists():
        hs = pd.read_csv(market_dir / "000300.SH.csv", parse_dates=["trade_date"])
        hs_map = dict(zip(hs["trade_date"].dt.strftime("%Y%m%d"), hs["close"].values))
    cyb_ret = np.full(T_code, np.nan, dtype=np.float32); hs_ret = np.full(T_code, np.nan, dtype=np.float32)
    for t in range(1, T_code):
        dc, dp = trade_dates[t], trade_dates[t-1]
        if dc in cyb_map and dp in cyb_map and cyb_map[dp] != 0: cyb_ret[t] = cyb_map[dc]/cyb_map[dp] - 1
        if dc in hs_map and dp in hs_map and hs_map[dp] != 0: hs_ret[t] = hs_map[dc]/hs_map[dp] - 1

    cyb_filled = np.nan_to_num(cyb_ret, nan=0.0)
    mkt_state = np.column_stack([
        pd.Series(cyb_filled).rolling(20, min_periods=5).mean().values.astype(np.float32),
        pd.Series(cyb_filled).rolling(20, min_periods=5).std().values.astype(np.float32),
        pd.Series(cyb_filled).rolling(60, min_periods=10).mean().values.astype(np.float32),
    ])
    mkt_state = np.nan_to_num(mkt_state, nan=0.0)

    print(f"  Building factors...", flush=True)
    ext_path = Path(__file__).parent / "model_extreme.txt"
    has_p_ext = ext_path.exists()
    ext_cls = None
    if has_p_ext:
        print("  Loading p_ext model...", flush=True)
        ext_cls = lgb.Booster(model_file=str(ext_path))

    preds_per_stock = {}
    for si in range(N):
        if si % 500 == 0: print(f"  Factor {si}/{N} ({time.time()-t0:.0f}s)", flush=True)
        data = ohlcv[si]
        if np.isnan(data[:, 3]).sum() > T_code - 60: continue
        factors = generate_factors(f"dataset{si % 30}", data); mL = min(factors.shape[0], T_code)
        factor_cols = list(range(DS_ID_COL)) + list(range(DS_ID_COL + 1, factors.shape[1]))
        f_all = np.nan_to_num(factors[:, factor_cols], nan=0.0, posinf=10.0, neginf=-10.0)
        pe=metric_raw[si,:mL,0]; pb=metric_raw[si,:mL,1]; ps_ttm=metric_raw[si,:mL,2]; dv=metric_raw[si,:mL,3]
        turnover=metric_raw[si,:mL,4]; turnover_f=metric_raw[si,:mL,5]; vol_ratio=metric_raw[si,:mL,6]
        total_mv=metric_raw[si,:mL,7]; circ_mv=metric_raw[si,:mL,8]
        total_share=metric_raw[si,:mL,9]; float_share=metric_raw[si,:mL,10]
        metric_feat = np.column_stack([
            np.where(pe>0,1.0/pe,0), np.where(pb>0,1.0/pb,0), np.where(ps_ttm>0,1.0/ps_ttm,0),
            np.log(np.clip(np.nan_to_num(total_mv,nan=1e6),1e4,None)), np.log(np.clip(np.nan_to_num(circ_mv,nan=1e6),1e4,None)),
            np.nan_to_num(turnover), np.nan_to_num(turnover_f), np.nan_to_num(vol_ratio), np.nan_to_num(dv),
            np.where(total_share>0,float_share/np.where(total_share>0,total_share,1),0),
            np.where(circ_mv>0,total_mv/np.where(circ_mv>0,circ_mv,1),1)]).astype(np.float32)
        buy_lg=mflow_raw[si,:mL,0]; sell_lg=mflow_raw[si,:mL,1]; buy_elg=mflow_raw[si,:mL,2]; sell_elg=mflow_raw[si,:mL,3]
        net_mf_vol=mflow_raw[si,:mL,4]; vol_daily=data[:mL,4]
        mb=np.nan_to_num(buy_lg+buy_elg); ms=np.nan_to_num(sell_lg+sell_elg)
        mflow_feat = np.column_stack([
            np.where(vol_daily>0,np.nan_to_num(net_mf_vol)/np.where(vol_daily>0,vol_daily,1),0),
            np.where(vol_daily>0,mb/np.where(vol_daily>0,vol_daily,1),0),
            np.where(vol_daily>0,ms/np.where(vol_daily>0,vol_daily,1),0),
            np.where(vol_daily>0,(mb-ms)/np.where(vol_daily>0,vol_daily,1),0),
            np.where(vol_daily>0,np.nan_to_num(net_mf_vol)/np.where(vol_daily>0,vol_daily,1),0)]).astype(np.float32)
        close_arr=data[:mL,3]; sr1=np.full(mL,np.nan,np.float32); sr1[1:]=close_arr[1:]/close_arr[:-1]-1
        rel_feat=np.column_stack([np.nan_to_num(sr1-cyb_ret[:mL]),np.nan_to_num(sr1-hs_ret[:mL])]).astype(np.float32)
        full_feat=np.nan_to_num(np.concatenate([f_all[:mL],metric_feat[:mL],mflow_feat[:mL],rel_feat[:mL],mkt_state[:mL]],axis=1),nan=0,posinf=10,neginf=-10)
        if has_p_ext:
            pe_ext = ext_cls.predict(factors[:mL, :N_COLS_FOR_EXTREME]).astype(np.float32)
            full_feat = np.column_stack([full_feat, pe_ext])
        vt=[t for t in range(60,mL-1) if not (np.isnan(close_arr[t]) or np.isnan(close_arr[t+1]) or close_arr[t]==0)]
        if not vt: continue
        Xi=full_feat[vt]; yi=np.array([close_arr[t+1]/close_arr[t]-1 for t in vt],dtype=np.float32)
        lgb_xi = factors[vt, :229]
        preds_per_stock[si]=(Xi,yi,vt,lgb_xi)
    print(f"  Factors done in {time.time()-t0:.0f}s", flush=True)
    return preds_per_stock, codes, all_markets, trade_dates


def run_backtest(args):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    print("Building dataset...", flush=True)
    preds_per_stock, codes, all_markets, raw_dates = build_full_dataset(args.data_dir)
    T_raw=len(raw_dates); T_out=T_raw-60
    test_start_raw=int(T_raw*0.80)
    t_test_start_out=test_start_raw-60
    print(f"Test period: {raw_dates[test_start_raw]} ~ {raw_dates[-1]} ({T_raw-test_start_raw} days)", flush=True)

    market_groups={}
    for si in preds_per_stock: market_groups.setdefault(all_markets[si],[]).append(si)

    model_dir=Path(__file__).parent; N=len(codes)
    all_preds=np.full((N,T_out),np.nan,dtype=np.float32); all_y=np.full((N,T_out),np.nan,dtype=np.float32)

    for mkt,si_list in market_groups.items():
        print(f"  Predicting {mkt}: {len(si_list)} stocks...", flush=True)
        mp=model_dir/f"rnn_gat2_best_{mkt}.pt"
        if not mp.exists(): mp=model_dir/"rnn_gat2_best.pt"
        ckpt=torch.load(str(mp),map_location=device,weights_only=False)
        model=StockMLP(ckpt["n_feat"]).to(device)
        model.load_state_dict(ckpt["state_dict"]); model.eval()
        for si in si_list:
            Xi,yi,vt,lgb_xi=preds_per_stock[si]
            vt_arr=np.array(vt,dtype=np.int32)
            mask_test=vt_arr>=test_start_raw
            tp=np.where(mask_test)[0]
            if len(tp)<5: continue
            Xt=Xi[tp]; yt=yi[tp]
            ds=np.full(len(Xt),si%30,dtype=np.int64)
            mn=Xt.mean(axis=0,keepdims=True); sd=Xt.std(axis=0,keepdims=True)+1e-8
            Xn=(Xt-mn)/sd
            with torch.no_grad():
                preds=model(torch.from_numpy(Xn).to(device),torch.from_numpy(ds).to(device)).cpu().numpy()
            for j,pos in enumerate(tp):
                tt=int(vt_arr[pos])-60
                if 0<=tt<T_out: all_preds[si,tt]=preds[j]; all_y[si,tt]=yt[j]

    lgb_path = model_dir / "model_lgb_reg.txt"
    has_lgb = lgb_path.exists()
    if has_lgb:
        print("  Blending with LGB regression model...", flush=True)
        lgb_model = lgb.Booster(model_file=str(lgb_path))
        alpha_map = {"主板": args.alpha_nn, "创业板": args.alpha_lgb, "科创板": args.alpha_lgb}
        for mkt, si_list in market_groups.items():
            alpha = alpha_map.get(mkt, 0.5)
            for si in si_list:
                if si not in preds_per_stock: continue
                Xi, yi, vt, lgb_xi = preds_per_stock[si]
                vt_arr = np.array(vt, dtype=np.int32)
                mask_test = vt_arr >= test_start_raw
                tp = np.where(mask_test)[0]
                if len(tp) < 5: continue
                X_lgb = np.nan_to_num(lgb_xi[tp], nan=0.0, posinf=10.0, neginf=-10.0)
                lgb_preds = lgb_model.predict(X_lgb).astype(np.float32)
                for j, pos in enumerate(tp):
                    tt = int(vt_arr[pos]) - 60
                    if 0 <= tt < T_out and not np.isnan(all_preds[si, tt]):
                        all_preds[si, tt] = (1 - alpha) * all_preds[si, tt] + alpha * lgb_preds[j]

        print("  Applying output z-score per market/day...", flush=True)
        for t in range(t_test_start_out, T_out - 1):
            for mkt, si_list in market_groups.items():
                si_valid = [si for si in si_list if not np.isnan(all_preds[si, t])]
                if len(si_valid) < 3: continue
                vals = all_preds[si_valid, t]
                mu, std = vals.mean(), vals.std() + 1e-8
                all_preds[si_valid, t] = (vals - mu) / std

    print("Daily IC...", flush=True)
    daily_ics, daily_dirs = [], []
    for t in range(t_test_start_out,T_out-1):
        p_day=all_preds[:,t]; r_day=all_y[:,t]
        keep=~np.isnan(p_day)&~np.isnan(r_day)&~np.isinf(r_day)
        if keep.sum()>=5:
            daily_ics.append(compute_rank_ic(p_day[keep],r_day[keep]))
            dir_acc=(np.sign(p_day[keep])==np.sign(r_day[keep])).mean() if (r_day[keep]!=0).sum()>2 else float('nan')
            daily_dirs.append(dir_acc)
    daily_ics=np.array([x for x in daily_ics if not np.isnan(x)])
    daily_dirs=np.array([x for x in daily_dirs if not np.isnan(x)])
    icir=daily_ics.mean()/(daily_ics.std(ddof=1)+1e-10) if len(daily_ics)>5 else 0

    print("\n"+"="*60); print("5.1 BASIC EVALUATION METRICS (Test Set)"); print("="*60)
    print(f"  IC Mean:              {daily_ics.mean():.4f}")
    print(f"  IC Std:               {daily_ics.std(ddof=1):.4f}")
    print(f"  ICIR:                 {icir:.4f}")
    print(f"  IC > 0 Ratio:         {(daily_ics>0).mean()*100:.1f}%")
    print(f"  Directional Accuracy: {daily_dirs.mean():.4f}")
    print(f"  Valid IC Days:        {len(daily_ics)}"); print("="*60)

    print("\nSimulating trading...", flush=True)
    holdings=set(); capital=1.0; daily_values=[1.0]; daily_returns=[]
    TC=0.0015  # 0.15% 交易成本（印花税+佣金+滑点）
    for t in range(t_test_start_out,T_out-1):
        valid_stocks=[si for si in range(N) if not np.isnan(all_preds[si,t])]
        if len(valid_stocks)<args.n_hold:
            daily_values.append(daily_values[-1]); daily_returns.append(0.0); continue
        scored=sorted(valid_stocks,key=lambda si:all_preds[si,t],reverse=True)
        if len(holdings)==0:
            holdings=set(scored[:args.n_hold])
            capital*=1-TC*args.n_hold
            daily_values.append(capital); daily_returns.append(0.0); continue
        ret_now={}
        for si in holdings:
            r=all_y[si,t-1]
            if not np.isnan(r): ret_now[si]=r
        if len(ret_now)==0:
            daily_values.append(daily_values[-1]); daily_returns.append(0.0); holdings=set(); continue
        n_hold_temp=len(ret_now); w=capital/n_hold_temp
        new_capital=sum(w*(1+ret_now[si]) for si in ret_now)
        ret_val=new_capital/daily_values[-1]-1
        if len(daily_returns) <= 5:
            print(f"  DEBUG day t={t} ({len(daily_returns)-1}): n_hold={n_hold_temp}, daily_ret={ret_val*100:.2f}%, stock_rets=[{', '.join(f'{ret_now[si]*100:.1f}%' for si in list(ret_now.keys())[:5])}]", flush=True)
        daily_values.append(new_capital); daily_returns.append(ret_val)
        capital=new_capital
        hold_scored=[(si,all_preds[si,t]) for si in ret_now]
        hold_scored.sort(key=lambda x:x[1]); n_sell=min(args.k_trade,len(hold_scored)-1)
        sell_set=set(s for s,_ in hold_scored[:n_sell])
        keep_set=set(s for s,_ in hold_scored[n_sell:])
        keep_capital=sum(w*(1+ret_now[si]) for si in keep_set)
        sell_capital=sum(w*(1+ret_now[si]) for si in sell_set)
        buy_candidates=[si for si in scored if si not in keep_set and si not in sell_set][:n_sell]
        n_buy=len(buy_candidates)
        cash_after_sell=sell_capital*(1-TC) if n_sell>0 else 0
        if n_buy>0:
            buy_cost=cash_after_sell*(1-TC)
            keep_capital+=buy_cost
        capital=keep_capital
        if capital<=0: capital=1.0
        holdings=keep_set|set(buy_candidates)
        if (t-t_test_start_out+1)%100==0:
            print(f"  Day {t-t_test_start_out+1}/{T_out-t_test_start_out} | Value={capital:.4f} | Daily ret={ret_val*100:.2f}%", flush=True)

    arr=np.array(daily_returns); arr=arr[~np.isnan(arr)]
    if len(arr)>5:
        total_ret=np.prod(1+arr)-1; ann_ret=(1+total_ret)**(252/len(arr))-1
        sr=arr.mean()/arr.std(ddof=1)*np.sqrt(252) if arr.std(ddof=1)>1e-10 else 0.0
        cum=np.cumprod(1+arr); dd=(cum-np.maximum.accumulate(cum))/np.maximum.accumulate(cum); maxdd=dd.min()
    else:
        total_ret=ann_ret=sr=maxdd=0.0

    print("\n"+"="*60); print("5.2 BACKTEST TRADING RESULTS"); print("="*60)
    print(f"  Total Return:     {total_ret*100:.2f}%")
    print(f"  Annual Return:    {ann_ret*100:.2f}%")
    print(f"  Sharpe Ratio:     {sr:.4f}")
    print(f"  Max Drawdown:     {maxdd*100:.2f}%")
    print(f"  Daily Ret Mean:   {arr.mean()*100:.4f}%")
    print(f"  Daily Ret Std:    {arr.std(ddof=1)*100:.4f}%")

    if (Path(args.data_dir)/"market"/"000300.SH.csv").exists():
        df=pd.read_csv(Path(args.data_dir)/"market"/"000300.SH.csv",parse_dates=["trade_date"])
        df["cal_date"]=df["trade_date"].dt.strftime("%Y%m%d")
        imap=dict(zip(df["cal_date"],df["close"].values))
        test_dates=[raw_dates[t] for t in range(test_start_raw,T_raw-1)]
        idx_rets=[]
        for i in range(1,len(test_dates)):
            c0=imap.get(test_dates[i-1]); c1=imap.get(test_dates[i])
            idx_rets.append(c1/c0-1 if c0 and c1 and c0>0 else 0)
        idx_arr=np.array(idx_rets)
        idx_tr=np.prod(1+idx_arr)-1; idx_ar=(1+idx_tr)**(252/len(idx_arr))-1
        idx_sr=idx_arr.mean()/idx_arr.std(ddof=1)*np.sqrt(252) if idx_arr.std(ddof=1)>1e-10 else 0
        idx_cum=np.cumprod(1+idx_arr); idx_dd=(idx_cum-np.maximum.accumulate(idx_cum))/np.maximum.accumulate(idx_cum)
        print(f"\n  --- 沪深300 ---")
        print(f"  Total Return:     {idx_tr*100:.2f}%")
        print(f"  Annual Return:    {idx_ar*100:.2f}%")
        print(f"  Sharpe Ratio:     {idx_sr:.4f}")
        print(f"  Max Drawdown:     {idx_dd.min()*100:.2f}%")
        print(f"  Alpha:            {(ann_ret-idx_ar)*100:.2f}%")
    print("="*60)


def main():
    p=argparse.ArgumentParser(); p.add_argument("--data_dir",type=str,default="../A股数据")
    p.add_argument("--n_hold",type=int,default=20); p.add_argument("--k_trade",type=int,default=3)
    p.add_argument("--alpha_nn", type=float, default=0.0, help="alpha for 主板 (0=纯MLP, 1=纯LGB)")
    p.add_argument("--alpha_lgb", type=float, default=1.0, help="alpha for 创业板/科创板")
    run_backtest(p.parse_args())

if __name__=="__main__": main()
