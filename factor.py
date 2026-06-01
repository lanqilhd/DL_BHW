import numpy as np
import pandas as pd
try:
    import bottleneck as bn
    _USE_BN = True
except ImportError:
    _USE_BN = False


def generate_factors(dataset_name: str, data: np.ndarray) -> np.ndarray:
    """
    生成特征因子

    参数:
        dataset_name: 数据集名称
        data: shape (T, 5), 列顺序 [open, high, low, close, volume]

    返回:
        factors: shape (T, 263), float32
          cols 0-228  : 原始 229 特征（与旧版完全一致，极端模型兼容）
          cols 229-234: 6 特征（ret2/ret4/lag2 autocorr×2/lag3 autocorr×2）
          cols 235-241: 7 特征（ret3 + rolling_rank_pct×6）
          cols 242-247: 6 特征（efficiency_ratio×3 + rolling_sharpe×3）
          cols 248-252: 5 特征（vol_autocorr×2 + amihud×2 + pv_resid）
          cols 253-258: 6 特征（ret60/ret120 rank + Williams%R×2 + ER60/ER120）
          cols 259-262: 4 合规旗标（suspended/jump/vol_extreme/price_gap）
    """
    # ── 内联辅助函数 ────────────────────────────────────────────────────────────
    def _shift(arr, n):
        result = np.empty_like(arr)
        if n > 0:
            result[:n] = np.nan
            result[n:] = arr[:-n]
        elif n < 0:
            result[n:] = np.nan
            result[:n] = arr[-n:]
        else:
            result = arr.copy()
        return result

    def _returns(price, period=1):
        s = _shift(price, period)
        return (price - s) / np.where(s == 0, np.nan, s)

    def _momentum(price, window):
        return price / _shift(price, window) - 1

    def _roc(price, window):
        s = _shift(price, window)
        return (price - s) / np.where(s == 0, np.nan, s)

    def _s(arr):
        return pd.Series(arr)

    def _rmean(arr, w):
        if _USE_BN:
            return bn.move_mean(arr, window=w, min_count=w).astype(np.float32)
        return _s(arr).rolling(w, min_periods=w).mean().to_numpy()

    def _rstd(arr, w):
        if _USE_BN:
            return bn.move_std(arr, window=w, min_count=w, ddof=0).astype(np.float32)
        return _s(arr).rolling(w, min_periods=w).std(ddof=0).to_numpy()

    def _rmax(arr, w):
        if _USE_BN:
            return bn.move_max(arr, window=w, min_count=w).astype(np.float32)
        return _s(arr).rolling(w, min_periods=w).max().to_numpy()

    def _rmin(arr, w):
        if _USE_BN:
            return bn.move_min(arr, window=w, min_count=w).astype(np.float32)
        return _s(arr).rolling(w, min_periods=w).min().to_numpy()

    def _rcorr(a, b, w):
        return _s(a).rolling(w, min_periods=w).corr(_s(b)).to_numpy()

    def _rskew(arr, w):
        return _s(arr).rolling(w, min_periods=w).skew().to_numpy()

    def _rkurt(arr, w):
        return _s(arr).rolling(w, min_periods=w).kurt().to_numpy()

    def _rquant(arr, w, q):
        return _s(arr).rolling(w, min_periods=w).quantile(q).to_numpy()

    def _rank_pct(arr, w):
        return _s(arr).rolling(w, min_periods=max(1, w // 2)).rank(pct=True).to_numpy().astype(np.float32)

    def _rsi(price, w):
        delta = np.diff(price, prepend=np.nan)
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        nm = np.isnan(delta)
        gain[nm] = np.nan
        loss[nm] = np.nan
        rs = _rmean(gain, w) / np.where(_rmean(loss, w) == 0, np.nan, _rmean(loss, w))
        return 100 - (100 / (1 + rs))

    def _bb(price, w, k):
        mid = _rmean(price, w)
        std = _rstd(price, w)
        return mid + k * std, mid, mid - k * std

    def _ema(price, span):
        return _s(price).ewm(span=span, adjust=False).mean().to_numpy()

    def _macd(price, fast=12, slow=26, sig=9):
        line = _ema(price, fast) - _ema(price, slow)
        sline = _ema(line, sig)
        return line, sline, line - sline

    def _trend_str(price, w):
        sv = _s(price)
        x = pd.Series(np.arange(len(price), dtype=float))
        slope = sv.rolling(w, min_periods=w).cov(x) / x.rolling(w, min_periods=w).var()
        return (slope / sv.rolling(w, min_periods=w).mean().replace(0, np.nan)).to_numpy()

    def _vwap(high, low, close, volume, w):
        tp = (high + low + close) / 3
        sv = _s(tp * volume).rolling(w, min_periods=w).sum().to_numpy()
        vv = _s(volume).rolling(w, min_periods=w).sum().to_numpy()
        return sv / np.where(vv == 0, np.nan, vv)

    def _cumret(price, w):
        s = _shift(price, w)
        return (price - s) / np.where(s == 0, np.nan, s)

    # ── 跨资产静态特征加载 ───────────────────────────────────────────────────────
    _cs = None
    from pathlib import Path
    for _p in [
        Path(__file__).parent / "cross_asset_static.npy",
        Path(__file__).parent / "models" / "cross_asset_static.npy",
        Path("/workspace/submission") / "cross_asset_static.npy",
    ]:
        if _p.exists():
            try:
                _cs = np.load(str(_p), allow_pickle=True).item().get(dataset_name)
                break
            except Exception:
                pass

    N_COLS_FOR_EXTREME = 229
    N_COLS = 263

    T = data.shape[0]
    open_ = data[:, 0]
    high  = data[:, 1]
    low   = data[:, 2]
    close = data[:, 3]
    volume = data[:, 4]

    factors = np.empty((T, N_COLS), dtype=np.float32)
    c = 0

    def _w(arr):
        nonlocal c
        factors[:, c] = arr
        c += 1

    # 1. 基础价格特征
    for p in [1, 3, 5, 10, 20, 60, 120, 240]:
        r = _returns(close, p)
        if p == 5:
            _ret5_ref = r
        _w(r)

    _w((close - open_) / np.where(open_ == 0, np.nan, open_))
    _w((high - low) / np.where(low == 0, np.nan, low))
    hl = np.where(high - low == 0, np.nan, high - low)
    _w((high - np.maximum(open_, close)) / hl)
    _w((np.minimum(open_, close) - low) / hl)

    # 2. 动量特征
    for w in [5, 10, 20, 60, 120, 240, 480, 960]:
        m = _momentum(close, w)
        if w == 20:
            _momentum20_ref = m
        _w(m)
        _w(_roc(close, w))

    # 3. 波动率特征
    ret1 = _returns(close, 1)
    _vol_cache = {}
    for w in [5, 10, 20, 60, 120, 240, 480, 960]:
        rs = _rstd(ret1, w)
        _vol_cache[w] = rs
        if w == 20:
            _vol20_ref = rs
        rm = _rmean(np.abs(ret1), w)
        _w(rs)
        _w(rs / np.where(rm == 0, np.nan, rm))

    tr = np.maximum(high - low, np.abs(high - _shift(close, 1)))
    tr = np.maximum(tr, np.abs(low - _shift(close, 1)))
    for w in [5, 10, 20, 60, 120, 240, 480, 960]:
        _w(_rmean(tr, w))

    # 4. 成交量特征
    _w(np.log1p(volume))
    _w(_returns(volume, 1))
    for w in [5, 10, 20, 60, 120, 240, 480]:
        rm_vol = _rmean(volume, w)
        vol_ratio = volume / np.where(rm_vol == 0, np.nan, rm_vol)
        if w == 20:
            _volratio20_ref = vol_ratio
        _w(rm_vol)
        _w(vol_ratio)
        _w(_rstd(volume, w))

    for w in [5, 10, 20, 60]:
        _w(_rcorr(ret1, volume, w))

    # 5. 移动平均特征
    for w in [5, 10, 20, 60, 120, 240, 480, 960]:
        ma = _rmean(close, w)
        _w((close - ma) / np.where(ma == 0, np.nan, ma))

    ma5   = _rmean(close, 5)
    ma10  = _rmean(close, 10)
    ma20  = _rmean(close, 20)
    ma60  = _rmean(close, 60)
    ma120 = _rmean(close, 120)
    ma240 = _rmean(close, 240)
    ma480 = _rmean(close, 480)
    ma960 = _rmean(close, 960)
    _w((ma5   - ma10)  / np.where(ma10  == 0, np.nan, ma10))
    _w((ma5   - ma20)  / np.where(ma20  == 0, np.nan, ma20))
    _w((ma10  - ma20)  / np.where(ma20  == 0, np.nan, ma20))
    _w((ma20  - ma60)  / np.where(ma60  == 0, np.nan, ma60))
    _w((ma60  - ma120) / np.where(ma120 == 0, np.nan, ma120))
    _w((ma120 - ma240) / np.where(ma240 == 0, np.nan, ma240))
    _w((ma240 - ma480) / np.where(ma480 == 0, np.nan, ma480))
    _w((ma480 - ma960) / np.where(ma960 == 0, np.nan, ma960))

    # 6. RSI
    for w in [6, 12, 24, 48, 96, 192, 384]:
        r = _rsi(close, w)
        if w == 24:
            _rsi24_ref = r
        _w(r)

    # 7. 布林带
    for w in [10, 20]:
        bb_upper, bb_middle, bb_lower = _bb(close, w, 2.0)
        bw = np.where(bb_upper - bb_lower == 0, np.nan, bb_upper - bb_lower)
        _w((close - bb_middle) / bw)
        _w((bb_upper - bb_lower) / np.where(bb_middle == 0, np.nan, bb_middle))

    # 8. MACD
    macd_line, signal_line, macd_hist = _macd(close)
    _w(macd_line); _w(signal_line); _w(macd_hist)

    # 9. 高低点特征
    for w in [5, 10, 20, 60, 120, 240, 480, 960]:
        rmax_h = _rmax(high, w)
        rmin_l = _rmin(low, w)
        _w((high - rmax_h) / np.where(rmax_h == 0, np.nan, rmax_h))
        _w((low  - rmin_l) / np.where(rmin_l == 0, np.nan, rmin_l))

    # 10. 偏度和峰度
    for w in [20, 60, 120, 240, 480]:
        _w(_rskew(ret1, w))
        _w(_rkurt(ret1, w))

    # 11. 分位数特征
    for w in [20, 60]:
        _w(_rquant(close, w, 0.25))
        _w(_rquant(close, w, 0.75))

    # 12. 趋势强度
    for w in [10, 20, 60]:
        _w(_trend_str(close, w))

    # 13. 价格加速度
    _w(_returns(ret1, 1))
    _w(_returns(ret1, 5))

    # 14. VWAP
    for w in [5, 10, 20, 60, 120, 480]:
        _w(_vwap(high, low, close, volume, w))

    # 15. 时间特征
    minute_of_day = (np.arange(T) % 1440) / 1440.0
    _w(np.sin(2 * np.pi * minute_of_day))
    _w(np.cos(2 * np.pi * minute_of_day))

    # 16. 极端值特征
    for w in [20, 60, 120, 240]:
        _w(_rmax(ret1, w))
        _w(_rmin(ret1, w))

    # 17. 价格范围特征
    _w((close - low) / np.where(high - low == 0, np.nan, high - low))
    _w((high  - open_) / np.where(open_ == 0, np.nan, open_))
    _w((open_ - low)   / np.where(low   == 0, np.nan, low))

    # 18. 滞后特征
    for lag in [1, 2, 3, 5, 10]:
        _w(_shift(ret1, lag))

    # 19. 累积收益
    for w in [10, 20, 60, 120, 240, 480, 960]:
        _w(_cumret(close, w))

    # 20. 波动率偏度
    for w in [20, 60, 120]:
        _w(_rskew(_rstd(ret1, w), w))

    # 21. 扩展滞后特征
    for _f in [_ret5_ref, _momentum20_ref, _vol20_ref, _volratio20_ref, _rsi24_ref]:
        _w(_shift(_f, 1))
        _w(_shift(_f, 2))

    # 22. 市场状态代理特征
    _w(_rmean(ret1, 20))
    _w(_rmean(np.abs(ret1), 20))

    # 23. 自相关特征
    abs_ret1  = np.abs(ret1)
    ret1_lag1 = _shift(ret1, 1)
    ret1_lag5 = _shift(ret1, 5)
    abs_lag1  = _shift(abs_ret1, 1)
    for w in [20, 60, 120, 240, 480]:
        _w(_rcorr(ret1, ret1_lag1, w))
    for w in [60, 120, 240]:
        _w(_rcorr(ret1, ret1_lag5, w))
    for w in [20, 60, 120]:
        _w(_rcorr(abs_ret1, abs_lag1, w))

    # 24. 有向成交量流
    sign_ret = np.sign(ret1).astype(np.float32)
    dir_vol  = sign_ret * volume
    for w in [20, 60, 120, 240]:
        sum_dv = _s(dir_vol).rolling(w, min_periods=w).sum().to_numpy().astype(np.float32)
        sum_v  = _s(volume).rolling(w, min_periods=w).sum().to_numpy().astype(np.float32)
        _w(sum_dv / np.where(sum_v == 0, np.nan, sum_v))

    # 25. Amihud 非流动性
    amihud = abs_ret1 / np.where(volume == 0, np.nan, volume)
    for w in [20, 60, 120, 240]:
        _w(_rmean(amihud, w))

    # 26. 波动率状态比
    _w(_vol_cache[5]  / np.where(_vol_cache[60]  == 0, np.nan, _vol_cache[60]))
    _w(_vol_cache[5]  / np.where(_vol_cache[240] == 0, np.nan, _vol_cache[240]))
    _w(_vol_cache[20] / np.where(_vol_cache[120] == 0, np.nan, _vol_cache[120]))
    _w(_vol_cache[20] / np.where(_vol_cache[240] == 0, np.nan, _vol_cache[240]))

    # 27. 跳跃强度
    jump_ind = np.where(np.isfinite(_vol_cache[20]),
                        (abs_ret1 > 2.0 * _vol_cache[20]).astype(np.float32), np.nan)
    for w in [20, 60]:
        _w(_rmean(jump_ind, w))

    # 28. 收盘买压
    close_pos_arr = (close - low) / np.where(high - low == 0, np.nan, high - low)
    for w in [20, 60, 120]:
        _w(_rmean(close_pos_arr, w))

    # 29. 成交量历史极端强度
    _w(volume / np.where(_rmax(volume, 60)  == 0, np.nan, _rmax(volume, 60)))
    _w(volume / np.where(_rmax(volume, 240) == 0, np.nan, _rmax(volume, 240)))

    # 30. 极端行情专属特征
    _vol20_safe = np.where(_vol20_ref == 0, np.nan, _vol20_ref)
    _w(ret1 / _vol20_safe)
    _w(_ret5_ref / _vol20_safe)
    _w(_vol_cache[5] / _vol20_safe)
    _w(_rmax(np.abs(ret1), 5))

    # 31. 跨资产静态特征
    for _v in (_cs if _cs is not None else [np.nan] * 4):
        _w(np.full(T, float(_v), dtype=np.float32))

    # dataset_id
    dataset_idx = int(dataset_name.replace("dataset", "")) if dataset_name.startswith("dataset") else 0
    _w(np.full(T, dataset_idx, dtype=np.float32))

    assert c == N_COLS_FOR_EXTREME, f"旧特征列数不符: 写入 {c}，预期 {N_COLS_FOR_EXTREME}"

    # ── Section 37: col 229-234 ──────────────────────────────────────────────
    ret1_lag2 = _shift(ret1, 2)
    ret1_lag3 = _shift(ret1, 3)
    _w(_returns(close, 2))
    _w(_returns(close, 4))
    _w(_rcorr(ret1, ret1_lag2, 20))
    _w(_rcorr(ret1, ret1_lag2, 60))
    _w(_rcorr(ret1, ret1_lag3, 20))
    _w(_rcorr(ret1, ret1_lag3, 60))

    # ── Section 38: col 235-241 ──────────────────────────────────────────────
    past_ret5 = _returns(close, 5)
    _w(_returns(close, 3))
    _w(_rank_pct(ret1,           100))
    _w(_rank_pct(ret1,           500))
    _w(_rank_pct(past_ret5,      100))
    _w(_rank_pct(past_ret5,      500))
    _w(_rank_pct(np.abs(ret1),   100))
    _w(_rank_pct(np.abs(ret1),   500))

    # ── Section 39: col 242-247 ──────────────────────────────────────────────
    for _er_w in [5, 10, 20]:
        _er_den = _rmean(np.abs(ret1), _er_w) * _er_w
        _w(np.abs(_returns(close, _er_w)) / np.where(_er_den == 0, np.nan, _er_den))
    for _sh_w in [10, 20, 60]:
        _sh_std = _rstd(ret1, _sh_w)
        _w(_rmean(ret1, _sh_w) / np.where(_sh_std == 0, np.nan, _sh_std))

    # ── Section 40: col 248-252 ──────────────────────────────────────────────
    _w(_rcorr(volume, _shift(volume, 5),  20).astype(np.float32))
    _w(_rcorr(volume, _shift(volume, 20), 60).astype(np.float32))

    _vol_mean   = np.nanmean(volume)
    _vol_norm_a = volume / (_vol_mean if _vol_mean > 0 else 1.0)
    _amihud_raw = (np.abs(ret1).astype(np.float64)
                   / (_vol_norm_a.astype(np.float64) + 1e-10)).astype(np.float32)
    _w(_rmean(_amihud_raw, 5))
    _w(_rmean(_amihud_raw, 20))

    _sv = pd.Series(_vol_norm_a)
    _sr = pd.Series(ret1.astype(np.float64))
    _rcov  = _sr.rolling(20, min_periods=5).cov(_sv).to_numpy()
    _rvar  = _sv.rolling(20, min_periods=5).var().clip(lower=1e-10).to_numpy()
    _resid = ret1.astype(np.float64) - (_rcov / _rvar) * _vol_norm_a
    _w(pd.Series(_resid).rolling(20, min_periods=5).std().to_numpy().astype(np.float32))

    # ── Section 41: col 253-258 ──────────────────────────────────────────────
    _ret60_arr  = _returns(close, 60)
    _ret120_arr = _returns(close, 120)
    _w(_rank_pct(_ret60_arr,  500))
    _w(_rank_pct(_ret120_arr, 500))
    _rmin60  = _rmin(close, 60);  _rmax60  = _rmax(close, 60)
    _w((close - _rmin60)  / np.where(_rmax60  - _rmin60  == 0, np.nan, _rmax60  - _rmin60))
    _rmin240 = _rmin(close, 240); _rmax240 = _rmax(close, 240)
    _w((close - _rmin240) / np.where(_rmax240 - _rmin240 == 0, np.nan, _rmax240 - _rmin240))
    _er_den60  = _rmean(np.abs(ret1), 60)  * 60
    _er_den120 = _rmean(np.abs(ret1), 120) * 120
    _w(np.abs(_ret60_arr)  / np.where(_er_den60  == 0, np.nan, _er_den60))
    _w(np.abs(_ret120_arr) / np.where(_er_den120 == 0, np.nan, _er_den120))

    # ── Section 42: col 259-262（合规旗标，不参与归一化）───────────────────────
    price_unchanged = (np.diff(close, prepend=close[0]) == 0).astype(np.float32)
    susp_run = _s(price_unchanged * (volume == 0).astype(np.float32)).rolling(3, min_periods=3).sum().to_numpy().astype(np.float32)
    _w((susp_run >= 3.0).astype(np.float32))

    jump_thr = 8.0 * _vol_cache[20]
    _w(np.where(np.isfinite(jump_thr), (np.abs(ret1) > jump_thr).astype(np.float32), 0.0).astype(np.float32))

    _rm_vol60 = _rmean(volume, 60)
    _w(np.where(_rm_vol60 > 0, (volume > 10.0 * _rm_vol60).astype(np.float32), 0.0).astype(np.float32))

    prev_close = _shift(close, 1)
    gap_pct = (open_ - prev_close) / np.where(prev_close == 0, np.nan, prev_close)
    gap_std = _rstd(gap_pct, 60)
    _w(np.where(np.isfinite(gap_std) & (gap_std > 0),
                (np.abs(gap_pct) > 5.0 * gap_std).astype(np.float32), 0.0).astype(np.float32))

    assert c == N_COLS, f"列数不符: 写入 {c}，预期 {N_COLS}"

    # 波动率归一化（跳过 dataset_id 和 4 个旗标列）
    _norm_mask = np.ones(N_COLS, dtype=bool)
    _norm_mask[228] = False
    _norm_mask[259] = False
    _norm_mask[260] = False
    _norm_mask[261] = False
    _norm_mask[262] = False
    if _USE_BN:
        _stds = bn.move_std(factors[:, _norm_mask], window=20, min_count=5, axis=0).astype(np.float32)
    else:
        _stds = pd.DataFrame(factors[:, _norm_mask]).rolling(20, min_periods=5).std().values.astype(np.float32)
    _stds = np.where(_stds < 1e-8, np.nan, _stds)
    factors[:, _norm_mask] = np.clip(factors[:, _norm_mask] / _stds, -10.0, 10.0)

    return np.where(np.isfinite(factors), factors, np.nan).astype(np.float32)
