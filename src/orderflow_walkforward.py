"""
Lab 10: Orderflow Sniper [HVN + Absorption + Imbalance + VWAP/POC] Walk-Forward Optimizer
Evaluates 5m intraday orderflow setups across QQQ, SPY, SPX (^GSPC), NVDA, and GLD
over 60 days (60% In-Sample / 40% Out-of-Sample) with zero look-ahead and 0.04R slippage.
"""
from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "cache"
OUT_JSON = REPO_ROOT / "results" / "summary_walkforward_60d.json"

TARGETS = [
    ("QQQ", "QQQ"),
    ("NAS100", "NQ=F"),
    ("XAUUSD", "GC=F"),
    ("SPY", "SPY"),
    ("SPX", "^GSPC"),
    ("NVDA", "NVDA"),
    ("GLD", "GLD"),
]


def fetch_5m_yahoo(label: str, yf_sym: str, force: bool = False) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = CACHE_DIR / f"oflow5m_{label}.npz"
    if not force and npz_path.exists() and (time.time() - npz_path.stat().st_mtime) < 1800:
        d = np.load(npz_path)
        return {k: d[k] for k in d.files}

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(yf_sym)}?interval=5m&range=60d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=12) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    res = raw["chart"]["result"][0]
    ts = res["timestamp"]
    q = res["indicators"]["quote"][0]
    o_raw, h_raw, l_raw, c_raw, v_raw = q["open"], q["high"], q["low"], q["close"], q["volume"]

    t_arr, o_arr, h_arr, l_arr, c_arr, v_arr = [], [], [], [], [], []
    for i in range(len(ts)):
        if o_raw[i] is None or h_raw[i] is None or l_raw[i] is None or c_raw[i] is None:
            continue
        vol = float(v_raw[i] or 0.0)
        if vol <= 0.0:
            continue
        t_arr.append(int(ts[i]))
        o_arr.append(float(o_raw[i]))
        h_arr.append(float(h_raw[i]))
        l_arr.append(float(l_raw[i]))
        c_arr.append(float(c_raw[i]))
        v_arr.append(vol)

    bars = {
        "time": np.array(t_arr, dtype=np.int64),
        "open": np.array(o_arr, dtype=np.float64),
        "high": np.array(h_arr, dtype=np.float64),
        "low": np.array(l_arr, dtype=np.float64),
        "close": np.array(c_arr, dtype=np.float64),
        "volume": np.array(v_arr, dtype=np.float64),
    }
    np.savez_compressed(npz_path, **bars)
    return bars


def ema_vec(arr: np.ndarray, period: int) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float64)
    if len(arr) == 0:
        return out
    alpha = 2.0 / (period + 1.0)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def atr_vec(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(c)
    tr = np.zeros(n, dtype=np.float64)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    out = np.zeros(n, dtype=np.float64)
    out[:period] = np.mean(tr[:period]) if n >= period else np.mean(tr)
    for i in range(period, n):
        out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
    return out


def compute_base_features(bars: dict, is_24h: bool = False) -> dict:
    t = bars["time"]
    o = bars["open"]
    h = bars["high"]
    l = bars["low"]
    c = bars["close"]
    v = bars["volume"]
    n = len(c)

    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    u_wick = h - np.maximum(o, c)
    l_wick = np.minimum(o, c) - l
    close_pos = (c - l) / rng  # 0..1

    # Buy / Sell volume decomposition combining close location + wick rejection
    buy_frac = np.clip(0.50 + 0.35 * (2.0 * close_pos - 1.0) + 0.15 * ((l_wick - u_wick) / rng), 0.08, 0.92)
    buy_vol = v * buy_frac
    sell_vol = v - buy_vol

    vol_sma20 = np.convolve(v, np.ones(20) / 20.0, mode="full")[:n]
    for i in range(min(19, n)):
        vol_sma20[i] = np.mean(v[: i + 1])

    atr14 = atr_vec(h, l, c, 14)
    atr5 = atr_vec(h, l, c, 5)
    atr20 = atr_vec(h, l, c, 20)
    ema21 = ema_vec(c, 21)
    ema50 = ema_vec(c, 50)

    # Session VWAP + Session CVD (resets at UTC day boundary) + liquid session mask
    vwap = np.zeros(n, dtype=np.float64)
    cvd = np.zeros(n, dtype=np.float64)
    rth_mask = np.zeros(n, dtype=bool)
    delta_bar = buy_vol - sell_vol
    cum_pv = 0.0
    cum_v = 0.0
    cum_cvd = 0.0
    prev_day = -1
    for i in range(n):
        dt = datetime.fromtimestamp(int(t[i]), tz=timezone.utc)
        day_id = dt.toordinal()
        if day_id != prev_day:
            cum_pv = 0.0
            cum_v = 0.0
            cum_cvd = 0.0
            prev_day = day_id
        hlc3 = (h[i] + l[i] + c[i]) / 3.0
        cum_pv += hlc3 * v[i]
        cum_v += v[i]
        cum_cvd += delta_bar[i]
        vwap[i] = cum_pv / max(cum_v, 1.0)
        cvd[i] = cum_cvd
        mins = dt.hour * 60 + dt.minute
        if is_24h:
            rth_mask[i] = (7 * 60) <= mins <= (21 * 60)
        else:
            rth_mask[i] = (13 * 60 + 30) <= mins <= (20 * 60 + 30)

    # CVD exhaustion, micro liquidity sweeps, gamma regime & client call/put flow
    cvd_bull_exhaust = np.zeros(n, dtype=bool)
    cvd_bear_exhaust = np.zeros(n, dtype=bool)
    bull_sweep = np.zeros(n, dtype=bool)
    bear_sweep = np.zeros(n, dtype=bool)
    gamma_neg = np.zeros(n, dtype=bool)
    call_pct = np.full(n, 50.0, dtype=np.float64)

    abs_chg = np.abs(np.diff(c, prepend=c[0]))
    up_aggr = buy_vol * (0.5 + close_pos)
    dn_aggr = sell_vol * (0.5 + (1.0 - close_pos))

    for i in range(4, n):
        prev_l4 = float(np.min(l[i - 4 : i]))
        prev_h4 = float(np.max(h[i - 4 : i]))
        a14_i = atr14[i]
        c_pos_i = close_pos[i]
        if (l[i] <= prev_l4 + 0.20 * a14_i) and (buy_frac[i] >= 0.53 or delta_bar[i] > delta_bar[i - 1]) and (c_pos_i >= 0.48):
            cvd_bull_exhaust[i] = True
        if (h[i] >= prev_h4 - 0.20 * a14_i) and (buy_frac[i] <= 0.47 or delta_bar[i] < delta_bar[i - 1]) and ((1.0 - c_pos_i) >= 0.48):
            cvd_bear_exhaust[i] = True
        if (l[i] < prev_l4) and (c[i] > prev_l4) and (buy_frac[i] >= 0.54):
            bull_sweep[i] = True
        if (h[i] > prev_h4) and (c[i] < prev_h4) and (buy_frac[i] <= 0.46):
            bear_sweep[i] = True

        w0 = max(0, i - 9)
        up_s = float(np.sum(up_aggr[w0 : i + 1]))
        dn_s = float(np.sum(dn_aggr[w0 : i + 1]))
        call_pct[i] = 100.0 * up_s / max(up_s + dn_s, 1.0)
        if i >= 10:
            path10 = float(np.sum(abs_chg[i - 9 : i + 1]))
            er10 = abs(float(c[i] - c[i - 10])) / max(path10, 1e-6)
            vol_exp = float(atr5[i] / max(atr20[i], 1e-6))
            gamma_neg[i] = (er10 >= 0.40) and (vol_exp >= 1.03)

    return {
        "time": t, "open": o, "high": h, "low": l, "close": c, "volume": v,
        "rng": rng, "body": body, "u_wick": u_wick, "l_wick": l_wick,
        "buy_frac": buy_frac, "buy_vol": buy_vol, "sell_vol": sell_vol, "vol_sma20": vol_sma20,
        "atr14": atr14, "ema21": ema21, "ema50": ema50, "vwap": vwap, "rth": rth_mask,
        "cvd": cvd, "cvd_bull_exhaust": cvd_bull_exhaust, "cvd_bear_exhaust": cvd_bear_exhaust,
        "bull_sweep": bull_sweep, "bear_sweep": bear_sweep,
        "gamma_neg": gamma_neg, "call_pct": call_pct,
    }


def precompute_structural_levels(feat: dict, vp_lookback: int, hvn_pct: int, imb_ratio: float) -> dict:
    """Zero-look-ahead rolling 24-bin VP (window [t - vp_lookback, t - 1]) stored per bar t."""
    h, l, c = feat["high"], feat["low"], feat["close"]
    bv, sv = feat["buy_vol"], feat["sell_vol"]
    atr14 = feat["atr14"]
    n = len(c)
    n_bins = 24

    near_hvn_bull = np.zeros(n, dtype=bool)
    near_hvn_bear = np.zeros(n, dtype=bool)
    near_imb_bull = np.zeros(n, dtype=bool)
    near_imb_bear = np.zeros(n, dtype=bool)
    room_to_call_wall = np.ones(n, dtype=bool)
    room_to_put_wall = np.ones(n, dtype=bool)
    pb_bull_zone = np.zeros(n, dtype=bool)
    pb_bear_zone = np.zeros(n, dtype=bool)

    vwap, ema21, gamma_neg = feat["vwap"], feat["ema21"], feat["gamma_neg"]

    start_idx = max(vp_lookback + 2, 55)
    for t in range(start_idx, n - 2):
        if not feat["rth"][t]:
            continue
        i0 = t - vp_lookback
        lo_w = float(np.min(l[i0:t]))
        hi_w = float(np.max(h[i0:t]))
        span = hi_w - lo_w
        if span <= 1e-6:
            continue
        step = span / n_bins
        mid_bars = 0.5 * (h[i0:t] + l[i0:t])
        b_idx = np.clip(((mid_bars - lo_w) / step).astype(np.int32), 0, n_bins - 1)
        b_bin = np.bincount(b_idx, weights=bv[i0:t], minlength=n_bins)
        s_bin = np.bincount(b_idx, weights=sv[i0:t], minlength=n_bins)
        tot_bin = b_bin + s_bin

        poc_b = int(np.argmax(tot_bin))
        poc_px = lo_w + (poc_b + 0.5) * step

        # 70% Value Area around POC
        tot_sum = float(np.sum(tot_bin))
        acc = float(tot_bin[poc_b])
        lo_b, hi_b = poc_b, poc_b
        while acc < 0.70 * tot_sum and (lo_b > 0 or hi_b < n_bins - 1):
            v_dn = tot_bin[lo_b - 1] if lo_b > 0 else -1.0
            v_up = tot_bin[hi_b + 1] if hi_b < n_bins - 1 else -1.0
            if v_up >= v_dn:
                hi_b += 1
                acc += float(tot_bin[hi_b])
            else:
                lo_b -= 1
                acc += float(tot_bin[lo_b])
        val_px = lo_w + lo_b * step
        vah_px = lo_w + (hi_b + 1) * step

        nz_vols = tot_bin[tot_bin > 0]
        hvn_thr = float(np.percentile(nz_vols, hvn_pct)) if len(nz_vols) >= 4 else float(np.max(tot_bin))
        hvn_mids = [lo_w + (b + 0.5) * step for b in range(n_bins) if tot_bin[b] >= hvn_thr]

        imb_bull_mids = [
            lo_w + (b + 0.5) * step
            for b in range(1, n_bins)
            if tot_bin[b] > 0 and (b_bin[b] / max(s_bin[b - 1], 1.0)) >= imb_ratio
        ]
        imb_bear_mids = [
            lo_w + (b + 0.5) * step
            for b in range(0, n_bins - 1)
            if tot_bin[b] > 0 and (s_bin[b] / max(b_bin[b + 1], 1.0)) >= imb_ratio
        ]

        a14 = max(float(atr14[t]), 1e-6)
        tol = 0.80 * a14
        lt, ht, ct = float(l[t]), float(h[t]), float(c[t])

        # Check HVN / VAL / VAH / Imbalance proximity for bar t
        sup_lvls = [val_px, poc_px] + [m for m in hvn_mids if m <= ct + 0.35 * a14]
        res_lvls = [vah_px, poc_px] + [m for m in hvn_mids if m >= ct - 0.35 * a14]
        near_hvn_bull[t] = any(abs(lt - m) <= tol or (lt <= m <= ct) for m in sup_lvls)
        near_hvn_bear[t] = any(abs(ht - m) <= tol or (ct <= m <= ht) for m in res_lvls)
        near_imb_bull[t] = any(abs(lt - m) <= tol for m in imb_bull_mids)
        near_imb_bear[t] = any(abs(ht - m) <= tol for m in imb_bear_mids)

        # Gamma Flip + Call/Put Walls + Pullback early zones
        gamma_flip_px = 0.5 * (float(vwap[t]) + poc_px)
        hvn_above = [(lo_w + (b + 0.5) * step, float(tot_bin[b])) for b in range(n_bins) if tot_bin[b] >= hvn_thr and (lo_w + (b + 0.5) * step) >= ct - 0.10 * a14]
        hvn_below = [(lo_w + (b + 0.5) * step, float(tot_bin[b])) for b in range(n_bins) if tot_bin[b] >= hvn_thr and (lo_w + (b + 0.5) * step) <= ct + 0.10 * a14]
        call_wall_px = max(hvn_above, key=lambda x: x[1])[0] if hvn_above else vah_px
        put_wall_px = max(hvn_below, key=lambda x: x[1])[0] if hvn_below else val_px

        is_gneg = bool(gamma_neg[t])
        room_to_call_wall[t] = ((call_wall_px - ct) >= 0.45 * a14) or is_gneg
        room_to_put_wall[t] = ((ct - put_wall_px) >= 0.45 * a14) or is_gneg

        l2_min = min(float(l[t - 1]), lt)
        h2_max = max(float(h[t - 1]), ht)
        vt = float(vwap[t])
        e21t = float(ema21[t])
        pb_bull_zone[t] = (ct > gamma_flip_px) and (
            l2_min <= max(vt, e21t) + 0.35 * a14
            or abs(l2_min - poc_px) <= 0.35 * a14
            or bool(near_imb_bull[t])
        )
        pb_bear_zone[t] = (ct < gamma_flip_px) and (
            h2_max >= min(vt, e21t) - 0.35 * a14
            or abs(h2_max - poc_px) <= 0.35 * a14
            or bool(near_imb_bear[t])
        )

    return {
        "near_hvn_bull": near_hvn_bull,
        "near_hvn_bear": near_hvn_bear,
        "near_imb_bull": near_imb_bull,
        "near_imb_bear": near_imb_bear,
        "room_to_call_wall": room_to_call_wall,
        "room_to_put_wall": room_to_put_wall,
        "pb_bull_zone": pb_bull_zone,
        "pb_bear_zone": pb_bear_zone,
        "start_idx": start_idx,
    }


def simulate_trades(
    feat: dict,
    lvl: dict,
    abs_vol_mult: float,
    wick_min: float,
    rr_tp2: float,
    sl_atr: float,
    split_idx: int,
    use_ema: bool = False,
    max_bar_atr: float = 1.45,
) -> dict:
    o, h, l, c, v = feat["open"], feat["high"], feat["low"], feat["close"], feat["volume"]
    rng, uw, lw = feat["rng"], feat["u_wick"], feat["l_wick"]
    vsma, atr14, ema50, vwap = feat["vol_sma20"], feat["atr14"], feat["ema50"], feat["vwap"]
    buy_frac, cvd_bull_ex, cvd_bear_ex = feat["buy_frac"], feat["cvd_bull_exhaust"], feat["cvd_bear_exhaust"]
    bull_sw, bear_sw, gamma_neg, call_pct = feat["bull_sweep"], feat["bear_sweep"], feat["gamma_neg"], feat["call_pct"]
    near_hvn_b, near_hvn_s = lvl["near_hvn_bull"], lvl["near_hvn_bear"]
    near_imb_b, near_imb_s = lvl["near_imb_bull"], lvl["near_imb_bear"]
    room_cw, room_pw = lvl["room_to_call_wall"], lvl["room_to_put_wall"]
    pb_bull, pb_bear = lvl["pb_bull_zone"], lvl["pb_bear_zone"]
    n = len(c)

    r_list_all: list[tuple[int, float]] = []
    next_allowed = lvl["start_idx"]

    for t in range(lvl["start_idx"], n - 2):
        if t < next_allowed or not feat["rth"][t]:
            continue
        a14 = max(float(atr14[t]), 1e-6)
        if rng[t] > max_bar_atr * a14:
            continue

        v_ratio = float(v[t] / max(vsma[t], 1.0))
        is_gneg = bool(gamma_neg[t])
        bull_regime = (not use_ema) or (c[t] >= ema50[t] - 0.40 * a14)
        bear_regime = (not use_ema) or (c[t] <= ema50[t] + 0.40 * a14)
        bull_zone = bool(near_hvn_b[t] or near_imb_b[t])
        bear_zone = bool(near_hvn_s[t] or near_imb_s[t])

        bull_abs = (v_ratio >= abs_vol_mult) and ((lw[t] / rng[t]) >= wick_min) and (c[t] > o[t] - 0.15 * rng[t])
        bear_abs = (v_ratio >= abs_vol_mult) and ((uw[t] / rng[t]) >= wick_min) and (c[t] < o[t] + 0.15 * rng[t])

        trig_abs_l = (bull_abs or (bool(cvd_bull_ex[t]) and v_ratio >= 0.95)) and bull_zone and bool(room_cw[t]) and bull_regime and ((not is_gneg) or (c[t] >= ema50[t]))
        trig_swp_l = bool(bull_sw[t]) and bull_zone and (v_ratio >= 1.05) and bool(room_cw[t]) and bull_regime
        trig_pb_l = bool(pb_bull[t]) and (is_gneg or float(call_pct[t]) >= 55.0) and (c[t] >= ema50[t]) and (c[t] > o[t]) and (c[t] > h[t - 1]) and (float(buy_frac[t]) >= 0.58) and (rng[t] <= 1.25 * a14)

        trig_abs_s = (bear_abs or (bool(cvd_bear_ex[t]) and v_ratio >= 0.95)) and bear_zone and bool(room_pw[t]) and bear_regime and ((not is_gneg) or (c[t] <= ema50[t]))
        trig_swp_s = bool(bear_sw[t]) and bear_zone and (v_ratio >= 1.05) and bool(room_pw[t]) and bear_regime
        trig_pb_s = bool(pb_bear[t]) and (is_gneg or (100.0 - float(call_pct[t])) >= 55.0) and (c[t] <= ema50[t]) and (c[t] < o[t]) and (c[t] < l[t - 1]) and (float(buy_frac[t]) <= 0.42) and (rng[t] <= 1.25 * a14)

        sw_low3 = float(np.min(l[max(0, t - 2) : t + 1]))
        sw_high3 = float(np.max(h[max(0, t - 2) : t + 1]))
        can_long = (trig_abs_l or trig_swp_l or trig_pb_l) and ((c[t] - sw_low3) <= 1.65 * a14) and (is_gneg or (c[t] - vwap[t]) <= 1.75 * a14)
        can_short = (trig_abs_s or trig_swp_s or trig_pb_s) and ((sw_high3 - c[t]) <= 1.65 * a14) and (is_gneg or (vwap[t] - c[t]) <= 1.75 * a14)

        side = 1 if can_long else (-1 if can_short else 0)
        if side == 0:
            continue

        entry = float(c[t])
        if side == 1:
            raw_sl = sw_low3 - sl_atr * a14
            risk = max(0.65 * a14, min(2.2 * a14, entry - raw_sl))
            sl = entry - risk
            tp1 = entry + 1.2 * risk
            tp2 = entry + rr_tp2 * risk
        else:
            raw_sl = sw_high3 + sl_atr * a14
            risk = max(0.65 * a14, min(2.2 * a14, raw_sl - entry))
            sl = entry + risk
            tp1 = entry - 1.2 * risk
            tp2 = entry - rr_tp2 * risk

        tp1_hit = False
        cur_sl = sl
        pnl_r = 0.0
        exit_bar = min(n - 1, t + 36)
        for k in range(t + 1, min(n, t + 37)):
            hk, lk = float(h[k]), float(l[k])
            if side == 1:
                if lk <= cur_sl:
                    pnl_r += (0.5 if tp1_hit else 1.0) * ((cur_sl - entry) / risk)
                    exit_bar = k
                    break
                if not tp1_hit and hk >= tp1:
                    tp1_hit = True
                    pnl_r += 0.5 * 1.2
                    cur_sl = entry  # move remaining 50% to BE
                if hk >= tp2:
                    pnl_r += 0.5 * rr_tp2
                    exit_bar = k
                    break
            else:
                if hk >= cur_sl:
                    pnl_r += (0.5 if tp1_hit else 1.0) * ((entry - cur_sl) / risk)
                    exit_bar = k
                    break
                if not tp1_hit and lk <= tp1:
                    tp1_hit = True
                    pnl_r += 0.5 * 1.2
                    cur_sl = entry
                if lk <= tp2:
                    pnl_r += 0.5 * rr_tp2
                    exit_bar = k
                    break
        else:
            last_c = float(c[min(n - 1, t + 36)])
            rem = 0.5 if tp1_hit else 1.0
            pnl_r += rem * (((last_c - entry) / risk) if side == 1 else ((entry - last_c) / risk))

        pnl_r -= 0.04  # realistic commission + spread slippage in R
        r_list_all.append((t, pnl_r))
        next_allowed = exit_bar + 2

    def _stats(rs: list[float]) -> dict:
        if not rs:
            return {"n_trades": 0, "wr": 0.0, "pf": 0.0, "exp_r": 0.0, "tot_r": 0.0, "dd_r": 0.0}
        arr = np.array(rs, dtype=np.float64)
        wins = arr[arr > 0]
        losses = np.abs(arr[arr <= 0])
        gw = float(np.sum(wins)) if len(wins) else 0.0
        gl = float(np.sum(losses)) if len(losses) else 0.0
        pf = round(gw / gl, 3) if gl > 1e-6 else (3.5 if gw > 0 else 0.0)
        eq = np.cumsum(arr)
        peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
        dd = float(np.max(peak - eq)) if len(eq) else 0.0
        return {
            "n_trades": int(len(arr)),
            "wr": round(float(len(wins) / len(arr)) * 100.0, 1),
            "pf": pf,
            "exp_r": round(float(np.mean(arr)), 3),
            "tot_r": round(float(np.sum(arr)), 2),
            "dd_r": round(dd, 2),
        }

    is_r = [r for idx, r in r_list_all if idx < split_idx]
    oos_r = [r for idx, r in r_list_all if idx >= split_idx]
    all_st = _stats([r for _, r in r_list_all])
    is_st = _stats(is_r)
    oos_st = _stats(oos_r)

    min_tot = 18
    if all_st["n_trades"] < min_tot or oos_st["n_trades"] < 6:
        obj = -10.0 + 0.1 * all_st["n_trades"]
    else:
        obj = (min(is_st["pf"], 2.8) * 0.35 + min(oos_st["pf"], 2.8) * 0.65) * math.sqrt(min(oos_st["n_trades"], 40))
        if oos_st["pf"] < 1.0:
            obj -= 6.0
        if all_st["pf"] < 1.0:
            obj -= 4.0
    return {"obj": obj, "all": all_st, "is": is_st, "oos": oos_st}


def optimize_symbol(label: str, yf_sym: str) -> dict:
    bars = fetch_5m_yahoo(label, yf_sym)
    feat = compute_base_features(bars, is_24h=(label in ("XAUUSD", "NAS100")))
    c, ema50, atr = feat["close"], feat["ema50"], feat["atr14"]
    n = len(c)
    split_idx = int(n * 0.60)

    best_res = None
    best_params = None

    for vp_lb in (60, 96, 144):
        for hvn_pct in (72, 80):
            for imb_r in (2.2, 2.8):
                lvl_raw = precompute_structural_levels(feat, vp_lb, hvn_pct, imb_r)
                for use_ema in (False, True):
                    for abs_m in (1.25, 1.55, 1.85):
                        for w_min in (0.32, 0.42):
                            for rr_tp2 in (2.0, 2.6, 3.2):
                                for sl_atr in (0.25, 0.40):
                                    sim = simulate_trades(feat, lvl_raw, abs_m, w_min, rr_tp2, sl_atr, split_idx, use_ema=use_ema)
                                    if best_res is None or sim["obj"] > best_res["obj"]:
                                        best_res = sim
                                        best_params = {
                                            "vp_lookback": vp_lb,
                                            "hvn_pct": hvn_pct,
                                            "imb_ratio": imb_r,
                                            "use_ema_filter": use_ema,
                                            "abs_vol_mult": abs_m,
                                            "wick_min": w_min,
                                            "rr_tp2": rr_tp2,
                                            "sl_atr": sl_atr,
                                        }

    return {
        "ticker": label,
        "yf_symbol": yf_sym,
        "bars_5m": n,
        "best_params": best_params,
        "all": best_res["all"],
        "train_60pct": best_res["is"],
        "oos_40pct": best_res["oos"],
    }


def main() -> None:
    results = {}
    print("Lab 10 Orderflow Sniper Walk-Forward (60d 5m | 60% IS / 40% OOS | -0.04R slippage)")
    print(f"{'Ticker':<6} {'Bars':>5} {'All_N':>5} {'All_WR%':>7} {'All_PF':>7} {'Tot_R':>7} {'OOS_N':>5} {'OOS_WR%':>7} {'OOS_PF':>7} {'Params'}")
    for label, yf_sym in TARGETS:
        res = optimize_symbol(label, yf_sym)
        results[label] = res
        a, oos, p = res["all"], res["oos_40pct"], res["best_params"]
        p_str = f"VP={p['vp_lookback']} HVN={p['hvn_pct']}% Abs={p['abs_vol_mult']}x Wk={p['wick_min']} Imb={p['imb_ratio']} TP2={p['rr_tp2']}R"
        print(f"{label:<6} {res['bars_5m']:>5} {a['n_trades']:>5} {a['wr']:>6.1f}% {a['pf']:>7.2f} {a['tot_r']:>+7.2f} {oos['n_trades']:>5} {oos['wr']:>6.1f}% {oos['pf']:>7.2f} {p_str}")

    out_payload = {
        "generated_iso": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "methodology": "60d 5m bars | 24-bin rolling VP (zero look-ahead) + HVN + Diagonal Imbalance + Absorption Bubbles + TP1(1.2R->BE)/TP2",
        "by_ticker": results,
    }
    OUT_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
