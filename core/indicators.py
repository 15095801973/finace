"""Technical indicator computation, support/resistance levels, and pattern detection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _safe_div(num: pd.Series | np.ndarray, den: pd.Series | np.ndarray) -> pd.Series:
    den_safe = np.where(np.abs(den) < 1e-12, np.nan, den)
    return pd.Series(num / den_safe)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a rich suite of trend, momentum, volatility, and volume indicators."""
    out = df.copy().reset_index(drop=True)
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    vol = out["volume"].astype(float)

    # 1. Moving Averages & Exponential Moving Averages
    for w in (5, 10, 20, 60, 120):
        out[f"MA{w}"] = close.rolling(window=w, min_periods=w).mean()

    out["EMA12"] = close.ewm(span=12, adjust=False).mean()
    out["EMA26"] = close.ewm(span=26, adjust=False).mean()

    # 2. Bollinger Bands (20, 2)
    bb_mid = out["MA20"]
    bb_std = close.rolling(window=20, min_periods=20).std(ddof=0)
    out["BOLL_MID"] = bb_mid
    out["BOLL_UPPER"] = bb_mid + 2.0 * bb_std
    out["BOLL_LOWER"] = bb_mid - 2.0 * bb_std
    out["BOLL_WIDTH"] = _safe_div(out["BOLL_UPPER"] - out["BOLL_LOWER"], bb_mid) * 100.0
    out["BOLL_PCTB"] = _safe_div(close - out["BOLL_LOWER"], out["BOLL_UPPER"] - out["BOLL_LOWER"])

    # 3. MACD (12, 26, 9)
    out["MACD_DIF"] = out["EMA12"] - out["EMA26"]
    out["MACD_DEA"] = out["MACD_DIF"].ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = 2.0 * (out["MACD_DIF"] - out["MACD_DEA"])

    # 4. RSI (6, 12, 14, 24) using Wilder's smoothing
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    for n in (6, 12, 14, 24):
        avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        rsi = rsi.where(avg_loss > 1e-12, 100.0)
        out[f"RSI{n}"] = rsi

    # 5. KDJ (9, 3, 3)
    low_9 = low.rolling(window=9, min_periods=1).min()
    high_9 = high.rolling(window=9, min_periods=1).max()
    rsv = _safe_div(close - low_9, high_9 - low_9).fillna(0.5) * 100.0
    k_vals = np.empty(len(out))
    d_vals = np.empty(len(out))
    k_prev, d_prev = 50.0, 50.0
    for i, r in enumerate(rsv.to_numpy()):
        k_prev = (2.0 / 3.0) * k_prev + (1.0 / 3.0) * r
        d_prev = (2.0 / 3.0) * d_prev + (1.0 / 3.0) * k_prev
        k_vals[i] = k_prev
        d_vals[i] = d_prev
    out["KDJ_K"] = k_vals
    out["KDJ_D"] = d_vals
    out["KDJ_J"] = 3.0 * out["KDJ_K"] - 2.0 * out["KDJ_D"]

    # 6. ATR (14) & ADX / DMI (14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    out["ATR14"] = atr14
    out["NATR14"] = _safe_div(atr14, close) * 100.0

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm_s = pd.Series(plus_dm).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    minus_dm_s = pd.Series(minus_dm).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    out["PLUS_DI"] = _safe_div(plus_dm_s, atr14) * 100.0
    out["MINUS_DI"] = _safe_div(minus_dm_s, atr14) * 100.0
    dx = _safe_div((out["PLUS_DI"] - out["MINUS_DI"]).abs(), out["PLUS_DI"] + out["MINUS_DI"]) * 100.0
    out["ADX14"] = dx.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    # 7. SuperTrend (10, 3.0)
    atr10 = tr.ewm(alpha=1.0 / 10.0, min_periods=10, adjust=False).mean()
    hl2 = (high + low) / 2.0
    basic_ub = (hl2 + 3.0 * atr10).to_numpy()
    basic_lb = (hl2 - 3.0 * atr10).to_numpy()
    c_arr = close.to_numpy()
    final_ub = np.copy(basic_ub)
    final_lb = np.copy(basic_lb)
    st = np.full(len(out), np.nan)
    st_dir = np.ones(len(out), dtype=int)

    for i in range(1, len(out)):
        if np.isnan(basic_ub[i]):
            continue
        if np.isnan(final_ub[i - 1]):
            final_ub[i] = basic_ub[i]
            final_lb[i] = basic_lb[i]
            st[i] = final_lb[i]
            st_dir[i] = 1
            continue

        final_ub[i] = (
            basic_ub[i]
            if (basic_ub[i] < final_ub[i - 1] or c_arr[i - 1] > final_ub[i - 1])
            else final_ub[i - 1]
        )
        final_lb[i] = (
            basic_lb[i]
            if (basic_lb[i] > final_lb[i - 1] or c_arr[i - 1] < final_lb[i - 1])
            else final_lb[i - 1]
        )

        prev_dir = st_dir[i - 1]
        if prev_dir == 1:
            if c_arr[i] < final_lb[i]:
                st_dir[i] = -1
                st[i] = final_ub[i]
            else:
                st_dir[i] = 1
                st[i] = final_lb[i]
        else:
            if c_arr[i] > final_ub[i]:
                st_dir[i] = 1
                st[i] = final_lb[i]
            else:
                st_dir[i] = -1
                st[i] = final_ub[i]

    out["SUPERTREND"] = st
    out["SUPERTREND_DIR"] = st_dir

    # 8. CCI (20) & Williams %R (14)
    tp = (high + low + close) / 3.0
    tp_sma = tp.rolling(window=20, min_periods=20).mean()
    mad = tp.rolling(window=20, min_periods=20).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
    )
    out["CCI20"] = _safe_div(tp - tp_sma, 0.015 * mad)

    hh14 = high.rolling(window=14, min_periods=14).max()
    ll14 = low.rolling(window=14, min_periods=14).min()
    out["WR14"] = _safe_div(hh14 - close, hh14 - ll14) * -100.0

    # 9. Volume Indicators: OBV, Volume MAs, Volume Ratio, Rolling 20D VWAP
    direction = np.sign(close.diff().fillna(0.0))
    out["OBV"] = (direction * vol).cumsum()
    out["VOL_MA5"] = vol.rolling(window=5, min_periods=1).mean()
    out["VOL_MA20"] = vol.rolling(window=20, min_periods=1).mean()
    out["VOL_RATIO"] = _safe_div(vol, out["VOL_MA5"])
    out["VWAP20"] = _safe_div(
        (tp * vol).rolling(window=20, min_periods=1).sum(),
        vol.rolling(window=20, min_periods=1).sum(),
    )

    return out


def compute_levels(df: pd.DataFrame) -> dict[str, Any]:
    """Compute Pivot Points, 60-day Support/Resistance, and Fibonacci Retracement."""
    recent = df.tail(60)
    swing_high = float(recent["high"].max())
    swing_low = float(recent["low"].min())
    span = max(swing_high - swing_low, 1e-6)

    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last
    p = (float(prev["high"]) + float(prev["low"]) + float(prev["close"])) / 3.0
    r1 = 2.0 * p - float(prev["low"])
    s1 = 2.0 * p - float(prev["high"])
    r2 = p + (float(prev["high"]) - float(prev["low"]))
    s2 = p - (float(prev["high"]) - float(prev["low"]))

    fib_ratios = [0.236, 0.382, 0.5, 0.618, 0.786]
    fib_levels = {
        f"fib_{int(r * 1000)}": round(swing_high - r * span, 2) for r in fib_ratios
    }

    return {
        "swing_high_60d": round(swing_high, 2),
        "swing_low_60d": round(swing_low, 2),
        "pivot": {
            "P": round(p, 2),
            "R1": round(r1, 2),
            "R2": round(r2, 2),
            "S1": round(s1, 2),
            "S2": round(s2, 2),
        },
        "fibonacci": fib_levels,
    }


def detect_signals(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Detect actionable technical events on the latest bars."""
    if len(df) < 30:
        return []

    signals: list[dict[str, Any]] = []
    cur = df.iloc[-1]
    prev = df.iloc[-2]

    def _valid(*vals: Any) -> bool:
        return all(v is not None and not pd.isna(v) for v in vals)

    # 1. MA5 / MA20 Crossover
    if _valid(cur["MA5"], cur["MA20"], prev["MA5"], prev["MA20"]):
        if prev["MA5"] <= prev["MA20"] and cur["MA5"] > cur["MA20"]:
            signals.append({"name": "MA5/MA20 均线金叉", "type": "bullish", "strength": "strong", "desc": "短期均线上穿中期均线，趋势转强"})
        elif prev["MA5"] >= prev["MA20"] and cur["MA5"] < cur["MA20"]:
            signals.append({"name": "MA5/MA20 均线死叉", "type": "bearish", "strength": "strong", "desc": "短期均线下穿中期均线，注意回调风险"})

    # 2. MACD Golden / Death Cross
    if _valid(cur["MACD_DIF"], cur["MACD_DEA"], prev["MACD_DIF"], prev["MACD_DEA"]):
        if prev["MACD_DIF"] <= prev["MACD_DEA"] and cur["MACD_DIF"] > cur["MACD_DEA"]:
            above_zero = cur["MACD_DIF"] > 0
            signals.append({
                "name": "MACD 水上金叉" if above_zero else "MACD 低位金叉",
                "type": "bullish",
                "strength": "strong" if above_zero else "medium",
                "desc": "DIF 上穿 DEA 形成看涨动能共振",
            })
        elif prev["MACD_DIF"] >= prev["MACD_DEA"] and cur["MACD_DIF"] < cur["MACD_DEA"]:
            signals.append({"name": "MACD 死叉信号", "type": "bearish", "strength": "medium", "desc": "DIF 下穿 DEA，多头动能减弱"})

    # 3. RSI Extremes
    if _valid(cur["RSI14"]):
        r14 = float(cur["RSI14"])
        if r14 < 30:
            signals.append({"name": f"RSI(14) 超卖 ({r14:.1f})", "type": "bullish", "strength": "medium", "desc": "进入超卖区间，存在技术性反弹需求"})
        elif r14 > 72:
            signals.append({"name": f"RSI(14) 超买 ({r14:.1f})", "type": "bearish", "strength": "medium", "desc": "短线情绪过热，谨防获利回吐"})

    # 4. KDJ Golden / Death Cross
    if _valid(cur["KDJ_K"], cur["KDJ_D"], prev["KDJ_K"], prev["KDJ_D"]):
        if prev["KDJ_K"] <= prev["KDJ_D"] and cur["KDJ_K"] > cur["KDJ_D"] and cur["KDJ_J"] < 55:
            signals.append({"name": "KDJ 低位金叉", "type": "bullish", "strength": "medium", "desc": "随机指标低位向上拐头"})
        elif prev["KDJ_K"] >= prev["KDJ_D"] and cur["KDJ_K"] < cur["KDJ_D"] and cur["KDJ_J"] > 75:
            signals.append({"name": "KDJ 高位死叉", "type": "bearish", "strength": "medium", "desc": "短线随机指标高位回落"})

    # 5. SuperTrend Flip
    if cur["SUPERTREND_DIR"] == 1 and prev["SUPERTREND_DIR"] == -1:
        signals.append({"name": "SuperTrend 翻多突破", "type": "bullish", "strength": "strong", "desc": "收盘价站上超级趋势线，确立多头结构"})
    elif cur["SUPERTREND_DIR"] == -1 and prev["SUPERTREND_DIR"] == 1:
        signals.append({"name": "SuperTrend 翻空破位", "type": "bearish", "strength": "strong", "desc": "收盘价跌破超级趋势支撑"})

    # 6. Bollinger Band Squeeze / Breakout
    if _valid(cur["BOLL_UPPER"], cur["BOLL_LOWER"], cur["BOLL_WIDTH"]):
        if cur["close"] > cur["BOLL_UPPER"]:
            signals.append({"name": "突破布林带上轨", "type": "bullish", "strength": "medium", "desc": "价格强势突破 2σ 上轨，波动率扩张"})
        elif cur["close"] < cur["BOLL_LOWER"]:
            signals.append({"name": "跌破布林带下轨", "type": "bearish", "strength": "medium", "desc": "触及 2σ 下轨极端区域"})
        recent_widths = df["BOLL_WIDTH"].tail(60).dropna()
        if len(recent_widths) >= 20 and float(cur["BOLL_WIDTH"]) <= float(recent_widths.quantile(0.15)):
            signals.append({"name": "布林带极度收口", "type": "neutral", "strength": "medium", "desc": "波动率压缩至近60日低位，面临变盘窗口"})

    # 7. Volume Surge
    if _valid(cur["VOL_RATIO"]) and float(cur["VOL_RATIO"]) >= 1.8:
        pct_chg = (float(cur["close"]) - float(prev["close"])) / max(float(prev["close"]), 1e-6)
        vtype = "bullish" if pct_chg >= 0 else "bearish"
        label = "放量上攻" if pct_chg >= 0 else "放量下挫"
        signals.append({
            "name": f"{label} (量比 {float(cur['VOL_RATIO']):.2f})",
            "type": vtype,
            "strength": "strong",
            "desc": "成交量显著放大至5日均量1.8倍以上",
        })

    # 8. RSI Bullish / Bearish Divergence over 15 bars
    if len(df) >= 25 and _valid(cur["RSI14"]):
        win = df.tail(15)
        c_now, r_now = float(cur["close"]), float(cur["RSI14"])
        c_min_idx = win["close"].idxmin()
        c_max_idx = win["close"].idxmax()
        if c_now <= float(win.loc[c_min_idx, "close"]) * 1.015 and r_now > float(win.loc[c_min_idx, "RSI14"]) + 4.0 and r_now < 45:
            signals.append({"name": "RSI 底背离迹象", "type": "bullish", "strength": "strong", "desc": "价格创近期新低但动量抬升，空头衰竭"})
        elif c_now >= float(win.loc[c_max_idx, "close"]) * 0.985 and r_now < float(win.loc[c_max_idx, "RSI14"]) - 4.0 and r_now > 55:
            signals.append({"name": "RSI 顶背离警示", "type": "bearish", "strength": "strong", "desc": "价格走高但动量未同步新高"})

    return signals


def serialize_ohlcv_indicators(df: pd.DataFrame, max_rows: int = 300) -> list[dict[str, Any]]:
    """Serialize dataframe rows to JSON-safe dicts with None for NaN/Inf."""
    sub = df.tail(max_rows).copy()
    records = sub.to_dict(orient="records")
    clean_records: list[dict[str, Any]] = []
    for row in records:
        clean_row: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, (float, np.floating)):
                if np.isnan(v) or np.isinf(v):
                    clean_row[k] = None
                else:
                    clean_row[k] = round(float(v), 4)
            elif isinstance(v, (int, np.integer)):
                clean_row[k] = int(v)
            else:
                clean_row[k] = v
        clean_records.append(clean_row)
    return clean_records
