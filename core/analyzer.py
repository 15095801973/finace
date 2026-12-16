"""Quantitative multi-factor scoring, risk metrics, and technical diagnosis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.indicators import compute_levels, detect_signals


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(max(lo, min(hi, val)))


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or pd.isna(val) or np.isinf(val):
        return default
    return float(val)


def analyze_stock(df_ind: pd.DataFrame) -> dict[str, Any]:
    """Compute multi-factor Quant Score (0-100), risk metrics, and Chinese diagnosis."""
    cur = df_ind.iloc[-1]
    prev = df_ind.iloc[-2] if len(df_ind) >= 2 else cur
    close = float(cur["close"])
    prev_close = float(prev["close"])
    daily_chg_pct = ((close - prev_close) / max(prev_close, 1e-6)) * 100.0

    # --- 1. Trend Score (0-100) ---
    trend_pts = 50.0
    ma5 = _safe_float(cur.get("MA5"), close)
    ma20 = _safe_float(cur.get("MA20"), close)
    ma60 = _safe_float(cur.get("MA60"), close)
    ma120 = _safe_float(cur.get("MA120"), close)
    adx = _safe_float(cur.get("ADX14"), 20.0)
    plus_di = _safe_float(cur.get("PLUS_DI"), 20.0)
    minus_di = _safe_float(cur.get("MINUS_DI"), 20.0)
    st_dir = int(_safe_float(cur.get("SUPERTREND_DIR"), 1))

    if close > ma20:
        trend_pts += 12.0
    else:
        trend_pts -= 12.0
    if ma5 > ma20:
        trend_pts += 10.0
    else:
        trend_pts -= 10.0
    if ma20 > ma60:
        trend_pts += 10.0
    else:
        trend_pts -= 10.0
    if close > ma120:
        trend_pts += 8.0
    else:
        trend_pts -= 6.0
    trend_pts += 8.0 if st_dir == 1 else -8.0
    if adx > 22:
        trend_pts += 6.0 if plus_di > minus_di else -6.0
    trend_score = _clamp(trend_pts)

    # --- 2. Momentum Score (0-100) ---
    mom_pts = 50.0
    dif = _safe_float(cur.get("MACD_DIF"), 0.0)
    dea = _safe_float(cur.get("MACD_DEA"), 0.0)
    hist = _safe_float(cur.get("MACD_HIST"), 0.0)
    prev_hist = _safe_float(prev.get("MACD_HIST"), 0.0)
    rsi14 = _safe_float(cur.get("RSI14"), 50.0)
    kdj_k = _safe_float(cur.get("KDJ_K"), 50.0)
    kdj_d = _safe_float(cur.get("KDJ_D"), 50.0)

    mom_pts += 12.0 if dif > dea else -12.0
    mom_pts += 8.0 if dif > 0 else -6.0
    mom_pts += 8.0 if hist > prev_hist else -8.0

    # RSI sweet spot: 50-68 bullish, >75 overbought penalty, <30 oversold bounce potential
    if 50 <= rsi14 <= 68:
        mom_pts += 12.0
    elif 30 <= rsi14 < 50:
        mom_pts -= 6.0
    elif rsi14 > 75:
        mom_pts -= 4.0
    elif rsi14 < 30:
        mom_pts += 5.0  # contrarian mean-reversion credit

    mom_pts += 8.0 if kdj_k > kdj_d else -8.0
    momentum_score = _clamp(mom_pts)

    # --- 3. Volume & Money Flow Score (0-100) ---
    vol_pts = 50.0
    vol_ratio = _safe_float(cur.get("VOL_RATIO"), 1.0)
    vwap20 = _safe_float(cur.get("VWAP20"), close)
    obv_series = df_ind["OBV"].tail(15).dropna()
    obv_slope = 0.0
    if len(obv_series) >= 5:
        obv_slope = float(obv_series.iloc[-1] - obv_series.iloc[0])

    if obv_slope > 0:
        vol_pts += 15.0
    elif obv_slope < 0:
        vol_pts -= 15.0

    if close > vwap20:
        vol_pts += 10.0
    else:
        vol_pts -= 10.0

    if vol_ratio > 1.25 and daily_chg_pct > 0:
        vol_pts += 14.0
    elif vol_ratio > 1.25 and daily_chg_pct < 0:
        vol_pts -= 14.0
    elif vol_ratio < 0.7 and daily_chg_pct < 0:
        vol_pts += 5.0  # low-volume pullback
    volume_score = _clamp(vol_pts)

    # --- 4. Mean Reversion & Valuation Position Score (0-100) ---
    pos_pts = 55.0
    pct_b = _safe_float(cur.get("BOLL_PCTB"), 0.5)
    cci = _safe_float(cur.get("CCI20"), 0.0)
    if 0.25 <= pct_b <= 0.75:
        pos_pts += 12.0
    elif pct_b < 0.1:
        pos_pts += 18.0  # oversold support opportunity
    elif pct_b > 0.95:
        pos_pts -= 16.0  # stretched above upper band

    if -100 <= cci <= 100:
        pos_pts += 6.0
    elif cci < -120:
        pos_pts += 10.0
    elif cci > 160:
        pos_pts -= 12.0
    position_score = _clamp(pos_pts)

    # --- 5. Risk & Volatility Control Score (0-100) ---
    returns = df_ind["close"].pct_change().dropna()
    ret_60 = returns.tail(60) if len(returns) >= 60 else returns
    ann_ret = float(ret_60.mean() * 252.0) if len(ret_60) else 0.0
    ann_vol = float(ret_60.std(ddof=1) * np.sqrt(252.0)) if len(ret_60) > 1 else 0.25
    sharpe = float((ann_ret - 0.025) / max(ann_vol, 1e-6))

    downside = ret_60[ret_60 < 0]
    downside_vol = float(downside.std(ddof=1) * np.sqrt(252.0)) if len(downside) > 1 else ann_vol
    sortino = float((ann_ret - 0.025) / max(downside_vol, 1e-6))

    recent_close = df_ind["close"].tail(120)
    roll_max = recent_close.cummax()
    drawdowns = (recent_close - roll_max) / roll_max.replace(0.0, np.nan)
    max_dd = float(drawdowns.min()) if len(drawdowns) else 0.0
    var_95 = float(np.percentile(returns.tail(120), 5)) if len(returns) >= 20 else -0.025
    natr = _safe_float(cur.get("NATR14"), 2.0)

    risk_pts = 55.0
    if sharpe > 1.2:
        risk_pts += 18.0
    elif sharpe > 0.3:
        risk_pts += 8.0
    elif sharpe < -0.5:
        risk_pts -= 15.0

    if ann_vol < 0.25:
        risk_pts += 12.0
    elif ann_vol > 0.48:
        risk_pts -= 14.0

    if abs(max_dd) < 0.12:
        risk_pts += 10.0
    elif abs(max_dd) > 0.28:
        risk_pts -= 12.0
    risk_score = _clamp(risk_pts)

    # Composite Quant Score
    total_score = round(
        0.30 * trend_score
        + 0.25 * momentum_score
        + 0.20 * volume_score
        + 0.10 * position_score
        + 0.15 * risk_score,
        1,
    )

    if total_score >= 74:
        rating, rating_code = "强烈看多", "strong_buy"
    elif total_score >= 60:
        rating, rating_code = "偏多配置", "buy"
    elif total_score >= 44:
        rating, rating_code = "中性震荡", "neutral"
    elif total_score >= 30:
        rating, rating_code = "偏空谨慎", "sell"
    else:
        rating, rating_code = "弱势看空", "strong_sell"

    # Levels & ATR-based Risk Plan
    levels = compute_levels(df_ind)
    atr14 = _safe_float(cur.get("ATR14"), close * 0.02)
    stop_loss = round(max(0.01, close - 2.0 * atr14), 2)
    take_profit = round(close + 3.2 * atr14, 2)
    rr_ratio = round((take_profit - close) / max(close - stop_loss, 1e-6), 2)

    signals = detect_signals(df_ind)

    # Generate structured Chinese technical summary
    summary_parts = [
        f"趋势结构：{'多头排列/站上20日线' if close > ma20 and ma5 > ma20 else '均线承压/震荡整理'}（SuperTrend {'多头' if st_dir == 1 else '空头'}，ADX={adx:.1f}）。",
        f"动量状态：MACD {'多头区间' if dif > dea else '空头区间'}，RSI(14)={rsi14:.1f}（{'偏强' if rsi14 >= 55 else ('偏弱' if rsi14 <= 45 else '中性')}），KDJ_J={_safe_float(cur.get('KDJ_J'), 50.0):.1f}。",
        f"量价与位置：量比 {vol_ratio:.2f}，布林带 %B={pct_b*100:.1f}%，近120日最大回撤 {max_dd*100:.1f}%。",
    ]

    return {
        "latest": {
            "date": str(cur["date"]),
            "open": round(float(cur["open"]), 2),
            "high": round(float(cur["high"]), 2),
            "low": round(float(cur["low"]), 2),
            "close": round(close, 2),
            "prev_close": round(prev_close, 2),
            "change": round(close - prev_close, 2),
            "change_pct": round(daily_chg_pct, 2),
            "volume": round(float(cur["volume"]), 0),
            "ma5": round(ma5, 2),
            "ma20": round(ma20, 2),
            "ma60": round(ma60, 2),
            "rsi14": round(rsi14, 2),
            "macd_dif": round(dif, 4),
            "macd_dea": round(dea, 4),
            "macd_hist": round(hist, 4),
            "kdj_k": round(kdj_k, 2),
            "kdj_d": round(kdj_d, 2),
            "kdj_j": round(_safe_float(cur.get("KDJ_J"), 50.0), 2),
            "atr14": round(atr14, 2),
            "natr14": round(natr, 2),
            "adx14": round(adx, 2),
            "vol_ratio": round(vol_ratio, 2),
            "boll_pctb": round(pct_b * 100.0, 1),
        },
        "quant_score": {
            "total": total_score,
            "rating": rating,
            "rating_code": rating_code,
            "factors": [
                {"name": "趋势强度", "score": round(trend_score, 1), "weight": "30%"},
                {"name": "动量共振", "score": round(momentum_score, 1), "weight": "25%"},
                {"name": "量价资金", "score": round(volume_score, 1), "weight": "20%"},
                {"name": "风险控制", "score": round(risk_score, 1), "weight": "15%"},
                {"name": "均值位置", "score": round(position_score, 1), "weight": "10%"},
            ],
        },
        "risk_metrics": {
            "annual_return_pct": round(ann_ret * 100.0, 2),
            "annual_volatility_pct": round(ann_vol * 100.0, 2),
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
            "max_drawdown_pct": round(max_dd * 100.0, 2),
            "var_95_daily_pct": round(var_95 * 100.0, 2),
            "win_day_pct": round(float((ret_60 > 0).mean() * 100.0), 1) if len(ret_60) else 50.0,
        },
        "trade_plan": {
            "atr_stop_loss": stop_loss,
            "atr_take_profit": take_profit,
            "risk_reward_ratio": rr_ratio,
            "support_ref": levels["pivot"]["S1"],
            "resistance_ref": levels["pivot"]["R1"],
        },
        "levels": levels,
        "signals": signals,
        "summary": summary_parts,
    }
