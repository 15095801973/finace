"""Event-driven & zero-lookahead quantitative strategy backtesting & comparison engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.predictor import build_feature_matrix

STRATEGY_CATALOG: dict[str, dict[str, str]] = {
    "ma_cross": {
        "name": "双均线趋势增强 (MA5/MA20 + ADX)",
        "desc": "MA5 上穿 MA20 且 ADX 趋势确认后买入，下穿离场，过滤震荡市假交叉",
    },
    "macd_rsi": {
        "name": "MACD + RSI 共振策略",
        "desc": "MACD 金叉且 RSI(14) 处于 32-68 健康动量区间买入；死叉或超买离场",
    },
    "boll_reversion": {
        "name": "布林带 + RSI 均值回归",
        "desc": "价格触及布林下轨且 RSI(14)<40 超卖企稳买入，反弹至中上轨获利了结",
    },
    "supertrend": {
        "name": "SuperTrend 趋势跟踪",
        "desc": "跟随 ATR(10,3) 自适应超级趋势线翻多买入、翻空平仓",
    },
    "dual_momentum": {
        "name": "唐奇安动量突破 (20/10 + MA60)",
        "desc": "收盘站上近20日高点且位于MA60上方做多，跌破近10日低点离场",
    },
    "atr_breakout": {
        "name": "ATR 波动率通道突破",
        "desc": "突破 EMA20 + 1.2×ATR 波动率通道上轨入场，跌破 EMA20 均线离场",
    },
    "multi_factor": {
        "name": "多因子动态仓位轮动 (0/50/100%)",
        "desc": "实时计算趋势/动量/量能/SuperTrend复合得分，强势满仓、中性半仓、弱势空仓",
    },
    "ml_signal": {
        "name": "ML 集成动态仓位策略 (零未来泄露)",
        "desc": "滚动样本外 Ridge+HGB 预测未来5日风险调整收益，按信号置信度分配 0%/50%/100% 仓位",
    },
}


def _generate_strategy_positions(df_ind: pd.DataFrame, strategy: str) -> np.ndarray:
    """Return desired end-of-day target weight in [0.0, 1.0] computed strictly at bar t."""
    n = len(df_ind)
    pos = np.zeros(n, dtype=float)
    close = df_ind["close"].to_numpy(dtype=float)

    if strategy == "ma_cross":
        ma5 = df_ind["MA5"].to_numpy(dtype=float)
        ma20 = df_ind["MA20"].to_numpy(dtype=float)
        adx = df_ind["ADX14"].to_numpy(dtype=float)
        holding = 0.0
        for i in range(25, n):
            if np.isnan(ma5[i]) or np.isnan(ma20[i]):
                continue
            adx_ok = True if np.isnan(adx[i]) else (adx[i] >= 15.0)
            if holding == 0.0 and ma5[i] > ma20[i] and adx_ok:
                holding = 1.0
            elif holding > 0.0 and ma5[i] < ma20[i]:
                holding = 0.0
            pos[i] = holding

    elif strategy == "macd_rsi":
        dif = df_ind["MACD_DIF"].to_numpy(dtype=float)
        dea = df_ind["MACD_DEA"].to_numpy(dtype=float)
        rsi = df_ind["RSI14"].to_numpy(dtype=float)
        holding = 0.0
        for i in range(26, n):
            if np.isnan(rsi[i]):
                continue
            if holding == 0.0 and dif[i] > dea[i] and 32.0 <= rsi[i] <= 68.0:
                holding = 1.0
            elif holding > 0.0 and (dif[i] < dea[i] or rsi[i] > 78.0):
                holding = 0.0
            pos[i] = holding

    elif strategy == "boll_reversion":
        lower = df_ind["BOLL_LOWER"].to_numpy(dtype=float)
        upper = df_ind["BOLL_UPPER"].to_numpy(dtype=float)
        mid = df_ind["BOLL_MID"].to_numpy(dtype=float)
        rsi = df_ind["RSI14"].to_numpy(dtype=float)
        holding = 0.0
        for i in range(21, n):
            if np.isnan(lower[i]) or np.isnan(upper[i]) or np.isnan(rsi[i]):
                continue
            if holding == 0.0 and close[i] <= lower[i] * 1.015 and rsi[i] <= 42.0:
                holding = 1.0
            elif holding > 0.0 and (
                close[i] >= upper[i] * 0.992
                or (close[i] > mid[i] and close[i] < close[i - 1] * 0.985)
            ):
                holding = 0.0
            pos[i] = holding

    elif strategy == "supertrend":
        st_dir = df_ind["SUPERTREND_DIR"].to_numpy(dtype=int)
        for i in range(15, n):
            pos[i] = 1.0 if st_dir[i] == 1 else 0.0

    elif strategy == "dual_momentum":
        high_20 = df_ind["high"].rolling(20).max().shift(1).to_numpy(dtype=float)
        low_10 = df_ind["low"].rolling(10).min().shift(1).to_numpy(dtype=float)
        ma60 = df_ind["MA60"].to_numpy(dtype=float)
        holding = 0.0
        for i in range(25, n):
            if np.isnan(high_20[i]) or np.isnan(low_10[i]):
                continue
            trend_ok = True if np.isnan(ma60[i]) else (close[i] >= ma60[i] * 0.98)
            if holding == 0.0 and close[i] > high_20[i] and trend_ok:
                holding = 1.0
            elif holding > 0.0 and close[i] < low_10[i]:
                holding = 0.0
            pos[i] = holding

    elif strategy == "atr_breakout":
        ema20 = df_ind["close"].ewm(span=20, adjust=False).mean().to_numpy(dtype=float)
        atr14 = df_ind["ATR14"].to_numpy(dtype=float)
        holding = 0.0
        for i in range(25, n):
            if np.isnan(atr14[i]):
                continue
            upper_band = ema20[i] + 1.2 * atr14[i]
            if holding == 0.0 and close[i] > upper_band:
                holding = 1.0
            elif holding > 0.0 and close[i] < ema20[i]:
                holding = 0.0
            pos[i] = holding

    elif strategy == "multi_factor":
        ma5 = df_ind["MA5"].to_numpy(dtype=float)
        ma20 = df_ind["MA20"].to_numpy(dtype=float)
        ma60 = df_ind["MA60"].to_numpy(dtype=float)
        dif = df_ind["MACD_DIF"].to_numpy(dtype=float)
        dea = df_ind["MACD_DEA"].to_numpy(dtype=float)
        rsi = df_ind["RSI14"].to_numpy(dtype=float)
        st_dir = df_ind["SUPERTREND_DIR"].to_numpy(dtype=int)
        vol_r = df_ind["VOL_RATIO"].to_numpy(dtype=float)
        for i in range(25, n):
            pts = 0.0
            if not np.isnan(ma20[i]) and close[i] > ma20[i]:
                pts += 20.0
            if not np.isnan(ma5[i]) and not np.isnan(ma20[i]) and ma5[i] > ma20[i]:
                pts += 15.0
            if not np.isnan(ma60[i]) and close[i] > ma60[i]:
                pts += 15.0
            if st_dir[i] == 1:
                pts += 15.0
            if dif[i] > dea[i]:
                pts += 15.0
            if not np.isnan(rsi[i]) and 45.0 <= rsi[i] <= 70.0:
                pts += 10.0
            if not np.isnan(vol_r[i]) and vol_r[i] > 1.05 and close[i] > close[i - 1]:
                pts += 10.0
            if pts >= 65.0:
                pos[i] = 1.0
            elif pts >= 48.0:
                pos[i] = 0.5
            else:
                pos[i] = 0.0

    elif strategy == "ml_signal":
        feats = build_feature_matrix(df_ind)
        c_ser = df_ind["close"].astype(float)
        target_5 = np.log(c_ser.shift(-5) / c_ser)
        valid_x = feats.notna().all(axis=1).to_numpy()
        X_mat = feats.to_numpy(dtype=float)
        y_arr = target_5.to_numpy(dtype=float)

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=16.0))
        hgb = HistGradientBoostingRegressor(
            max_iter=35, max_depth=3, learning_rate=0.06, min_samples_leaf=10, random_state=42
        )
        min_train = 85
        retrain_every = 25
        is_fitted = False

        for i in range(min_train, n):
            if not valid_x[i]:
                continue
            # Train strictly on bars where t + 5 <= i (zero future leakage!)
            if (i - min_train) % retrain_every == 0 or not is_fitted:
                end_train = i - 5
                if end_train > 40:
                    tr_mask = valid_x[:end_train] & (~np.isnan(y_arr[:end_train]))
                    if np.sum(tr_mask) >= 45:
                        y_tr = np.clip(y_arr[:end_train][tr_mask], -0.15, 0.15)
                        X_tr = X_mat[:end_train][tr_mask]
                        ridge.fit(X_tr, y_tr)
                        hgb.fit(X_tr, y_tr)
                        is_fitted = True
            if is_fitted:
                x_now = X_mat[i : i + 1]
                pred = 0.5 * float(ridge.predict(x_now)[0]) + 0.5 * float(hgb.predict(x_now)[0])
                if pred > 0.006:
                    pos[i] = 1.0
                elif pred > 0.001:
                    pos[i] = 0.5
                else:
                    pos[i] = 0.0
    else:
        raise ValueError(f"未知策略: {strategy}")

    return pos


def run_backtest(
    df_ind: pd.DataFrame,
    strategy: str = "ma_cross",
    initial_capital: float = 100000.0,
    commission_bps: float = 5.0,
    stop_loss_pct: float = 0.0,
    take_profit_pct: float = 0.0,
    trailing_stop_pct: float = 0.0,
    position_mode: str = "signal",
) -> dict[str, Any]:
    """Run causal daily close-to-close backtest with risk controls & dynamic sizing."""
    if strategy not in STRATEGY_CATALOG:
        raise ValueError(f"不支持的策略: {strategy}")

    initial_capital = max(1000.0, float(initial_capital))
    comm_rate = max(0.0, float(commission_bps)) / 10000.0
    sl_frac = max(0.0, float(stop_loss_pct)) / 100.0
    tp_frac = max(0.0, float(take_profit_pct)) / 100.0
    ts_frac = max(0.0, float(trailing_stop_pct)) / 100.0
    position_mode = position_mode if position_mode in ("signal", "vol_target") else "signal"

    df = df_ind.tail(360).reset_index(drop=True)
    if len(df) < 60:
        raise ValueError("历史数据不足 60 个交易日，无法进行有效回测。")

    signals = _generate_strategy_positions(df, strategy)
    dates = df["date"].astype(str).tolist()
    closes = df["close"].to_numpy(dtype=float)
    natr14 = df["NATR14"].fillna(2.0).to_numpy(dtype=float)

    start_idx = 30
    cash = initial_capital
    shares = 0.0
    entry_price = 0.0
    high_watermark = 0.0
    entry_date = ""
    cooldown_bar = -1
    cur_target_weight = 0.0

    equity_curve: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []

    bench_start_price = float(closes[start_idx])
    peak_equity = initial_capital

    for i in range(start_idx, len(df)):
        price = float(closes[i])
        date_str = dates[i]

        # Signal decided at bar i-1 executes at bar i (zero lookahead!)
        desired_weight = float(signals[i - 1])
        if position_mode == "vol_target" and desired_weight > 0.0:
            # Target ~1.8% daily volatility exposure (NATR in percent)
            vol_scale = min(1.0, max(0.35, 1.8 / max(float(natr14[i - 1]), 0.5)))
            desired_weight = round(desired_weight * vol_scale, 2)

        # Risk control checks on existing open position
        force_exit_reason = ""
        if shares > 0.0 and entry_price > 0.0:
            high_watermark = max(high_watermark, price)
            pnl_pct = (price - entry_price) / entry_price
            drawdown_from_high = (price - high_watermark) / high_watermark
            if sl_frac > 0.0 and pnl_pct <= -sl_frac:
                force_exit_reason = f"固定止损 ({pnl_pct*100:.1f}%)"
                desired_weight = 0.0
                cooldown_bar = i + 2
            elif tp_frac > 0.0 and pnl_pct >= tp_frac:
                force_exit_reason = f"固定止盈 (+{pnl_pct*100:.1f}%)"
                desired_weight = 0.0
                cooldown_bar = i + 2
            elif ts_frac > 0.0 and drawdown_from_high <= -ts_frac:
                force_exit_reason = f"移动止损 (高点回撤 {drawdown_from_high*100:.1f}%)"
                desired_weight = 0.0
                cooldown_bar = i + 2

        if i <= cooldown_bar:
            desired_weight = 0.0

        # Rebalance / Enter / Exit cleanly
        total_val_before = cash + shares * price
        if shares == 0.0 and desired_weight > 0.0:
            alloc = total_val_before * desired_weight
            invest = alloc / (1.0 + comm_rate)
            shares = invest / price
            cash = total_val_before - alloc
            entry_price = price
            high_watermark = price
            entry_date = date_str
            cur_target_weight = desired_weight
        elif shares > 0.0 and desired_weight == 0.0:
            gross = shares * price
            proceeds = gross * (1.0 - comm_rate)
            cash += proceeds
            ret_pct = ((price * (1.0 - comm_rate)) / (entry_price * (1.0 + comm_rate)) - 1.0) * 100.0
            trades.append(
                {
                    "entry_date": entry_date,
                    "exit_date": date_str,
                    "entry_price": round(float(entry_price), 2),
                    "exit_price": round(float(price), 2),
                    "return_pct": round(float(ret_pct), 2),
                    "reason": force_exit_reason or "策略信号平仓",
                }
            )
            shares = 0.0
            entry_price = 0.0
            high_watermark = 0.0
            cur_target_weight = 0.0
        elif shares > 0.0 and abs(desired_weight - cur_target_weight) >= 0.2:
            # Partial rebalance when dynamic weight shifts significantly
            target_stock_val = total_val_before * desired_weight
            cur_stock_val = shares * price
            delta_val = target_stock_val - cur_stock_val
            fee = abs(delta_val) * comm_rate
            shares = max(0.0, (target_stock_val) / price)
            cash = total_val_before - target_stock_val - fee
            cur_target_weight = desired_weight

        equity = cash + shares * price
        bench_equity = initial_capital * (price / bench_start_price)
        peak_equity = max(peak_equity, equity)
        dd_pct = ((equity - peak_equity) / peak_equity) * 100.0

        equity_curve.append(
            {
                "date": date_str,
                "equity": round(float(equity), 2),
                "benchmark": round(float(bench_equity), 2),
                "drawdown_pct": round(float(dd_pct), 2),
                "position": round(float((shares * price) / max(equity, 1e-6)), 2),
            }
        )

    final_equity = float(equity_curve[-1]["equity"])
    bench_final = float(equity_curve[-1]["benchmark"])

    eq_vals = np.array([pt["equity"] for pt in equity_curve], dtype=float)
    eq_rets = np.diff(eq_vals) / np.maximum(eq_vals[:-1], 1e-6)

    n_days = max(len(equity_curve), 1)
    total_ret_pct = (final_equity / initial_capital - 1.0) * 100.0
    bench_ret_pct = (bench_final / initial_capital - 1.0) * 100.0
    alpha_pct = total_ret_pct - bench_ret_pct

    ann_factor = 252.0 / n_days
    ann_ret_pct = ((final_equity / initial_capital) ** ann_factor - 1.0) * 100.0 if final_equity > 0 else -100.0
    ann_vol_pct = float(np.std(eq_rets, ddof=1) * np.sqrt(252.0) * 100.0) if len(eq_rets) > 1 else 0.0
    sharpe = (
        float(((np.mean(eq_rets) * 252.0) - 0.025) / max(np.std(eq_rets, ddof=1) * np.sqrt(252.0), 1e-6))
        if len(eq_rets) > 1 and np.std(eq_rets) > 1e-8
        else 0.0
    )

    downside = eq_rets[eq_rets < 0]
    down_std = float(np.std(downside, ddof=1) * np.sqrt(252.0)) if len(downside) > 1 else max(ann_vol_pct / 100.0, 1e-6)
    sortino = float(((np.mean(eq_rets) * 252.0) - 0.025) / max(down_std, 1e-6)) if len(eq_rets) > 1 else 0.0

    max_dd_pct = float(min(pt["drawdown_pct"] for pt in equity_curve))
    calmar = float(ann_ret_pct / abs(max_dd_pct)) if abs(max_dd_pct) > 1e-6 else 0.0

    wins = [t["return_pct"] for t in trades if t["return_pct"] > 0]
    losses = [abs(t["return_pct"]) for t in trades if t["return_pct"] <= 0]
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
    profit_factor = (sum(wins) / max(sum(losses), 1e-6)) if losses else (99.0 if wins else 0.0)

    return {
        "strategy": strategy,
        "strategy_name": STRATEGY_CATALOG[strategy]["name"],
        "strategy_desc": STRATEGY_CATALOG[strategy]["desc"],
        "params": {
            "initial_capital": float(initial_capital),
            "commission_bps": float(commission_bps),
            "stop_loss_pct": float(stop_loss_pct),
            "take_profit_pct": float(take_profit_pct),
            "trailing_stop_pct": float(trailing_stop_pct),
            "position_mode": position_mode,
        },
        "metrics": {
            "final_equity": round(float(final_equity), 2),
            "total_return_pct": round(float(total_ret_pct), 2),
            "benchmark_return_pct": round(float(bench_ret_pct), 2),
            "alpha_pct": round(float(alpha_pct), 2),
            "annual_return_pct": round(float(ann_ret_pct), 2),
            "annual_volatility_pct": round(float(ann_vol_pct), 2),
            "sharpe_ratio": round(float(sharpe), 2),
            "sortino_ratio": round(float(sortino), 2),
            "max_drawdown_pct": round(float(max_dd_pct), 2),
            "calmar_ratio": round(float(calmar), 2),
            "trade_count": int(len(trades)),
            "win_rate_pct": round(float(win_rate), 1),
            "profit_factor": round(float(min(profit_factor, 99.0)), 2),
            "open_position": bool(shares > 0.0),
        },
        "equity_curve": equity_curve,
        "trades": list(reversed(trades))[:30],
        "strategies_available": [
            {"id": k, "name": v["name"], "desc": v["desc"]}
            for k, v in STRATEGY_CATALOG.items()
        ],
    }


def compare_strategies(
    df_ind: pd.DataFrame,
    initial_capital: float = 100000.0,
    commission_bps: float = 5.0,
    stop_loss_pct: float = 0.0,
    take_profit_pct: float = 0.0,
    trailing_stop_pct: float = 0.0,
    position_mode: str = "signal",
) -> list[dict[str, Any]]:
    """Run all strategies with identical parameters and rank by Sharpe & Return."""
    rows: list[dict[str, Any]] = []
    for strat_id in STRATEGY_CATALOG:
        res = run_backtest(
            df_ind,
            strategy=strat_id,
            initial_capital=initial_capital,
            commission_bps=commission_bps,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            trailing_stop_pct=trailing_stop_pct,
            position_mode=position_mode,
        )
        m = res["metrics"]
        rows.append(
            {
                "strategy": strat_id,
                "strategy_name": res["strategy_name"],
                **m,
            }
        )
    rows.sort(key=lambda r: (r["sharpe_ratio"], r["total_return_pct"]), reverse=True)
    return rows
