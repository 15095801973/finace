"""Persistent watchlist manager, alert rules, and batch market scanner."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any

from core.analyzer import analyze_stock
from core.indicators import compute_indicators
from core.market_data import fetch_market_data, infer_meta, normalize_symbol

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
WATCHLIST_PATH = DATA_DIR / "watchlist.json"
_LOCK = threading.Lock()

DEFAULT_DATA: dict[str, Any] = {
    "symbols": ["600519.SS", "300750.SZ", "NVDA", "AAPL", "0700.HK", "000300.SS"],
    "alerts": [
        {
            "id": "alert-default-1",
            "symbol": "600519.SS",
            "rule": "score_above",
            "threshold": 65.0,
            "enabled": True,
            "note": "茅台量化评分转强关注",
        },
        {
            "id": "alert-default-2",
            "symbol": "NVDA",
            "rule": "rsi_below",
            "threshold": 35.0,
            "enabled": True,
            "note": "NVDA 短线超卖低吸提醒",
        },
    ],
}

RULE_LABELS = {
    "price_above": "价格突破 ≥",
    "price_below": "价格跌破 ≤",
    "rsi_below": "RSI(14) 超卖 ≤",
    "rsi_above": "RSI(14) 超买 ≥",
    "score_above": "量化总分 ≥",
    "golden_cross": "均线/MACD 金叉触发",
}


def _load_raw() -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not WATCHLIST_PATH.exists():
        WATCHLIST_PATH.write_text(json.dumps(DEFAULT_DATA, ensure_ascii=False, indent=2), encoding="utf-8")
        return json.loads(json.dumps(DEFAULT_DATA))
    try:
        data = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
        if "symbols" not in data or "alerts" not in data:
            return json.loads(json.dumps(DEFAULT_DATA))
        return data
    except Exception:
        return json.loads(json.dumps(DEFAULT_DATA))


def _save_raw(data: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    WATCHLIST_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def get_watchlist() -> dict[str, Any]:
    with _LOCK:
        data = _load_raw()
        enriched_symbols = []
        for sym in data["symbols"]:
            m = infer_meta(sym)
            enriched_symbols.append(
                {
                    "symbol": m.symbol,
                    "name": m.name,
                    "market": m.market,
                    "currency": m.currency,
                    "sector": m.sector,
                }
            )
        return {"symbols": enriched_symbols, "alerts": data["alerts"], "rule_labels": RULE_LABELS}


def add_symbol(symbol: str) -> dict[str, Any]:
    sym = normalize_symbol(symbol)
    with _LOCK:
        data = _load_raw()
        if sym not in data["symbols"]:
            data["symbols"].append(sym)
            _save_raw(data)
    return get_watchlist()


def remove_symbol(symbol: str) -> dict[str, Any]:
    sym = normalize_symbol(symbol)
    with _LOCK:
        data = _load_raw()
        data["symbols"] = [s for s in data["symbols"] if s != sym]
        _save_raw(data)
    return get_watchlist()


def add_alert(symbol: str, rule: str, threshold: float, note: str = "") -> dict[str, Any]:
    if rule not in RULE_LABELS:
        raise ValueError(f"不支持的预警规则: {rule}")
    sym = normalize_symbol(symbol)
    with _LOCK:
        data = _load_raw()
        if sym not in data["symbols"]:
            data["symbols"].append(sym)
        data["alerts"].append(
            {
                "id": f"alert-{uuid.uuid4().hex[:8]}",
                "symbol": sym,
                "rule": rule,
                "threshold": float(threshold),
                "enabled": True,
                "note": note.strip() or RULE_LABELS[rule],
            }
        )
        _save_raw(data)
    return get_watchlist()


def toggle_alert(alert_id: str) -> dict[str, Any]:
    with _LOCK:
        data = _load_raw()
        for a in data["alerts"]:
            if a["id"] == alert_id:
                a["enabled"] = not bool(a.get("enabled", True))
                break
        _save_raw(data)
    return get_watchlist()


def delete_alert(alert_id: str) -> dict[str, Any]:
    with _LOCK:
        data = _load_raw()
        data["alerts"] = [a for a in data["alerts"] if a["id"] != alert_id]
        _save_raw(data)
    return get_watchlist()


def _evaluate_alert(alert: dict[str, Any], analysis: dict[str, Any]) -> bool:
    if not alert.get("enabled", True):
        return False
    rule = alert["rule"]
    th = float(alert.get("threshold", 0.0))
    latest = analysis["latest"]
    score = analysis["quant_score"]["total"]
    signals = analysis["signals"]

    if rule == "price_above":
        return latest["close"] >= th
    if rule == "price_below":
        return latest["close"] <= th
    if rule == "rsi_below":
        return latest["rsi14"] <= th
    if rule == "rsi_above":
        return latest["rsi14"] >= th
    if rule == "score_above":
        return score >= th
    if rule == "golden_cross":
        return any("金叉" in s["name"] or "翻多" in s["name"] for s in signals)
    return False


def scan_watchlist(mode: str = "auto") -> dict[str, Any]:
    """Batch scan all watched symbols and evaluate active alert rules."""
    wl = get_watchlist()
    rows: list[dict[str, Any]] = []
    analyses_by_sym: dict[str, dict[str, Any]] = {}

    for item in wl["symbols"]:
        sym = item["symbol"]
        mkt = fetch_market_data(sym, bars=200, mode=mode)
        df_ind = compute_indicators(mkt["df"])
        analysis = analyze_stock(df_ind)
        analyses_by_sym[sym] = analysis
        latest = analysis["latest"]
        top_signal = analysis["signals"][0]["name"] if analysis["signals"] else "趋势平稳"
        rows.append(
            {
                "symbol": sym,
                "name": mkt["name"],
                "market": mkt["market"],
                "currency": mkt["currency"],
                "source": mkt["source"],
                "is_simulated": mkt["is_simulated"],
                "close": latest["close"],
                "change_pct": latest["change_pct"],
                "rsi14": latest["rsi14"],
                "vol_ratio": latest["vol_ratio"],
                "quant_score": analysis["quant_score"]["total"],
                "rating": analysis["quant_score"]["rating"],
                "rating_code": analysis["quant_score"]["rating_code"],
                "top_signal": top_signal,
            }
        )

    rows.sort(key=lambda r: r["quant_score"], reverse=True)

    evaluated_alerts: list[dict[str, Any]] = []
    triggered_count = 0
    for alert in wl["alerts"]:
        sym = alert["symbol"]
        if sym not in analyses_by_sym:
            mkt = fetch_market_data(sym, bars=200, mode=mode)
            analyses_by_sym[sym] = analyze_stock(compute_indicators(mkt["df"]))
        analysis = analyses_by_sym[sym]
        triggered = _evaluate_alert(alert, analysis)
        if triggered:
            triggered_count += 1
        evaluated_alerts.append(
            {
                **alert,
                "rule_label": RULE_LABELS.get(alert["rule"], alert["rule"]),
                "triggered": triggered,
                "current_price": analysis["latest"]["close"],
                "current_rsi14": analysis["latest"]["rsi14"],
                "current_score": analysis["quant_score"]["total"],
            }
        )

    return {
        "rows": rows,
        "alerts": evaluated_alerts,
        "triggered_count": triggered_count,
    }
