"""Multi-source market data fetcher with live APIs, CSV import, and realistic offline fallback."""

from __future__ import annotations

import hashlib
import io
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests


@dataclass(frozen=True)
class SymbolMeta:
    symbol: str
    name: str
    market: str  # "CN", "US", "HK"
    currency: str
    base_price: float
    annual_drift: float
    annual_vol: float
    sector: str


POPULAR_SYMBOLS: dict[str, SymbolMeta] = {
    "000001.SS": SymbolMeta("000001.SS", "上证指数", "CN", "CNY", 3400.0, 0.06, 0.18, "宽基指数"),
    "000016.SS": SymbolMeta("000016.SS", "上证50", "CN", "CNY", 2700.0, 0.06, 0.19, "宽基指数"),
    "000300.SS": SymbolMeta("000300.SS", "沪深300指数", "CN", "CNY", 3950.0, 0.07, 0.20, "宽基指数"),
    "000680.SS": SymbolMeta("000680.SS", "科创综指", "CN", "CNY", 1150.0, 0.09, 0.28, "宽基指数"),
    "000688.SS": SymbolMeta("000688.SS", "科创50", "CN", "CNY", 1050.0, 0.10, 0.30, "宽基指数"),
    "000698.SS": SymbolMeta("000698.SS", "科创100", "CN", "CNY", 1200.0, 0.09, 0.32, "宽基指数"),
    "399001.SZ": SymbolMeta("399001.SZ", "深证成指", "CN", "CNY", 10800.0, 0.07, 0.22, "宽基指数"),
    "399006.SZ": SymbolMeta("399006.SZ", "创业板指", "CN", "CNY", 2200.0, 0.09, 0.28, "宽基指数"),
    "600519.SS": SymbolMeta("600519.SS", "贵州茅台", "CN", "CNY", 1520.0, 0.11, 0.26, "消费白酒"),
    "300750.SZ": SymbolMeta("300750.SZ", "宁德时代", "CN", "CNY", 258.0, 0.16, 0.38, "新能源电池"),
    "000001.SZ": SymbolMeta("000001.SZ", "平安银行", "CN", "CNY", 11.4, 0.06, 0.24, "银行金融"),
    "601318.SS": SymbolMeta("601318.SS", "中国平安", "CN", "CNY", 54.2, 0.08, 0.27, "保险金融"),
    "002594.SZ": SymbolMeta("002594.SZ", "比亚迪", "CN", "CNY", 292.0, 0.18, 0.36, "新能源汽车"),
    "600036.SS": SymbolMeta("600036.SS", "招商银行", "CN", "CNY", 37.8, 0.09, 0.25, "银行金融"),
    "AAPL": SymbolMeta("AAPL", "Apple Inc.", "US", "USD", 232.0, 0.16, 0.25, "科技硬件"),
    "NVDA": SymbolMeta("NVDA", "NVIDIA Corp.", "US", "USD", 138.0, 0.30, 0.48, "AI半导体"),
    "MSFT": SymbolMeta("MSFT", "Microsoft Corp.", "US", "USD", 435.0, 0.18, 0.24, "云计算AI"),
    "TSLA": SymbolMeta("TSLA", "Tesla Inc.", "US", "USD", 345.0, 0.22, 0.54, "智能电车"),
    "SPY": SymbolMeta("SPY", "SPDR S&P 500 ETF", "US", "USD", 598.0, 0.11, 0.16, "美股指数"),
    "0700.HK": SymbolMeta("0700.HK", "腾讯控股", "HK", "HKD", 418.0, 0.14, 0.34, "互联网平台"),
    "9988.HK": SymbolMeta("9988.HK", "阿里巴巴-W", "HK", "HKD", 88.5, 0.12, 0.38, "电商云服务"),
}

_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[str, int, str], tuple[float, dict[str, Any]]] = {}
_CACHE_TTL_SECONDS = 90.0

_CUSTOM_DATASETS: dict[str, dict[str, Any]] = {}

# 同花顺指数代码 -> 内部标准代码 (数据源为东方财富/Yahoo，无法直接识别 1A/1B 前缀)
_TONGHUASHUN_INDEX_MAP: dict[str, str] = {
    "1A0001": "000001.SS",  # 上证指数
    "1B0016": "000016.SS",  # 上证50
    "1B0300": "000300.SS",  # 沪深300
    "1B0680": "000680.SS",  # 科创综指
    "1B0688": "000688.SS",  # 科创50
    "1B0698": "000698.SS",  # 科创100
}
_STANDARD_TO_TONGHUASHUN: dict[str, str] = {v: k for k, v in _TONGHUASHUN_INDEX_MAP.items()}


def normalize_symbol(raw: str) -> str:
    """Normalize user-entered ticker into standard format."""
    sym = (raw or "").strip().upper()
    if not sym:
        return "600519.SS"
    mapped = _TONGHUASHUN_INDEX_MAP.get(sym)
    if mapped:
        return mapped
    if sym.isdigit() and len(sym) == 6:
        if sym.startswith(("6", "9", "5")):
            return f"{sym}.SS"
        return f"{sym}.SZ"
    if sym.isdigit() and len(sym) in (3, 4, 5):
        return f"{sym.zfill(4)}.HK"
    if sym.endswith(".SH"):
        return sym[:-3] + ".SS"
    return sym


def infer_meta(symbol: str) -> SymbolMeta:
    """Return metadata for known or arbitrary symbols."""
    sym = normalize_symbol(symbol)
    if sym in POPULAR_SYMBOLS:
        return POPULAR_SYMBOLS[sym]

    seed_int = int(hashlib.sha256(sym.encode("utf-8")).hexdigest()[:8], 16)
    base_price = round(15.0 + (seed_int % 280) + ((seed_int >> 8) % 99) / 100.0, 2)
    if sym.endswith(".SS") or sym.endswith(".SZ"):
        market, currency = "CN", "CNY"
    elif sym.endswith(".HK"):
        market, currency = "HK", "HKD"
    else:
        market, currency = "US", "USD"

    return SymbolMeta(
        symbol=sym,
        name=sym,
        market=market,
        currency=currency,
        base_price=base_price,
        annual_drift=0.08 + ((seed_int % 15) / 100.0),
        annual_vol=0.22 + (((seed_int >> 4) % 25) / 100.0),
        sector="自定义标的",
    )


def search_symbols(query: str) -> list[dict[str, Any]]:
    """Search known symbols by ticker, Chinese/English name, or sector."""
    q = (query or "").strip().lower()
    canonical_q = _TONGHUASHUN_INDEX_MAP.get(q.upper(), q)
    results = []
    for meta in POPULAR_SYMBOLS.values():
        hay = f"{meta.symbol} {meta.name} {meta.sector} {meta.market}".lower()
        ths_code = _STANDARD_TO_TONGHUASHUN.get(meta.symbol, "")
        if not q or q in hay or canonical_q.lower() == meta.symbol.lower() or q == ths_code.lower():
            results.append(
                {
                    "symbol": meta.symbol,
                    "name": meta.name,
                    "market": meta.market,
                    "currency": meta.currency,
                    "sector": meta.sector,
                }
            )
    for sym, payload in _CUSTOM_DATASETS.items():
        if not q or q in sym.lower() or q in payload["meta"]["name"].lower():
            results.append(payload["meta"])
    return results[:20]


def _to_eastmoney_secid(symbol: str) -> str | None:
    sym = normalize_symbol(symbol)
    if sym.endswith(".SS"):
        code = sym[:-3]
        return f"1.{code}"
    if sym.endswith(".SZ"):
        code = sym[:-3]
        return f"0.{code}"
    if sym.endswith(".HK"):
        code = sym[:-3].zfill(5)
        return f"116.{code}"
    return None


def _fetch_eastmoney(symbol: str, bars: int) -> tuple[pd.DataFrame, str] | None:
    secid = _to_eastmoney_secid(symbol)
    if not secid:
        return None
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        "secid": secid,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
        "klt": "101",  # daily
        "fqt": "1",    # forward adjusted
        "lmt": str(max(bars, 260)),
        "end": "20500101",
    }
    try:
        resp = requests.get(
            url,
            params=params,
            timeout=3.5,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        if resp.status_code != 200:
            return None
        payload = resp.json()
        data = payload.get("data") or {}
        klines = data.get("klines") or []
        if len(klines) < 40:
            return None
        rows = []
        for item in klines[-bars:]:
            parts = item.split(",")
            if len(parts) < 6:
                continue
            rows.append(
                {
                    "date": parts[0],
                    "open": float(parts[1]),
                    "close": float(parts[2]),
                    "high": float(parts[3]),
                    "low": float(parts[4]),
                    "volume": float(parts[5]),
                }
            )
        if len(rows) < 40:
            return None
        df = pd.DataFrame(rows)
        name = str(data.get("name") or symbol)
        return df, name
    except Exception:
        return None


def _fetch_yahoo(symbol: str, bars: int) -> tuple[pd.DataFrame, str] | None:
    sym = normalize_symbol(symbol)
    range_str = "2y" if bars <= 480 else "5y"
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
    params = {"interval": "1d", "range": range_str}
    try:
        resp = requests.get(
            url,
            params=params,
            timeout=3.5,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        if resp.status_code != 200:
            return None
        payload = resp.json()
        result = (payload.get("chart") or {}).get("result")
        if not result:
            return None
        res0 = result[0]
        timestamps = res0.get("timestamp") or []
        quote = ((res0.get("indicators") or {}).get("quote") or [{}])[0]
        opens = quote.get("open") or []
        highs = quote.get("high") or []
        lows = quote.get("low") or []
        closes = quote.get("close") or []
        vols = quote.get("volume") or []
        rows = []
        for ts, o, h, l, c, v in zip(timestamps, opens, highs, lows, closes, vols):
            if None in (o, h, l, c):
                continue
            dt_str = datetime.utcfromtimestamp(int(ts)).strftime("%Y-%m-%d")
            rows.append(
                {
                    "date": dt_str,
                    "open": float(o),
                    "high": float(h),
                    "low": float(l),
                    "close": float(c),
                    "volume": float(v or 0.0),
                }
            )
        if len(rows) < 40:
            return None
        df = pd.DataFrame(rows[-bars:])
        meta_info = res0.get("meta") or {}
        name = str(meta_info.get("shortName") or meta_info.get("symbol") or sym)
        return df, name
    except Exception:
        return None


def _generate_simulated_ohlcv(meta: SymbolMeta, bars: int) -> pd.DataFrame:
    """Generate deterministic, realistic OHLCV series with regime shifts & vol clustering."""
    seed_bytes = hashlib.sha256(f"{meta.symbol}:v2".encode("utf-8")).digest()
    seed = int.from_bytes(seed_bytes[:8], "big")
    rng = np.random.default_rng(seed)

    # Generate trading dates ending at latest weekday <= today
    end_dt = datetime.now().date()
    while end_dt.weekday() >= 5:
        end_dt -= timedelta(days=1)

    dates: list[str] = []
    cur = end_dt
    while len(dates) < bars:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y-%m-%d"))
        cur -= timedelta(days=1)
    dates.reverse()

    dt = 1.0 / 252.0
    base_sigma = meta.annual_vol * np.sqrt(dt)
    base_mu = meta.annual_drift * dt

    # Simulate multi-regime drift + GARCH-like volatility clustering + cyclical wave
    n = bars
    regimes = np.zeros(n)
    cur_reg = rng.choice([-0.8, 0.0, 1.0])
    for i in range(n):
        if rng.random() < 0.035:
            cur_reg = rng.choice([-1.1, -0.2, 0.5, 1.3], p=[0.2, 0.25, 0.3, 0.25])
        regimes[i] = cur_reg

    vol_series = np.full(n, base_sigma)
    returns = np.zeros(n)
    for i in range(1, n):
        shock = rng.standard_t(df=6) * 0.85
        vol_series[i] = np.sqrt(
            0.08 * (base_sigma ** 2)
            + 0.80 * (vol_series[i - 1] ** 2)
            + 0.12 * (returns[i - 1] ** 2)
        )
        cycle = 0.0012 * np.sin(2.0 * np.pi * i / 42.0)
        returns[i] = base_mu + 0.0009 * regimes[i] + cycle + vol_series[i] * shock

    # Anchor final price near meta.base_price so prices look authentic
    raw_closes = np.exp(np.cumsum(returns))
    scale = meta.base_price / raw_closes[-1]
    closes = raw_closes * scale

    opens = np.empty(n)
    highs = np.empty(n)
    lows = np.empty(n)
    volumes = np.empty(n)

    base_vol_shares = 2_500_000.0 if meta.base_price < 50 else (
        650_000.0 if meta.base_price < 400 else 180_000.0
    )

    for i in range(n):
        prev_c = closes[i - 1] if i > 0 else closes[0] * (1.0 - returns[0])
        gap = rng.normal(0.0, vol_series[i] * 0.28)
        o = prev_c * (1.0 + gap)
        c = closes[i]
        wick_up = abs(rng.normal(0.0, vol_series[i] * 0.65)) * max(o, c)
        wick_dn = abs(rng.normal(0.0, vol_series[i] * 0.65)) * min(o, c)
        h = max(o, c) + wick_up
        l = max(0.01, min(o, c) - wick_dn)

        opens[i] = round(float(o), 2)
        highs[i] = round(float(h), 2)
        lows[i] = round(float(l), 2)
        closes[i] = round(float(c), 2)

        vol_mult = 1.0 + 3.2 * min(abs(returns[i]) / max(base_sigma, 1e-6), 3.0) * 0.35
        volumes[i] = round(float(base_vol_shares * vol_mult * rng.uniform(0.65, 1.55)), 0)

    return pd.DataFrame(
        {
            "date": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )


def register_custom_csv(symbol: str, name: str, csv_text: str) -> dict[str, Any]:
    """Parse user-uploaded OHLCV CSV and store in memory."""
    sym = normalize_symbol(symbol)
    df = pd.read_csv(io.StringIO(csv_text))
    col_map = {c.strip().lower(): c for c in df.columns}
    required = ["date", "open", "high", "low", "close"]
    for req in required:
        if req not in col_map:
            raise ValueError(f"CSV 缺少必需列: {req} (需包含 date, open, high, low, close)")

    clean = pd.DataFrame(
        {
            "date": pd.to_datetime(df[col_map["date"]]).dt.strftime("%Y-%m-%d"),
            "open": pd.to_numeric(df[col_map["open"]], errors="coerce"),
            "high": pd.to_numeric(df[col_map["high"]], errors="coerce"),
            "low": pd.to_numeric(df[col_map["low"]], errors="coerce"),
            "close": pd.to_numeric(df[col_map["close"]], errors="coerce"),
            "volume": pd.to_numeric(
                df[col_map["volume"]] if "volume" in col_map else 1_000_000,
                errors="coerce",
            ).fillna(1_000_000),
        }
    ).dropna()

    clean = clean.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    if len(clean) < 40:
        raise ValueError("CSV 有效交易日行数不足 40 行，无法计算完整技术指标与预测模型。")

    meta = {
        "symbol": sym,
        "name": name.strip() or sym,
        "market": "CSV",
        "currency": "CNY" if sym.endswith((".SS", ".SZ")) else "USD",
        "sector": "用户导入数据",
    }
    _CUSTOM_DATASETS[sym] = {"df": clean, "meta": meta}

    # Invalidate cache for this symbol
    with _CACHE_LOCK:
        for key in list(_CACHE.keys()):
            if key[0] == sym:
                _CACHE.pop(key, None)

    return {"symbol": sym, "rows": len(clean), "meta": meta}


def fetch_market_data(
    symbol: str,
    bars: int = 600,
    mode: str = "auto",
) -> dict[str, Any]:
    """Fetch OHLCV dataframe + metadata. mode in ('auto', 'live', 'simulated')."""
    sym = normalize_symbol(symbol)
    bars = max(120, min(int(bars), 1500))
    mode = mode if mode in ("auto", "live", "simulated") else "auto"

    if sym in _CUSTOM_DATASETS:
        custom = _CUSTOM_DATASETS[sym]
        df = custom["df"].tail(bars).reset_index(drop=True).copy()
        return {
            "df": df,
            "symbol": sym,
            "name": custom["meta"]["name"],
            "market": custom["meta"]["market"],
            "currency": custom["meta"]["currency"],
            "sector": custom["meta"]["sector"],
            "source": "csv_upload",
            "is_simulated": False,
        }

    cache_key = (sym, bars, mode)
    now = time.time()
    with _CACHE_LOCK:
        cached = _CACHE.get(cache_key)
        if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
            payload = dict(cached[1])
            payload["df"] = cached[1]["df"].copy()
            return payload

    meta = infer_meta(sym)
    df: pd.DataFrame | None = None
    live_name: str | None = None
    source = "simulated"

    if mode in ("auto", "live"):
        em = _fetch_eastmoney(sym, bars)
        if em is not None:
            df, live_name = em
            source = "live_eastmoney"
        else:
            yh = _fetch_yahoo(sym, bars)
            if yh is not None:
                df, live_name = yh
                source = "live_yahoo"

    if df is None:
        if mode == "live":
            # Still fall back cleanly while flagging fallback source
            source = "simulated_fallback"
        df = _generate_simulated_ohlcv(meta, bars)

    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    # Keep canonical name for curated Chinese symbols if live returns uppercase/short
    display_name = meta.name if sym in POPULAR_SYMBOLS else (live_name or meta.name)

    result = {
        "df": df,
        "symbol": sym,
        "name": display_name,
        "market": meta.market,
        "currency": meta.currency,
        "sector": meta.sector,
        "source": source,
        "is_simulated": source.startswith("simulated"),
    }
    with _CACHE_LOCK:
        _CACHE[cache_key] = (now, {**result, "df": df.copy()})
    return result
