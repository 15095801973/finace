"""Automated unit and HTTP handler integration tests for QuantPulse."""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import QuantHTTPHandler
from core.analyzer import analyze_stock
from core.backtester import STRATEGY_CATALOG, run_backtest
from core.indicators import compute_indicators, serialize_ohlcv_indicators
from core.market_data import fetch_market_data, normalize_symbol
from core.predictor import predict_stock


class _FakeSocket:
    """In-memory socket adapter for testing BaseHTTPRequestHandler without TCP ports."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        if "r" in mode:
            return self._rfile
        return self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        pass

    @property
    def raw_response(self) -> bytes:
        return self._wfile.getvalue()


def _dispatch_http(method: str, path: str, body: dict | None = None) -> tuple[int, bytes]:
    payload_bytes = b""
    headers = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
    if body is not None:
        payload_bytes = json.dumps(body).encode("utf-8")
        headers += f"Content-Type: application/json\r\nContent-Length: {len(payload_bytes)}\r\n"
    headers += "Connection: close\r\n\r\n"

    sock = _FakeSocket(headers.encode("utf-8") + payload_bytes)
    QuantHTTPHandler(sock, ("127.0.0.1", 0), None)
    raw = sock.raw_response
    head, _, resp_body = raw.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("utf-8")
    status_code = int(status_line.split(" ")[1])
    return status_code, resp_body


class TestQuantEngine(unittest.TestCase):
    def test_symbol_normalization(self) -> None:
        self.assertEqual(normalize_symbol("600519"), "600519.SS")
        self.assertEqual(normalize_symbol("000001"), "000001.SZ")
        self.assertEqual(normalize_symbol("700"), "0700.HK")
        self.assertEqual(normalize_symbol("nvda"), "NVDA")

    def test_indicators_and_serialization(self) -> None:
        mkt = fetch_market_data("600519.SS", bars=240, mode="simulated")
        df_ind = compute_indicators(mkt["df"])
        for col in ("MA5", "MA20", "BOLL_UPPER", "MACD_DIF", "RSI14", "KDJ_J", "ATR14", "ADX14", "SUPERTREND", "VWAP20"):
            self.assertIn(col, df_ind.columns)

        rows = serialize_ohlcv_indicators(df_ind, max_rows=100)
        self.assertEqual(len(rows), 100)
        dumped = json.dumps(rows, allow_nan=False)
        self.assertTrue(len(dumped) > 100)

    def test_analyzer_and_predictor(self) -> None:
        mkt = fetch_market_data("NVDA", bars=280, mode="simulated")
        df_ind = compute_indicators(mkt["df"])
        analysis = analyze_stock(df_ind)
        score = analysis["quant_score"]["total"]
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 100.0)
        self.assertEqual(len(analysis["quant_score"]["factors"]), 5)

        pred = predict_stock(df_ind, horizon=60)
        self.assertEqual(len(pred["forecast"]), 60)
        self.assertEqual(len(pred["adaptive_weights"]), 4)
        self.assertIn("brier_score", pred["validation"]["horizon_5d"])
        self.assertGreater(len(pred["oos_history"]), 0)
        for pt in pred["forecast"]:
            self.assertLessEqual(pt["lower_95"], pt["lower_80"])
            self.assertLessEqual(pt["lower_80"], pt["predicted_close"])
            self.assertLessEqual(pt["predicted_close"], pt["upper_80"])
            self.assertLessEqual(pt["upper_80"], pt["upper_95"])
            self.assertLessEqual(pt["mc_p10"], pt["mc_p90"])
        self.assertGreater(len(pred["feature_importance"]), 0)

    def test_all_backtest_strategies(self) -> None:
        mkt = fetch_market_data("AAPL", bars=420, mode="simulated")
        df_ind = compute_indicators(mkt["df"])
        self.assertEqual(len(STRATEGY_CATALOG), 8)
        for strat_id in STRATEGY_CATALOG:
            res = run_backtest(
                df_ind,
                strategy=strat_id,
                initial_capital=100000,
                commission_bps=5,
                stop_loss_pct=8,
                take_profit_pct=25,
                trailing_stop_pct=10,
                position_mode="vol_target",
            )
            self.assertEqual(res["strategy"], strat_id)
            self.assertGreater(len(res["equity_curve"]), 50)
            self.assertGreater(res["metrics"]["final_equity"], 0)


class TestHTTPAPI(unittest.TestCase):
    def _get_json(self, path: str) -> dict:
        code, body = _dispatch_http("GET", path)
        self.assertEqual(code, 200, msg=body.decode("utf-8", errors="ignore"))
        return json.loads(body.decode("utf-8"))

    def _post_json(self, path: str, payload: dict) -> dict:
        code, body = _dispatch_http("POST", path, payload)
        self.assertEqual(code, 200, msg=body.decode("utf-8", errors="ignore"))
        return json.loads(body.decode("utf-8"))

    def test_endpoints_end_to_end(self) -> None:
        health = self._get_json("/api/health")
        self.assertEqual(health["status"], "ok")

        search = self._get_json(f"/api/search?q={quote('茅台')}")
        self.assertTrue(any(r["symbol"] == "600519.SS" for r in search["results"]))

        analyze = self._get_json("/api/analyze?symbol=600519.SS&bars=500&horizon=60&mode=simulated")
        self.assertEqual(analyze["meta"]["symbol"], "600519.SS")
        self.assertEqual(len(analyze["prediction"]["forecast"]), 60)

        for strat_id in STRATEGY_CATALOG:
            bt = self._get_json(
                f"/api/backtest?symbol=600519.SS&strategy={strat_id}&sl=8&tp=25&ts=10&pos_mode=vol_target&mode=simulated"
            )
            self.assertEqual(bt["strategy"], strat_id)
            self.assertIsInstance(bt["metrics"]["open_position"], bool)

        cmp_res = self._get_json("/api/backtest/compare?symbol=600519.SS&sl=8&tp=25&ts=10&mode=simulated")
        self.assertEqual(len(cmp_res["strategies"]), 8)

        scan = self._get_json("/api/watchlist/scan?mode=simulated")
        self.assertGreaterEqual(len(scan["rows"]), 1)

        # Static HTML, CSS, JS check
        code, html_bytes = _dispatch_http("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn("QuantPulse", html_bytes.decode("utf-8"))

        code_js, js_bytes = _dispatch_http("GET", "/js/charts.js")
        self.assertEqual(code_js, 200)
        self.assertIn("MarketChart", js_bytes.decode("utf-8"))

        # CSV upload & subsequent analysis check
        lines = ["date,open,high,low,close,volume"]
        price = 100.0
        for i in range(60):
            if i < 28:
                day = f"2026-01-{i + 1:02d}"
            elif i < 56:
                day = f"2026-02-{i - 27:02d}"
            else:
                day = f"2026-03-{i - 55:02d}"
            price = round(price * (1.003 if i % 3 else 0.996), 2)
            lines.append(f"{day},{price},{round(price*1.01,2)},{round(price*0.99,2)},{price},500000")
        up = self._post_json("/api/upload_csv", {"symbol": "TESTCSV", "name": "测试CSV", "csv": "\n".join(lines)})
        self.assertEqual(up["symbol"], "TESTCSV")

        csv_analyze = self._get_json("/api/analyze?symbol=TESTCSV&horizon=5")
        self.assertEqual(csv_analyze["meta"]["source"], "csv_upload")
        self.assertEqual(len(csv_analyze["prediction"]["forecast"]), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
