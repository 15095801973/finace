"""QuantPulse 股市指标追踪分析预测平台 - HTTP API & Static Server."""

from __future__ import annotations

import json
import mimetypes
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from core.analyzer import analyze_stock
from core.backtester import compare_strategies, run_backtest
from core.indicators import compute_indicators, serialize_ohlcv_indicators
from core.market_data import fetch_market_data, register_custom_csv, search_symbols
from core.predictor import predict_stock
from core.watchlist import (
    add_alert,
    add_symbol,
    delete_alert,
    get_watchlist,
    remove_symbol,
    scan_watchlist,
    toggle_alert,
)

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"


def _get_query_param(params: dict[str, list[str]], key: str, default: str) -> str:
    vals = params.get(key)
    return vals[0] if vals and vals[0] != "" else default


class QuantHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Clean concise server logging
        sys.stdout.write(f"[API] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()

    @staticmethod
    def _json_default(obj: Any) -> Any:
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            val = float(obj)
            if np.isnan(val) or np.isinf(val):
                return None
            return val
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            default=QuantHTTPHandler._json_default,
        ).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
            return
        mime, _ = mimetypes.guess_type(str(file_path))
        content_type = mime or "application/octet-stream"
        if content_type.startswith("text/") or content_type in ("application/javascript", "application/json"):
            content_type += "; charset=utf-8"
        data = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 5 * 1024 * 1024))
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        try:
            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "app": "QuantPulse"})
                return

            if path == "/api/search":
                q = _get_query_param(params, "q", "")
                self._send_json(HTTPStatus.OK, {"results": search_symbols(q)})
                return

            if path == "/api/analyze":
                symbol = _get_query_param(params, "symbol", "600519.SS")
                bars = int(_get_query_param(params, "bars", "600"))
                horizon = int(_get_query_param(params, "horizon", "10"))
                mode = _get_query_param(params, "mode", "auto")

                mkt = fetch_market_data(symbol, bars=bars, mode=mode)
                df_ind = compute_indicators(mkt["df"])
                analysis = analyze_stock(df_ind)
                prediction = predict_stock(df_ind, horizon=horizon)
                candles = serialize_ohlcv_indicators(df_ind, max_rows=320)

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "meta": {
                            "symbol": mkt["symbol"],
                            "name": mkt["name"],
                            "market": mkt["market"],
                            "currency": mkt["currency"],
                            "sector": mkt["sector"],
                            "source": mkt["source"],
                            "is_simulated": mkt["is_simulated"],
                            "total_bars": len(df_ind),
                        },
                        "analysis": analysis,
                        "prediction": prediction,
                        "candles": candles,
                    },
                )
                return

            if path == "/api/backtest":
                symbol = _get_query_param(params, "symbol", "600519.SS")
                strategy = _get_query_param(params, "strategy", "ma_cross")
                capital = float(_get_query_param(params, "capital", "100000"))
                commission = float(_get_query_param(params, "commission", "5"))
                sl = float(_get_query_param(params, "sl", "0"))
                tp = float(_get_query_param(params, "tp", "0"))
                ts = float(_get_query_param(params, "ts", "0"))
                pos_mode = _get_query_param(params, "pos_mode", "signal")
                mode = _get_query_param(params, "mode", "auto")

                mkt = fetch_market_data(symbol, bars=520, mode=mode)
                df_ind = compute_indicators(mkt["df"])
                bt = run_backtest(
                    df_ind,
                    strategy=strategy,
                    initial_capital=capital,
                    commission_bps=commission,
                    stop_loss_pct=sl,
                    take_profit_pct=tp,
                    trailing_stop_pct=ts,
                    position_mode=pos_mode,
                )
                self._send_json(HTTPStatus.OK, {"symbol": mkt["symbol"], "name": mkt["name"], **bt})
                return

            if path == "/api/backtest/compare":
                symbol = _get_query_param(params, "symbol", "600519.SS")
                capital = float(_get_query_param(params, "capital", "100000"))
                commission = float(_get_query_param(params, "commission", "5"))
                sl = float(_get_query_param(params, "sl", "0"))
                tp = float(_get_query_param(params, "tp", "0"))
                ts = float(_get_query_param(params, "ts", "0"))
                pos_mode = _get_query_param(params, "pos_mode", "signal")
                mode = _get_query_param(params, "mode", "auto")

                mkt = fetch_market_data(symbol, bars=520, mode=mode)
                df_ind = compute_indicators(mkt["df"])
                ranked = compare_strategies(
                    df_ind,
                    initial_capital=capital,
                    commission_bps=commission,
                    stop_loss_pct=sl,
                    take_profit_pct=tp,
                    trailing_stop_pct=ts,
                    position_mode=pos_mode,
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"symbol": mkt["symbol"], "name": mkt["name"], "strategies": ranked},
                )
                return

            if path == "/api/watchlist":
                self._send_json(HTTPStatus.OK, get_watchlist())
                return

            if path == "/api/watchlist/scan":
                mode = _get_query_param(params, "mode", "auto")
                self._send_json(HTTPStatus.OK, scan_watchlist(mode=mode))
                return

            # Static file serving
            rel_path = "index.html" if path in ("/", "") else path.lstrip("/")
            target = (STATIC_DIR / rel_path).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
                return
            self._send_file(target)

        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"服务器内部错误: {exc}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()

            if path == "/api/watchlist":
                action = body.get("action", "")
                if action == "add_symbol":
                    self._send_json(HTTPStatus.OK, add_symbol(str(body.get("symbol", ""))))
                elif action == "remove_symbol":
                    self._send_json(HTTPStatus.OK, remove_symbol(str(body.get("symbol", ""))))
                elif action == "add_alert":
                    self._send_json(
                        HTTPStatus.OK,
                        add_alert(
                            symbol=str(body.get("symbol", "")),
                            rule=str(body.get("rule", "score_above")),
                            threshold=float(body.get("threshold", 70)),
                            note=str(body.get("note", "")),
                        ),
                    )
                elif action == "toggle_alert":
                    self._send_json(HTTPStatus.OK, toggle_alert(str(body.get("id", ""))))
                elif action == "delete_alert":
                    self._send_json(HTTPStatus.OK, delete_alert(str(body.get("id", ""))))
                else:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"未知操作: {action}"})
                return

            if path == "/api/upload_csv":
                symbol = str(body.get("symbol", "CUSTOM"))
                name = str(body.get("name", symbol))
                csv_text = str(body.get("csv", ""))
                res = register_custom_csv(symbol=symbol, name=name, csv_text=csv_text)
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"处理请求失败: {exc}"})


def create_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), QuantHTTPHandler)


def main() -> None:
    host = os.environ.get("QUANT_HOST", "127.0.0.1")
    port = int(os.environ.get("QUANT_PORT", "8080"))
    server = create_server(host, port)
    print(f"QuantPulse 股市指标追踪分析预测平台已启动: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭服务器...")
        server.shutdown()


if __name__ == "__main__":
    main()
