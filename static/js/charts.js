/**
 * QuantPulse High-DPI Financial Canvas Charts
 * Zero external dependencies: Candlestick + Overlays + Sub-Charts + Prediction Fan + Equity Curve
 */
(function (global) {
  "use strict";

  function getColors() {
    const style = getComputedStyle(document.body);
    return {
      up: style.getPropertyValue("--up").trim() || "#ef4444",
      down: style.getPropertyValue("--down").trim() || "#10b981",
      bg: "#0b101b",
      grid: "rgba(148, 163, 184, 0.08)",
      axisText: "#8b9bb4",
      crosshair: "rgba(148, 163, 184, 0.45)",
      ma5: "#f59e0b",
      ma20: "#3b82f6",
      ma60: "#a855f7",
      boll: "#06b6d4",
      vwap: "#eab308",
      predLine: "#f472b6",
    };
  }

  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(200, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function fmtNum(v, digits = 2) {
    if (v === null || v === undefined || Number.isNaN(v)) return "--";
    return Number(v).toFixed(digits);
  }

  function drawLineSeries(ctx, points, xFn, yFn, color, width = 1.5, dashed = false) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < points.length; i++) {
      const val = points[i];
      if (val === null || val === undefined || Number.isNaN(val)) {
        started = false;
        continue;
      }
      const x = xFn(i);
      const y = yFn(val);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  class MarketChart {
    constructor(canvas, hudEl) {
      this.canvas = canvas;
      this.hudEl = hudEl;
      this.candles = [];
      this.forecast = [];
      this.levels = null;
      this.overlays = { ma: true, boll: false, supertrend: false, vwap: false, levels: false, forecast: true };
      this.subMode = "MACD";
      this.viewCount = 90;
      this.viewOffset = 0; // bars from right
      this.hoverIdx = null;
      this.dragging = false;
      this.dragStartX = 0;
      this.dragStartOffset = 0;
      this._bindEvents();
    }

    _bindEvents() {
      this.canvas.addEventListener("mousemove", (e) => {
        const rect = this.canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        if (this.dragging) {
          const dx = x - this.dragStartX;
          const totalSlots = this._visibleCountWithForecast();
          const pxPerBar = Math.max(4, (rect.width - 78) / Math.max(totalSlots, 1));
          const deltaBars = Math.round(dx / pxPerBar);
          const maxOff = Math.max(0, this.candles.length - 25);
          this.viewOffset = Math.max(0, Math.min(maxOff, this.dragStartOffset + deltaBars));
          this.draw();
          return;
        }
        this._updateHover(x, rect.width);
      });

      this.canvas.addEventListener("mousedown", (e) => {
        const rect = this.canvas.getBoundingClientRect();
        this.dragging = true;
        this.dragStartX = e.clientX - rect.left;
        this.dragStartOffset = this.viewOffset;
      });

      window.addEventListener("mouseup", () => {
        this.dragging = false;
      });

      this.canvas.addEventListener("mouseleave", () => {
        this.hoverIdx = null;
        this.draw();
      });

      this.canvas.addEventListener(
        "wheel",
        (e) => {
          e.preventDefault();
          const delta = e.deltaY > 0 ? 10 : -10;
          this.viewCount = Math.max(30, Math.min(this.candles.length, this.viewCount + delta));
          this.draw();
        },
        { passive: false }
      );
    }

    setData(candles, forecast, levels) {
      this.candles = candles || [];
      this.forecast = forecast || [];
      this.levels = levels || null;
      this.viewCount = Math.min(95, Math.max(35, this.candles.length));
      this.viewOffset = 0;
      this.hoverIdx = null;
      this.draw();
    }

    setOptions({ overlays, subMode }) {
      if (overlays) this.overlays = { ...this.overlays, ...overlays };
      if (subMode) this.subMode = subMode;
      this.draw();
    }

    resetZoom() {
      this.viewCount = Math.min(95, Math.max(35, this.candles.length));
      this.viewOffset = 0;
      this.draw();
    }

    _getSlice() {
      const n = this.candles.length;
      const end = Math.max(10, n - this.viewOffset);
      const start = Math.max(0, end - this.viewCount);
      const hist = this.candles.slice(start, end);
      const showFc = this.overlays.forecast && this.viewOffset === 0 && this.forecast.length > 0;
      const fc = showFc ? this.forecast : [];
      return { hist, fc };
    }

    _visibleCountWithForecast() {
      const { hist, fc } = this._getSlice();
      return hist.length + fc.length;
    }

    _updateHover(mouseX, width) {
      const padL = 12;
      const padR = 66;
      const plotW = width - padL - padR;
      const { hist, fc } = this._getSlice();
      const total = hist.length + fc.length;
      if (total <= 0) return;
      const step = plotW / total;
      const idx = Math.floor((mouseX - padL) / step);
      if (idx >= 0 && idx < total) {
        this.hoverIdx = idx;
      } else {
        this.hoverIdx = null;
      }
      this.draw();
    }

    draw() {
      const { ctx, w, h } = setupCanvas(this.canvas);
      const C = getColors();
      ctx.fillStyle = C.bg;
      ctx.fillRect(0, 0, w, h);

      const { hist, fc } = this._getSlice();
      if (!hist.length) return;

      const padL = 12;
      const padR = 66;
      const padT = 14;
      const padB = 24;
      const plotW = w - padL - padR;

      const mainH = Math.floor((h - padT - padB) * 0.58);
      const volTop = padT + mainH + 10;
      const volH = Math.floor((h - padT - padB) * 0.14);
      const subTop = volTop + volH + 16;
      const subH = Math.max(60, h - padB - subTop);

      const totalBars = hist.length + fc.length;
      const step = plotW / totalBars;
      const xAt = (i) => padL + (i + 0.5) * step;

      // Compute price domain across visible candles + active overlays + forecast
      let minP = Infinity;
      let maxP = -Infinity;
      for (const d of hist) {
        if (d.low < minP) minP = d.low;
        if (d.high > maxP) maxP = d.high;
        if (this.overlays.boll) {
          if (d.BOLL_LOWER != null) minP = Math.min(minP, d.BOLL_LOWER);
          if (d.BOLL_UPPER != null) maxP = Math.max(maxP, d.BOLL_UPPER);
        }
        if (this.overlays.ma) {
          if (d.MA60 != null) {
            minP = Math.min(minP, d.MA60);
            maxP = Math.max(maxP, d.MA60);
          }
        }
      }
      for (const f of fc) {
        minP = Math.min(minP, f.lower_80);
        maxP = Math.max(maxP, f.upper_80);
      }
      if (!Number.isFinite(minP) || !Number.isFinite(maxP) || minP === maxP) {
        minP = hist[0].low * 0.95;
        maxP = hist[0].high * 1.05;
      }
      const pMargin = (maxP - minP) * 0.08;
      minP -= pMargin;
      maxP += pMargin;
      const yPrice = (p) => padT + ((maxP - p) / (maxP - minP)) * mainH;

      // Grid lines & price axis labels
      ctx.strokeStyle = C.grid;
      ctx.lineWidth = 1;
      ctx.fillStyle = C.axisText;
      ctx.font = "11px Consolas, monospace";
      ctx.textAlign = "left";
      for (let g = 0; g <= 4; g++) {
        const y = padT + (mainH / 4) * g;
        const val = maxP - ((maxP - minP) / 4) * g;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(w - padR, y);
        ctx.stroke();
        ctx.fillText(fmtNum(val, 2), w - padR + 6, y + 4);
      }

      // Vertical separator between history and forecast
      if (fc.length > 0) {
        const sepX = padL + hist.length * step;
        ctx.save();
        ctx.fillStyle = "rgba(244, 114, 182, 0.04)";
        ctx.fillRect(sepX, padT, w - padR - sepX, mainH);
        ctx.strokeStyle = "rgba(244, 114, 182, 0.35)";
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(sepX, padT);
        ctx.lineTo(sepX, padT + mainH);
        ctx.stroke();
        ctx.restore();
      }

      // Optional Pivot / Support & Resistance lines
      if (this.overlays.levels && this.levels) {
        const lvlEntries = [
          { label: "R1", val: this.levels.pivot.R1, color: "rgba(239,68,68,0.6)" },
          { label: "P", val: this.levels.pivot.P, color: "rgba(245,158,11,0.65)" },
          { label: "S1", val: this.levels.pivot.S1, color: "rgba(16,185,129,0.6)" },
        ];
        ctx.save();
        ctx.font = "10px Consolas, monospace";
        for (const lv of lvlEntries) {
          if (lv.val >= minP && lv.val <= maxP) {
            const ly = yPrice(lv.val);
            ctx.strokeStyle = lv.color;
            ctx.setLineDash([3, 3]);
            ctx.beginPath();
            ctx.moveTo(padL, ly);
            ctx.lineTo(w - padR, ly);
            ctx.stroke();
            ctx.fillStyle = lv.color;
            ctx.fillText(`${lv.label} ${fmtNum(lv.val)}`, padL + 4, ly - 3);
          }
        }
        ctx.restore();
      }

      // Draw Candlesticks
      const candleW = Math.max(2, Math.min(14, step * 0.68));
      for (let i = 0; i < hist.length; i++) {
        const d = hist[i];
        const x = xAt(i);
        const isUp = d.close >= d.open;
        const col = isUp ? C.up : C.down;
        ctx.strokeStyle = col;
        ctx.fillStyle = col;

        // Wick
        ctx.beginPath();
        ctx.moveTo(x, yPrice(d.high));
        ctx.lineTo(x, yPrice(d.low));
        ctx.stroke();

        // Body
        const yO = yPrice(d.open);
        const yC = yPrice(d.close);
        const top = Math.min(yO, yC);
        const bodyH = Math.max(1.5, Math.abs(yO - yC));
        ctx.fillRect(x - candleW / 2, top, candleW, bodyH);
      }

      // Overlays
      if (this.overlays.ma) {
        drawLineSeries(ctx, hist.map((d) => d.MA5), xAt, yPrice, C.ma5, 1.3);
        drawLineSeries(ctx, hist.map((d) => d.MA20), xAt, yPrice, C.ma20, 1.4);
        drawLineSeries(ctx, hist.map((d) => d.MA60), xAt, yPrice, C.ma60, 1.4);
      }
      if (this.overlays.boll) {
        drawLineSeries(ctx, hist.map((d) => d.BOLL_UPPER), xAt, yPrice, C.boll, 1.2, true);
        drawLineSeries(ctx, hist.map((d) => d.BOLL_MID), xAt, yPrice, C.boll, 1.1);
        drawLineSeries(ctx, hist.map((d) => d.BOLL_LOWER), xAt, yPrice, C.boll, 1.2, true);
      }
      if (this.overlays.vwap) {
        drawLineSeries(ctx, hist.map((d) => d.VWAP20), xAt, yPrice, C.vwap, 1.4);
      }
      if (this.overlays.supertrend) {
        for (let i = 1; i < hist.length; i++) {
          const prev = hist[i - 1];
          const cur = hist[i];
          if (prev.SUPERTREND == null || cur.SUPERTREND == null) continue;
          ctx.strokeStyle = cur.SUPERTREND_DIR === 1 ? "#10b981" : "#ef4444";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(xAt(i - 1), yPrice(prev.SUPERTREND));
          ctx.lineTo(xAt(i), yPrice(cur.SUPERTREND));
          ctx.stroke();
        }
      }

      // Forecast Extension on Main Chart
      if (fc.length > 0) {
        const lastHistIdx = hist.length - 1;
        const lastHistClose = hist[lastHistIdx].close;
        // 80% shaded ribbon
        ctx.save();
        ctx.fillStyle = "rgba(244, 114, 182, 0.16)";
        ctx.beginPath();
        ctx.moveTo(xAt(lastHistIdx), yPrice(lastHistClose));
        for (let j = 0; j < fc.length; j++) {
          ctx.lineTo(xAt(hist.length + j), yPrice(fc[j].upper_80));
        }
        for (let j = fc.length - 1; j >= 0; j--) {
          ctx.lineTo(xAt(hist.length + j), yPrice(fc[j].lower_80));
        }
        ctx.closePath();
        ctx.fill();

        // Center predicted path
        ctx.strokeStyle = C.predLine;
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        ctx.moveTo(xAt(lastHistIdx), yPrice(lastHistClose));
        for (let j = 0; j < fc.length; j++) {
          ctx.lineTo(xAt(hist.length + j), yPrice(fc[j].predicted_close));
        }
        ctx.stroke();
        ctx.restore();
      }

      // Volume Pane
      const maxVol = Math.max(1, ...hist.map((d) => d.volume || 0));
      for (let i = 0; i < hist.length; i++) {
        const d = hist[i];
        const vh = ((d.volume || 0) / maxVol) * volH;
        ctx.fillStyle = d.close >= d.open ? "rgba(239, 68, 68, 0.45)" : "rgba(16, 185, 129, 0.45)";
        if (document.body.classList.contains("scheme-us")) {
          ctx.fillStyle = d.close >= d.open ? "rgba(16, 185, 129, 0.45)" : "rgba(239, 68, 68, 0.45)";
        }
        ctx.fillRect(xAt(i) - candleW / 2, volTop + volH - vh, candleW, vh);
      }

      // Sub-Chart Pane (MACD / RSI / KDJ / ATR)
      ctx.strokeStyle = C.grid;
      ctx.strokeRect(padL, subTop, plotW, subH);
      ctx.fillStyle = C.axisText;
      ctx.font = "11px Consolas, monospace";
      ctx.fillText(this.subMode, padL + 6, subTop + 13);

      this._drawSubChart(ctx, hist, xAt, candleW, subTop, subH, w - padR + 6, C);

      // X-Axis Dates
      const allDates = [...hist.map((d) => d.date), ...fc.map((f) => f.date)];
      const tickCount = Math.min(6, allDates.length);
      ctx.fillStyle = C.axisText;
      ctx.textAlign = "center";
      for (let t = 0; t < tickCount; t++) {
        const idx = Math.floor((t / Math.max(1, tickCount - 1)) * (allDates.length - 1));
        ctx.fillText(allDates[idx], xAt(idx), h - 6);
      }

      // Crosshair & HUD
      const activeIdx = this.hoverIdx !== null ? this.hoverIdx : hist.length - 1;
      if (this.hoverIdx !== null) {
        const hx = xAt(this.hoverIdx);
        ctx.save();
        ctx.strokeStyle = C.crosshair;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, padT);
        ctx.lineTo(hx, h - padB);
        ctx.stroke();
        ctx.restore();
      }
      this._updateHud(activeIdx, hist, fc);
    }

    _drawSubChart(ctx, hist, xAt, candleW, subTop, subH, labelX, C) {
      const mode = this.subMode;
      let vals = [];
      if (mode === "MACD") {
        vals = hist.flatMap((d) => [d.MACD_DIF, d.MACD_DEA, d.MACD_HIST]).filter((v) => v != null);
      } else if (mode === "RSI") {
        vals = [0, 100];
      } else if (mode === "KDJ") {
        vals = hist.flatMap((d) => [d.KDJ_K, d.KDJ_D, d.KDJ_J]).filter((v) => v != null);
      } else if (mode === "ATR") {
        vals = hist.map((d) => d.ATR14).filter((v) => v != null);
      } else if (mode === "ADX") {
        vals = hist.flatMap((d) => [d.ADX14, d.PLUS_DI, d.MINUS_DI]).filter((v) => v != null);
      } else if (mode === "OBV") {
        vals = hist.map((d) => d.OBV).filter((v) => v != null);
      }

      if (!vals.length) return;
      let minV = Math.min(...vals);
      let maxV = Math.max(...vals);
      if (minV === maxV) {
        minV -= 1;
        maxV += 1;
      }
      const pad = (maxV - minV) * 0.1;
      if (mode !== "RSI") {
        minV -= pad;
        maxV += pad;
      }
      const ySub = (v) => subTop + ((maxV - v) / (maxV - minV)) * subH;

      ctx.fillStyle = C.axisText;
      ctx.textAlign = "left";
      ctx.fillText(fmtNum(maxV, 2), labelX, subTop + 10);
      ctx.fillText(fmtNum(minV, 2), labelX, subTop + subH);

      if (mode === "MACD") {
        const y0 = ySub(0);
        ctx.strokeStyle = "rgba(148,163,184,0.2)";
        ctx.beginPath();
        ctx.moveTo(12, y0);
        ctx.lineTo(labelX - 6, y0);
        ctx.stroke();

        for (let i = 0; i < hist.length; i++) {
          const hv = hist[i].MACD_HIST;
          if (hv == null) continue;
          const yh = ySub(hv);
          ctx.fillStyle = hv >= 0 ? C.up : C.down;
          ctx.fillRect(xAt(i) - candleW * 0.4, Math.min(y0, yh), Math.max(1.5, candleW * 0.8), Math.max(1, Math.abs(yh - y0)));
        }
        drawLineSeries(ctx, hist.map((d) => d.MACD_DIF), xAt, ySub, "#f59e0b", 1.3);
        drawLineSeries(ctx, hist.map((d) => d.MACD_DEA), xAt, ySub, "#3b82f6", 1.3);
      } else if (mode === "RSI") {
        for (const ref of [30, 70]) {
          const yr = ySub(ref);
          ctx.save();
          ctx.strokeStyle = "rgba(148,163,184,0.28)";
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(12, yr);
          ctx.lineTo(labelX - 6, yr);
          ctx.stroke();
          ctx.restore();
        }
        drawLineSeries(ctx, hist.map((d) => d.RSI6), xAt, ySub, "#f59e0b", 1.2);
        drawLineSeries(ctx, hist.map((d) => d.RSI14), xAt, ySub, "#06b6d4", 1.5);
      } else if (mode === "KDJ") {
        drawLineSeries(ctx, hist.map((d) => d.KDJ_K), xAt, ySub, "#f59e0b", 1.3);
        drawLineSeries(ctx, hist.map((d) => d.KDJ_D), xAt, ySub, "#3b82f6", 1.3);
        drawLineSeries(ctx, hist.map((d) => d.KDJ_J), xAt, ySub, "#a855f7", 1.3);
      } else if (mode === "ATR") {
        drawLineSeries(ctx, hist.map((d) => d.ATR14), xAt, ySub, "#f472b6", 1.5);
      } else if (mode === "ADX") {
        drawLineSeries(ctx, hist.map((d) => d.ADX14), xAt, ySub, "#f59e0b", 1.6);
        drawLineSeries(ctx, hist.map((d) => d.PLUS_DI), xAt, ySub, "#10b981", 1.2);
        drawLineSeries(ctx, hist.map((d) => d.MINUS_DI), xAt, ySub, "#ef4444", 1.2);
      } else if (mode === "OBV") {
        drawLineSeries(ctx, hist.map((d) => d.OBV), xAt, ySub, "#06b6d4", 1.6);
      }
    }

    _updateHud(idx, hist, fc) {
      if (!this.hudEl) return;
      if (idx < hist.length) {
        const d = hist[idx];
        this.hudEl.innerHTML =
          `<b>${d.date}</b> | O:${fmtNum(d.open)} H:${fmtNum(d.high)} L:${fmtNum(d.low)} C:<b>${fmtNum(d.close)}</b>` +
          ` | MA5:${fmtNum(d.MA5)} MA20:${fmtNum(d.MA20)}` +
          ` | RSI14:${fmtNum(d.RSI14, 1)} MACD:${fmtNum(d.MACD_HIST, 3)} KDJ_J:${fmtNum(d.KDJ_J, 1)}`;
      } else {
        const f = fc[idx - hist.length];
        if (f) {
          this.hudEl.innerHTML =
            `<b>[AI预测] ${f.date} (T+${f.step})</b> | 预测价:<b>${fmtNum(f.predicted_close)}</b> (${f.expected_return_pct >= 0 ? "+" : ""}${f.expected_return_pct}%)` +
            ` | 80%区间: [${fmtNum(f.lower_80)} ~ ${fmtNum(f.upper_80)}]`;
        }
      }
    }
  }

  class ForecastFanChart {
    constructor(canvas, hudEl) {
      this.canvas = canvas;
      this.hudEl = hudEl;
      this.hist = [];
      this.forecast = [];
      this.hoverIdx = null;
      this.canvas.addEventListener("mousemove", (e) => {
        const rect = this.canvas.getBoundingClientRect();
        const total = this.hist.length + this.forecast.length;
        if (!total) return;
        const plotW = rect.width - 78;
        const idx = Math.floor(((e.clientX - rect.left - 12) / plotW) * total);
        this.hoverIdx = idx >= 0 && idx < total ? idx : null;
        this.draw();
      });
      this.canvas.addEventListener("mouseleave", () => {
        this.hoverIdx = null;
        this.draw();
      });
    }

    setData(candles, forecast, oosHistory = []) {
      this.hist = (candles || []).slice(-50);
      this.forecast = forecast || [];
      this.oosHistory = oosHistory || [];
      this.hoverIdx = null;
      this.draw();
    }

    draw() {
      const { ctx, w, h } = setupCanvas(this.canvas);
      const C = getColors();
      ctx.fillStyle = C.bg;
      ctx.fillRect(0, 0, w, h);

      if (!this.hist.length || !this.forecast.length) return;
      const padL = 12, padR = 66, padT = 18, padB = 26;
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;

      const total = this.hist.length + this.forecast.length;
      const step = plotW / total;
      const xAt = (i) => padL + (i + 0.5) * step;

      let minP = Infinity, maxP = -Infinity;
      for (const d of this.hist) {
        minP = Math.min(minP, d.close);
        maxP = Math.max(maxP, d.close);
      }
      for (const f of this.forecast) {
        minP = Math.min(minP, f.lower_95, f.mc_p10);
        maxP = Math.max(maxP, f.upper_95, f.mc_p90);
      }
      if (this.oosHistory) {
        for (const o of this.oosHistory) {
          minP = Math.min(minP, o.predicted_close);
          maxP = Math.max(maxP, o.predicted_close);
        }
      }
      const margin = (maxP - minP) * 0.08 || 1;
      minP -= margin;
      maxP += margin;
      const yAt = (p) => padT + ((maxP - p) / (maxP - minP)) * plotH;

      // Grid
      ctx.strokeStyle = C.grid;
      ctx.fillStyle = C.axisText;
      ctx.font = "11px Consolas, monospace";
      ctx.textAlign = "left";
      for (let g = 0; g <= 4; g++) {
        const y = padT + (plotH / 4) * g;
        const val = maxP - ((maxP - minP) / 4) * g;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(w - padR, y);
        ctx.stroke();
        ctx.fillText(fmtNum(val, 2), w - padR + 6, y + 4);
      }

      const lastHistIdx = this.hist.length - 1;
      const anchorClose = this.hist[lastHistIdx].close;

      // 95% confidence band
      ctx.fillStyle = "rgba(59, 130, 246, 0.14)";
      ctx.beginPath();
      ctx.moveTo(xAt(lastHistIdx), yAt(anchorClose));
      for (let j = 0; j < this.forecast.length; j++) ctx.lineTo(xAt(this.hist.length + j), yAt(this.forecast[j].upper_95));
      for (let j = this.forecast.length - 1; j >= 0; j--) ctx.lineTo(xAt(this.hist.length + j), yAt(this.forecast[j].lower_95));
      ctx.closePath();
      ctx.fill();

      // 80% confidence band
      ctx.fillStyle = "rgba(244, 114, 182, 0.22)";
      ctx.beginPath();
      ctx.moveTo(xAt(lastHistIdx), yAt(anchorClose));
      for (let j = 0; j < this.forecast.length; j++) ctx.lineTo(xAt(this.hist.length + j), yAt(this.forecast[j].upper_80));
      for (let j = this.forecast.length - 1; j >= 0; j--) ctx.lineTo(xAt(this.hist.length + j), yAt(this.forecast[j].lower_80));
      ctx.closePath();
      ctx.fill();

      // Historical price line
      drawLineSeries(ctx, this.hist.map((d) => d.close), xAt, yAt, "#60a5fa", 2);

      // Recent Walk-Forward OOS Historical Fit Line
      if (this.oosHistory && this.oosHistory.length) {
        const oosMap = new Map(this.oosHistory.map((item) => [item.date, item.predicted_close]));
        const oosAligned = this.hist.map((d) => (oosMap.has(d.date) ? oosMap.get(d.date) : null));
        drawLineSeries(ctx, oosAligned, xAt, yAt, "#f59e0b", 1.6, true);
      }

      // Monte Carlo P10 / P90 dashed bounds
      drawLineSeries(ctx, [anchorClose, ...this.forecast.map((f) => f.mc_p90)], (i) => xAt(lastHistIdx + i), yAt, "rgba(16,185,129,0.7)", 1.2, true);
      drawLineSeries(ctx, [anchorClose, ...this.forecast.map((f) => f.mc_p10)], (i) => xAt(lastHistIdx + i), yAt, "rgba(239,68,68,0.7)", 1.2, true);

      // ML Forecast main line
      drawLineSeries(ctx, [anchorClose, ...this.forecast.map((f) => f.predicted_close)], (i) => xAt(lastHistIdx + i), yAt, "#f472b6", 2.4);

      // Dots on forecast points
      ctx.fillStyle = "#f472b6";
      for (let j = 0; j < this.forecast.length; j++) {
        ctx.beginPath();
        ctx.arc(xAt(this.hist.length + j), yAt(this.forecast[j].predicted_close), 2.8, 0, Math.PI * 2);
        ctx.fill();
      }

      // Dates
      const allDates = [...this.hist.map((d) => d.date), ...this.forecast.map((f) => f.date)];
      ctx.fillStyle = C.axisText;
      ctx.textAlign = "center";
      for (let t = 0; t < 5; t++) {
        const idx = Math.floor((t / 4) * (allDates.length - 1));
        ctx.fillText(allDates[idx], xAt(idx), h - 6);
      }

      if (this.hoverIdx !== null) {
        const hx = xAt(this.hoverIdx);
        ctx.save();
        ctx.strokeStyle = C.crosshair;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, padT);
        ctx.lineTo(hx, h - padB);
        ctx.stroke();
        ctx.restore();

        if (this.hoverIdx < this.hist.length) {
          const d = this.hist[this.hoverIdx];
          const oosMatch = (this.oosHistory || []).find((o) => o.date === d.date);
          const oosTxt = oosMatch ? ` | 样本外5日回验预测: <span style="color:#f59e0b">${fmtNum(oosMatch.predicted_close)}</span>` : "";
          this.hudEl.innerHTML = `<b>[历史] ${d.date}</b> | 实际收盘: <b>${fmtNum(d.close)}</b>${oosTxt}`;
        } else {
          const f = this.forecast[this.hoverIdx - this.hist.length];
          this.hudEl.innerHTML =
            `<b>[T+${f.step}] ${f.date}</b> | ML预测: <b>${fmtNum(f.predicted_close)}</b> (${f.expected_return_pct >= 0 ? "+" : ""}${f.expected_return_pct}%)` +
            ` | 80%区间: [${fmtNum(f.lower_80)} ~ ${fmtNum(f.upper_80)}] | 蒙特卡洛P10~P90: [${fmtNum(f.mc_p10)} ~ ${fmtNum(f.mc_p90)}]`;
        }
      }
    }
  }

  class EquityChart {
    constructor(canvas, hudEl) {
      this.canvas = canvas;
      this.hudEl = hudEl;
      this.curve = [];
      this.hoverIdx = null;
      this.canvas.addEventListener("mousemove", (e) => {
        if (!this.curve.length) return;
        const rect = this.canvas.getBoundingClientRect();
        const plotW = rect.width - 84;
        const idx = Math.floor(((e.clientX - rect.left - 12) / plotW) * this.curve.length);
        this.hoverIdx = idx >= 0 && idx < this.curve.length ? idx : null;
        this.draw();
      });
      this.canvas.addEventListener("mouseleave", () => {
        this.hoverIdx = null;
        this.draw();
      });
    }

    setData(curve) {
      this.curve = curve || [];
      this.hoverIdx = null;
      this.draw();
    }

    draw() {
      const { ctx, w, h } = setupCanvas(this.canvas);
      const C = getColors();
      ctx.fillStyle = C.bg;
      ctx.fillRect(0, 0, w, h);
      if (!this.curve.length) return;

      const padL = 12, padR = 72, padT = 16, padB = 24;
      const plotW = w - padL - padR;
      const eqH = Math.floor((h - padT - padB) * 0.72);
      const ddTop = padT + eqH + 14;
      const ddH = Math.max(45, h - padB - ddTop);
      const step = plotW / this.curve.length;
      const xAt = (i) => padL + (i + 0.5) * step;

      const eqVals = this.curve.flatMap((c) => [c.equity, c.benchmark]);
      let minE = Math.min(...eqVals);
      let maxE = Math.max(...eqVals);
      const m = (maxE - minE) * 0.08 || 100;
      minE -= m;
      maxE += m;
      const yEq = (v) => padT + ((maxE - v) / (maxE - minE)) * eqH;

      ctx.strokeStyle = C.grid;
      ctx.fillStyle = C.axisText;
      ctx.font = "11px Consolas, monospace";
      ctx.textAlign = "left";
      for (let g = 0; g <= 4; g++) {
        const y = padT + (eqH / 4) * g;
        const val = maxE - ((maxE - minE) / 4) * g;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(w - padR, y);
        ctx.stroke();
        ctx.fillText(Math.round(val).toLocaleString(), w - padR + 6, y + 4);
      }

      drawLineSeries(ctx, this.curve.map((c) => c.benchmark), xAt, yEq, "#64748b", 1.6, true);
      drawLineSeries(ctx, this.curve.map((c) => c.equity), xAt, yEq, "#3b82f6", 2.2);

      // Drawdown area
      const minDD = Math.min(-1, ...this.curve.map((c) => c.drawdown_pct));
      const yDD = (v) => ddTop + (v / minDD) * ddH; // v <= 0, minDD < 0
      ctx.fillStyle = "rgba(239, 68, 68, 0.25)";
      ctx.beginPath();
      ctx.moveTo(xAt(0), ddTop);
      for (let i = 0; i < this.curve.length; i++) {
        ctx.lineTo(xAt(i), yDD(this.curve[i].drawdown_pct));
      }
      ctx.lineTo(xAt(this.curve.length - 1), ddTop);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = C.axisText;
      ctx.fillText("回撤%", w - padR + 6, ddTop + 11);
      ctx.fillText(`${fmtNum(minDD, 1)}%`, w - padR + 6, ddTop + ddH);

      ctx.textAlign = "center";
      for (let t = 0; t < 5; t++) {
        const idx = Math.floor((t / 4) * (this.curve.length - 1));
        ctx.fillText(this.curve[idx].date, xAt(idx), h - 6);
      }

      const pt = this.curve[this.hoverIdx !== null ? this.hoverIdx : this.curve.length - 1];
      if (this.hoverIdx !== null) {
        const hx = xAt(this.hoverIdx);
        ctx.save();
        ctx.strokeStyle = C.crosshair;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, padT);
        ctx.lineTo(hx, h - padB);
        ctx.stroke();
        ctx.restore();
      }
      if (pt && this.hudEl) {
        this.hudEl.innerHTML =
          `<b>${pt.date}</b> | 策略净值: <b>${pt.equity.toLocaleString()}</b> | 基准净值: ${pt.benchmark.toLocaleString()}` +
          ` | 动态回撤: <span style="color:#f87171">${fmtNum(pt.drawdown_pct, 2)}%</span> | 仓位: ${pt.position ? "持仓" : "空仓"}`;
      }
    }
  }

  global.QuantCharts = { MarketChart, ForecastFanChart, EquityChart };
})(window);
