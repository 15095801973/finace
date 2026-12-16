/**
 * QuantPulse Frontend Application Controller
 */
(function () {
  "use strict";

  const PRESETS = [
    { symbol: "000001.SS", label: "上证指数" },
    { symbol: "000688.SS", label: "科创50" },
    { symbol: "399001.SZ", label: "深证成指" },
    { symbol: "399006.SZ", label: "创业板指" },
    { symbol: "000300.SS", label: "沪深300" },
    { symbol: "600519.SS", label: "贵州茅台" },
    { symbol: "300750.SZ", label: "宁德时代" },
    { symbol: "002594.SZ", label: "比亚迪" },
    { symbol: "NVDA", label: "NVDA" },
    { symbol: "AAPL", label: "AAPL" },
    { symbol: "TSLA", label: "TSLA" },
    { symbol: "0700.HK", label: "腾讯控股" },
  ];

  const state = {
    symbol: "600519.SS",
    horizon: 10,
    mode: "auto",
    scheme: "cn",
    analysisData: null,
    backtestData: null,
    watchlistSymbols: new Set(),
  };

  let mainChart, predChart, btChart;

  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.classList.add("hidden"), 2800);
  }

  async function apiGet(url) {
    const resp = await fetch(url);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `请求失败 (${resp.status})`);
    return data;
  }

  async function apiPost(url, body) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `请求失败 (${resp.status})`);
    return data;
  }

  function renderPresetChips() {
    const box = $("presetChips");
    box.innerHTML = PRESETS.map(
      (p) =>
        `<button class="preset-chip ${p.symbol === state.symbol ? "active" : ""}" data-sym="${p.symbol}">
          ${p.label} <span style="opacity:.65">${p.symbol}</span>
        </button>`
    ).join("");
    box.querySelectorAll(".preset-chip").forEach((btn) => {
      btn.addEventListener("click", () => loadSymbol(btn.dataset.sym));
    });
  }

  async function loadSymbol(symbol, { refreshBacktest = false } = {}) {
    state.symbol = symbol;
    $("symbolInput").value = symbol;
    $("alertSymbol").value = symbol;
    renderPresetChips();

    try {
      const url = `/api/analyze?symbol=${encodeURIComponent(symbol)}&bars=600&horizon=${state.horizon}&mode=${state.mode}`;
      const data = await apiGet(url);
      state.analysisData = data;
      // Sync canonical symbol from backend so the watchlist Set lookup matches.
      state.symbol = data.meta.symbol;
      $("symbolInput").value = data.meta.symbol;
      renderHero(data);
      renderOverview(data);
      renderPrediction(data);
      updateWatchButton();

      const activeTab = document.querySelector(".tab-btn.active")?.dataset.tab;
      if (refreshBacktest || activeTab === "backtest" || !state.backtestData) {
        await loadBacktest();
      }
    } catch (err) {
      showToast(`加载失败: ${err.message}`);
    }
  }

  function renderHero(data) {
    const { meta, analysis } = data;
    const latest = analysis.latest;
    const qs = analysis.quant_score;

    $("heroName").textContent = meta.name;
    $("heroSymbol").textContent = meta.symbol;
    $("heroSector").textContent = `${meta.market} · ${meta.sector}`;

    const srcEl = $("heroSource");
    if (meta.source === "csv_upload") {
      srcEl.textContent = "CSV自定义数据";
      srcEl.className = "badge badge-source live";
    } else if (meta.is_simulated) {
      srcEl.textContent = "离线量化仿真行情";
      srcEl.className = "badge badge-source sim";
    } else {
      srcEl.textContent = meta.source === "live_eastmoney" ? "在线实时 (东方财富)" : "在线实时 (Yahoo)";
      srcEl.className = "badge badge-source live";
    }

    const isUp = latest.change >= 0;
    const sign = isUp ? "+" : "";
    $("heroPrice").textContent = `${meta.currency === "CNY" ? "¥" : meta.currency === "HKD" ? "HK$" : "$"}${latest.close.toFixed(2)}`;
    $("heroPrice").className = `hero-price ${isUp ? "up-text" : "down-text"}`;
    $("heroChange").textContent = `${sign}${latest.change.toFixed(2)} (${sign}${latest.change_pct.toFixed(2)}%)`;
    $("heroChange").className = `hero-change ${isUp ? "up-pill" : "down-pill"}`;
    $("heroDate").textContent = `最新交易日: ${latest.date} · 共 ${meta.total_bars} 根K线`;

    $("statOpenHigh").textContent = `${latest.open.toFixed(2)} / ${latest.high.toFixed(2)}`;
    $("statLowVol").textContent = `${latest.low.toFixed(2)} / ${latest.vol_ratio.toFixed(2)}x`;
    $("statRsiAdx").textContent = `${latest.rsi14.toFixed(1)} / ${latest.adx14.toFixed(1)}`;
    $("statAtr").textContent = `${latest.atr14.toFixed(2)} (${latest.natr14.toFixed(2)}%)`;

    $("heroScoreVal").textContent = qs.total.toFixed(1);
    $("heroRating").textContent = qs.rating;
    const ring = $("scoreRing");
    ring.style.borderColor =
      qs.total >= 70 ? "var(--up)" : qs.total >= 50 ? "#3b82f6" : qs.total >= 35 ? "#f59e0b" : "var(--down)";
  }

  function renderOverview(data) {
    const { analysis, prediction, candles } = data;
    mainChart.setData(candles, prediction.forecast, analysis.levels);

    // Factor Bars
    const fBox = $("factorBars");
    fBox.innerHTML = analysis.quant_score.factors
      .map((f) => {
        const col = f.score >= 65 ? "#10b981" : f.score >= 48 ? "#3b82f6" : "#f59e0b";
        return `
          <div class="factor-row">
            <div class="factor-head">
              <span>${f.name} <small class="muted-sm">(${f.weight})</small></span>
              <strong>${f.score}</strong>
            </div>
            <div class="factor-track">
              <div class="factor-fill" style="width:${f.score}%;background:${col}"></div>
            </div>
          </div>`;
      })
      .join("");

    // Signals
    const sigs = analysis.signals || [];
    $("signalCount").textContent = sigs.length;
    $("signalList").innerHTML = sigs.length
      ? sigs
          .map(
            (s) => `
          <div class="signal-item ${s.type}">
            <div class="signal-title">${s.name}</div>
            <div class="signal-desc">${s.desc}</div>
          </div>`
          )
          .join("")
      : `<div class="muted-sm">当前暂无显著突破或背离异动信号，行情处于常规波动。</div>`;

    // Diagnosis
    $("diagSummary").innerHTML = analysis.summary.map((line) => `<li>${line}</li>`).join("");

    // Risk Metrics
    const rm = analysis.risk_metrics;
    $("riskMetricsGrid").innerHTML = [
      ["年化收益率(近60日)", `${rm.annual_return_pct >= 0 ? "+" : ""}${rm.annual_return_pct}%`],
      ["年化波动率", `${rm.annual_volatility_pct}%`],
      ["夏普比率 (Sharpe)", rm.sharpe_ratio],
      ["索提诺比率 (Sortino)", rm.sortino_ratio],
      ["120日最大回撤", `${rm.max_drawdown_pct}%`],
      ["95% 日VaR风险敞口", `${rm.var_95_daily_pct}%`],
    ]
      .map(([k, v]) => `<div class="kv-item"><span>${k}</span><strong>${v}</strong></div>`)
      .join("");

    // Levels & Trade Plan
    const tp = analysis.trade_plan;
    const lv = analysis.levels;
    $("levelsGrid").innerHTML = [
      ["Pivot 阻力 R1 / 支撑 S1", `${lv.pivot.R1} / ${lv.pivot.S1}`],
      ["60日高点 / 低点", `${lv.swing_high_60d} / ${lv.swing_low_60d}`],
      ["ATR 止损参考 (-2ATR)", tp.atr_stop_loss],
      ["ATR 目标参考 (+3.2ATR)", tp.atr_take_profit],
      ["理论盈亏比", `1 : ${tp.risk_reward_ratio}`],
      ["斐波那契 0.618 / 0.382", `${lv.fibonacci.fib_618} / ${lv.fibonacci.fib_382}`],
    ]
      .map(([k, v]) => `<div class="kv-item"><span>${k}</span><strong>${v}</strong></div>`)
      .join("");
  }

  function renderPrediction(data) {
    const { prediction, candles } = data;
    const ts = prediction.target_summary;
    const probs = prediction.probabilities;

    $("predOutlook").textContent = prediction.outlook;
    $("predHorizonNote").textContent = `预测周期: 未来 ${prediction.horizon} 个交易日`;
    $("pred1dVal").textContent = `${ts.pred_1d_price} (${ts.pred_1d_pct >= 0 ? "+" : ""}${ts.pred_1d_pct}%)`;
    $("pred1dProb").textContent = `次日/5日上涨概率: ${probs.up_1d_pct}% / ${probs.up_5d_pct}%`;
    $("pred5dVal").textContent = `${ts.pred_5d_price} (${ts.pred_5d_pct >= 0 ? "+" : ""}${ts.pred_5d_pct}%)`;
    $("pred5dProb").textContent = `20日/期末上涨概率: ${probs.up_20d_pct}% / ${probs.up_horizon_pct}%`;
    $("predEndVal").textContent = `${ts.pred_end_price} (${ts.pred_end_pct >= 0 ? "+" : ""}${ts.pred_end_pct}%)`;
    $("predEndRange").textContent = `80%区间: ${ts.range_80_low}~${ts.range_80_high} | P10~P90: ${ts.bear_case_p10}~${ts.bull_case_p90}`;

    predChart.setData(candles, prediction.forecast, prediction.oos_history || []);

    // OOS Validation
    const v1 = prediction.validation.horizon_1d;
    const v5 = prediction.validation.horizon_5d;
    $("oosMetricsBox").innerHTML = [
      ["1日方向准确率 (OOS)", `${v1.directional_accuracy}%`],
      ["5日方向准确率 (OOS)", `${v5.directional_accuracy}%`],
      ["1日误差 RMSE / Brier", `${v1.rmse_pct}% / ${v1.brier_score ?? "--"}`],
      ["5日误差 RMSE / MAE", `${v5.rmse_pct}% / ${v5.mae_pct}%`],
    ]
      .map(([k, v]) => `<div class="kv-item"><span>${k}</span><strong>${v}</strong></div>`)
      .join("");

    $("adaptiveWeightsBox").innerHTML = (prediction.adaptive_weights || [])
      .map((w) => `<span class="weight-pill">${w.model}: <b>${w.weight_pct}%</b></span>`)
      .join("");

    // Feature Importance
    const maxImp = Math.max(1, ...(prediction.feature_importance || []).map((f) => f.importance_pct));
    $("featureImpList").innerHTML = (prediction.feature_importance || [])
      .map(
        (f) => `
      <div class="factor-row">
        <div class="factor-head">
          <span>${f.label}</span>
          <strong>${f.importance_pct}%</strong>
        </div>
        <div class="factor-track">
          <div class="factor-fill" style="width:${(f.importance_pct / maxImp) * 100}%;background:#3b82f6"></div>
        </div>
      </div>`
      )
      .join("");

    // Table
    $("forecastTableBody").innerHTML = prediction.forecast
      .map((f) => {
        const cls = f.expected_return_pct >= 0 ? "up-text" : "down-text";
        const s = f.expected_return_pct >= 0 ? "+" : "";
        return `
          <tr>
            <td>${f.date}</td>
            <td>T+${f.step}</td>
            <td><strong>${f.predicted_close}</strong></td>
            <td class="${cls}">${s}${f.expected_return_pct}%</td>
            <td>${f.lower_80} ~ ${f.upper_80}</td>
            <td>${f.lower_95} ~ ${f.upper_95}</td>
            <td>${f.mc_p10} ~ ${f.mc_p90}</td>
          </tr>`;
      })
      .join("");
  }

  async function loadBacktest() {
    const strategy = $("btStrategy").value;
    const capital = $("btCapital").value || 100000;
    const commission = $("btCommission").value || 5;
    const sl = $("btStopLoss").value || 0;
    const tp = $("btTakeProfit").value || 0;
    const ts = $("btTrailingStop").value || 0;
    const posMode = $("btPosMode").value || "signal";

    try {
      const url = `/api/backtest?symbol=${encodeURIComponent(state.symbol)}&strategy=${strategy}&capital=${capital}&commission=${commission}&sl=${sl}&tp=${tp}&ts=${ts}&pos_mode=${posMode}&mode=${state.mode}`;
      const bt = await apiGet(url);
      state.backtestData = bt;

      $("btStrategyDesc").textContent = `${bt.strategy_name} — ${bt.strategy_desc}`;
      const m = bt.metrics;
      const retCls = m.total_return_pct >= 0 ? "up-text" : "down-text";
      const alphaCls = m.alpha_pct >= 0 ? "up-text" : "down-text";

      $("btKpiRow").innerHTML = [
        ["策略总收益率", `${m.total_return_pct >= 0 ? "+" : ""}${m.total_return_pct}%`, `期末净值: ${m.final_equity.toLocaleString()}`, retCls],
        ["超额收益 (Alpha)", `${m.alpha_pct >= 0 ? "+" : ""}${m.alpha_pct}%`, `买入持有基准: ${m.benchmark_return_pct}%`, alphaCls],
        ["夏普 / 索提诺 / 卡玛", `${m.sharpe_ratio} / ${m.sortino_ratio} / ${m.calmar_ratio}`, `最大回撤: ${m.max_drawdown_pct}%`, ""],
        ["交易胜率 / 盈亏比", `${m.win_rate_pct}% / ${m.profit_factor}`, `平仓: ${m.trade_count} 笔 · ${m.open_position ? "当前持仓" : "当前空仓"}`, ""],
      ]
        .map(
          ([title, val, sub, cls]) => `
        <div class="card kpi-card">
          <span>${title}</span>
          <strong class="${cls}">${val}</strong>
          <small>${sub}</small>
        </div>`
        )
        .join("");

      btChart.setData(bt.equity_curve);

      $("btTradesBody").innerHTML = bt.trades.length
        ? bt.trades
            .map((t) => {
              const cls = t.return_pct >= 0 ? "up-text" : "down-text";
              const sign = t.return_pct >= 0 ? "+" : "";
              return `
              <tr>
                <td>${t.entry_date}</td>
                <td>${t.exit_date}</td>
                <td>${t.entry_price}</td>
                <td>${t.exit_price}</td>
                <td class="${cls}"><strong>${sign}${t.return_pct}%</strong></td>
                <td>${t.reason}</td>
              </tr>`;
            })
            .join("")
        : `<tr><td colspan="6" class="muted-sm">该回测周期内暂无已平仓交易记录。</td></tr>`;
    } catch (err) {
      showToast(`回测失败: ${err.message}`);
    }
  }

  async function compareAllStrategies() {
    const capital = $("btCapital").value || 100000;
    const commission = $("btCommission").value || 5;
    const sl = $("btStopLoss").value || 0;
    const tp = $("btTakeProfit").value || 0;
    const ts = $("btTrailingStop").value || 0;
    const posMode = $("btPosMode").value || "signal";
    const curStrat = $("btStrategy").value;

    try {
      showToast("正在横向回测对比 8 大策略...");
      const url = `/api/backtest/compare?symbol=${encodeURIComponent(state.symbol)}&capital=${capital}&commission=${commission}&sl=${sl}&tp=${tp}&ts=${ts}&pos_mode=${posMode}&mode=${state.mode}`;
      const res = await apiGet(url);
      $("btCompareCard").classList.remove("hidden");
      $("btCompareBody").innerHTML = res.strategies
        .map((s, idx) => {
          const retCls = s.total_return_pct >= 0 ? "up-text" : "down-text";
          const alphaCls = s.alpha_pct >= 0 ? "up-text" : "down-text";
          return `
            <tr class="clickable-row ${s.strategy === curStrat ? "selected-row" : ""}" data-strat="${s.strategy}">
              <td>#${idx + 1}</td>
              <td><strong>${s.strategy_name}</strong></td>
              <td class="${retCls}"><strong>${s.total_return_pct >= 0 ? "+" : ""}${s.total_return_pct}%</strong></td>
              <td class="${alphaCls}">${s.alpha_pct >= 0 ? "+" : ""}${s.alpha_pct}%</td>
              <td>${s.annual_return_pct}%</td>
              <td><strong>${s.sharpe_ratio}</strong></td>
              <td>${s.sortino_ratio}</td>
              <td style="color:#f87171">${s.max_drawdown_pct}%</td>
              <td>${s.win_rate_pct}%</td>
              <td>${s.profit_factor}</td>
              <td>${s.trade_count}</td>
            </tr>`;
        })
        .join("");

      $("btCompareBody")
        .querySelectorAll(".clickable-row")
        .forEach((row) => {
          row.addEventListener("click", () => {
            $("btStrategy").value = row.dataset.strat;
            $("btCompareBody").querySelectorAll(".clickable-row").forEach((r) => r.classList.remove("selected-row"));
            row.classList.add("selected-row");
            loadBacktest();
          });
        });
    } catch (err) {
      showToast(`策略对比失败: ${err.message}`);
    }
  }

  async function refreshWatchlistScan() {
    try {
      const res = await apiGet(`/api/watchlist/scan?mode=${state.mode}`);
      state.watchlistSymbols = new Set(res.rows.map((r) => r.symbol));
      updateWatchButton();

      const badge = $("alertBadge");
      if (res.triggered_count > 0) {
        badge.textContent = `${res.triggered_count} 条预警已触发`;
        badge.classList.remove("hidden");
      } else {
        badge.classList.add("hidden");
      }

      $("watchlistTableBody").innerHTML = res.rows
        .map((r) => {
          const cls = r.change_pct >= 0 ? "up-text" : "down-text";
          const sign = r.change_pct >= 0 ? "+" : "";
          const srcTxt = r.is_simulated ? "仿真" : "实时";
          return `
          <tr>
            <td><strong>${r.symbol}</strong></td>
            <td>${r.name}</td>
            <td><span class="badge ${r.is_simulated ? "badge-source sim" : "badge-source live"}">${srcTxt}</span></td>
            <td>${r.close.toFixed(2)}</td>
            <td class="${cls}">${sign}${r.change_pct.toFixed(2)}%</td>
            <td>${r.rsi14.toFixed(1)}</td>
            <td>${r.vol_ratio.toFixed(2)}x</td>
            <td><strong>${r.quant_score}</strong></td>
            <td>${r.rating}</td>
            <td>${r.top_signal}</td>
            <td>
              <button class="btn btn-sm btn-outline wl-open-btn" data-sym="${r.symbol}">分析</button>
              <button class="btn btn-sm btn-danger wl-del-btn" data-sym="${r.symbol}">移除</button>
            </td>
          </tr>`;
        })
        .join("");

      $("watchlistTableBody")
        .querySelectorAll(".wl-open-btn")
        .forEach((b) =>
          b.addEventListener("click", () => {
            switchTab("overview");
            loadSymbol(b.dataset.sym);
          })
        );

      $("watchlistTableBody")
        .querySelectorAll(".wl-del-btn")
        .forEach((b) =>
          b.addEventListener("click", async () => {
            await apiPost("/api/watchlist", { action: "remove_symbol", symbol: b.dataset.sym });
            showToast(`已从自选池移除 ${b.dataset.sym}`);
            refreshWatchlistScan();
          })
        );

      $("alertsTableBody").innerHTML = res.alerts.length
        ? res.alerts
            .map((a) => {
              const statusBadge = !a.enabled
                ? `<span class="status-dot status-paused">已暂停</span>`
                : a.triggered
                ? `<span class="status-dot status-triggered">已触发</span>`
                : `<span class="status-dot status-watching">监控中</span>`;
              const thr = a.rule === "golden_cross" ? "--" : a.threshold;
              return `
              <tr>
                <td>${statusBadge}</td>
                <td><strong>${a.symbol}</strong></td>
                <td>${a.rule_label} ${thr}</td>
                <td>现价 ${a.current_price} | RSI ${a.current_rsi14} | 分数 ${a.current_score}</td>
                <td>${a.note}</td>
                <td>
                  <button class="btn btn-sm btn-ghost al-toggle-btn" data-id="${a.id}">${a.enabled ? "暂停" : "启用"}</button>
                  <button class="btn btn-sm btn-danger al-del-btn" data-id="${a.id}">删除</button>
                </td>
              </tr>`;
            })
            .join("")
        : `<tr><td colspan="6" class="muted-sm">暂无预警规则</td></tr>`;

      $("alertsTableBody")
        .querySelectorAll(".al-toggle-btn")
        .forEach((b) =>
          b.addEventListener("click", async () => {
            await apiPost("/api/watchlist", { action: "toggle_alert", id: b.dataset.id });
            refreshWatchlistScan();
          })
        );

      $("alertsTableBody")
        .querySelectorAll(".al-del-btn")
        .forEach((b) =>
          b.addEventListener("click", async () => {
            await apiPost("/api/watchlist", { action: "delete_alert", id: b.dataset.id });
            refreshWatchlistScan();
          })
        );
    } catch (err) {
      showToast(`自选扫描异常: ${err.message}`);
    }
  }

  function updateWatchButton() {
    const btn = $("watchToggleBtn");
    const inList = state.watchlistSymbols.has(state.symbol);
    btn.textContent = inList ? "✓ 已在自选池" : "+ 加入自选";
  }

  function switchTab(tabId) {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
    // Redraw visible canvas when switching tabs so dimensions fit cleanly
    requestAnimationFrame(() => {
      if (tabId === "overview") mainChart.draw();
      if (tabId === "prediction") predChart.draw();
      if (tabId === "backtest") {
        if (!state.backtestData) loadBacktest();
        else btChart.draw();
      }
      if (tabId === "watchlist") refreshWatchlistScan();
    });
  }

  function initEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("alertBadge").addEventListener("click", () => switchTab("watchlist"));

    // Search & autocomplete
    const input = $("symbolInput");
    const dropdown = $("searchDropdown");
    let searchTimer = null;

    input.addEventListener("input", () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(async () => {
        const q = input.value.trim();
        try {
          const res = await apiGet(`/api/search?q=${encodeURIComponent(q)}`);
          if (!res.results.length) {
            dropdown.classList.add("hidden");
            return;
          }
          dropdown.innerHTML = res.results
            .slice(0, 8)
            .map(
              (r) => `
            <div class="search-item" data-sym="${r.symbol}">
              <div><strong>${r.symbol}</strong> <span class="muted-sm">${r.name}</span></div>
              <span class="badge badge-muted">${r.market} · ${r.sector}</span>
            </div>`
            )
            .join("");
          dropdown.classList.remove("hidden");
          dropdown.querySelectorAll(".search-item").forEach((item) => {
            item.addEventListener("click", () => {
              dropdown.classList.add("hidden");
              loadSymbol(item.dataset.sym);
            });
          });
        } catch (_) {
          dropdown.classList.add("hidden");
        }
      }, 150);
    });

    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        dropdown.classList.add("hidden");
        if (input.value.trim()) loadSymbol(input.value.trim());
      }
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".search-wrap")) dropdown.classList.add("hidden");
    });

    $("searchBtn").addEventListener("click", () => {
      dropdown.classList.add("hidden");
      if (input.value.trim()) loadSymbol(input.value.trim());
    });

    // Data mode
    $("dataModeSelect").addEventListener("change", (e) => {
      state.mode = e.target.value;
      loadSymbol(state.symbol, { refreshBacktest: true });
      refreshWatchlistScan();
    });

    // Color scheme toggle
    $("schemeToggleBtn").addEventListener("click", () => {
      if (state.scheme === "cn") {
        state.scheme = "us";
        document.body.classList.remove("scheme-cn");
        document.body.classList.add("scheme-us");
        $("schemeToggleBtn").textContent = "绿涨红跌";
      } else {
        state.scheme = "cn";
        document.body.classList.remove("scheme-us");
        document.body.classList.add("scheme-cn");
        $("schemeToggleBtn").textContent = "红涨绿跌";
      }
      mainChart.draw();
      predChart.draw();
      btChart.draw();
    });

    // Chart Overlays
    const overlayMap = {
      ovMa: "ma",
      ovBoll: "boll",
      ovSupertrend: "supertrend",
      ovVwap: "vwap",
      ovLevels: "levels",
      ovForecast: "forecast",
    };
    Object.entries(overlayMap).forEach(([id, key]) => {
      $(id).addEventListener("change", (e) => {
        mainChart.setOptions({ overlays: { [key]: e.target.checked } });
      });
    });

    $("subChartSelector")
      .querySelectorAll(".seg-btn")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          $("subChartSelector").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          mainChart.setOptions({ subMode: btn.dataset.sub });
        });
      });

    $("resetZoomBtn").addEventListener("click", () => mainChart.resetZoom());

    // Prediction Horizon
    $("horizonSelector")
      .querySelectorAll(".seg-btn")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          $("horizonSelector").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.horizon = Number(btn.dataset.h);
          loadSymbol(state.symbol);
        });
      });

    // Backtest buttons
    $("runBacktestBtn").addEventListener("click", loadBacktest);
    $("compareStrategiesBtn").addEventListener("click", compareAllStrategies);

    // Watchlist toggle
    $("watchToggleBtn").addEventListener("click", async () => {
      const inList = state.watchlistSymbols.has(state.symbol);
      await apiPost("/api/watchlist", {
        action: inList ? "remove_symbol" : "add_symbol",
        symbol: state.symbol,
      });
      showToast(inList ? `已移除 ${state.symbol}` : `已将 ${state.symbol} 加入自选池`);
      await refreshWatchlistScan();
    });

    $("rescanBtn").addEventListener("click", refreshWatchlistScan);

    $("addAlertBtn").addEventListener("click", async () => {
      const sym = $("alertSymbol").value.trim() || state.symbol;
      const rule = $("alertRule").value;
      const threshold = Number($("alertThreshold").value || 0);
      const note = $("alertNote").value.trim();
      try {
        await apiPost("/api/watchlist", { action: "add_alert", symbol: sym, rule, threshold, note });
        showToast("预警规则已添加");
        $("alertNote").value = "";
        refreshWatchlistScan();
      } catch (err) {
        showToast(`添加失败: ${err.message}`);
      }
    });

    // CSV Modal
    $("csvModalBtn").addEventListener("click", () => $("csvModal").classList.remove("hidden"));
    $("closeCsvModal").addEventListener("click", () => $("csvModal").classList.add("hidden"));
    $("csvFileInput").addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        $("csvTextarea").value = reader.result;
      };
      reader.readAsText(file);
    });
    $("uploadCsvSubmit").addEventListener("click", async () => {
      const symbol = $("csvSymbol").value.trim() || "CUSTOM01";
      const name = $("csvName").value.trim() || symbol;
      const csv = $("csvTextarea").value.trim();
      if (!csv) {
        showToast("请先选择或粘贴 CSV 数据");
        return;
      }
      try {
        const res = await apiPost("/api/upload_csv", { symbol, name, csv });
        $("csvModal").classList.add("hidden");
        showToast(`成功导入 ${res.symbol} (${res.rows} 条数据)`);
        loadSymbol(res.symbol, { refreshBacktest: true });
      } catch (err) {
        showToast(`CSV 解析失败: ${err.message}`);
      }
    });

    window.addEventListener("resize", () => {
      mainChart.draw();
      predChart.draw();
      btChart.draw();
    });
  }

  function bootstrap() {
    mainChart = new window.QuantCharts.MarketChart($("mainChartCanvas"), $("chartHud"));
    predChart = new window.QuantCharts.ForecastFanChart($("predChartCanvas"), $("predHud"));
    btChart = new window.QuantCharts.EquityChart($("btChartCanvas"), $("btHud"));

    initEvents();
    renderPresetChips();
    loadSymbol(state.symbol, { refreshBacktest: true });
    refreshWatchlistScan();
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
