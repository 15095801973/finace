# QuantPulse 智策量化 — 股市指标追踪 · 智能分析 · 机器学习预测 App

全栈量化股市指标追踪、技术面诊断、机器学习预测与策略回测 Web 应用。后端基于 Python 3.12 (`numpy` / `pandas` / `scikit-learn` / `scipy` / `requests`) 构建，前端采用零外部 CDN 依赖的高 DPI HTML5 Canvas 金融终端界面。

## 核心功能模块

1. **多源行情数据引擎 (`core/market_data.py`)**
   - 支持 A 股（东方财富）、港股及美股（Yahoo Finance）实时日线行情自动获取，支持代码自动识别（如 `600519` -> `600519.SS`、`700` -> `0700.HK`）。
   - 内置离线高保真量化仿真行情引擎（含波动率聚集与趋势体制切换），在无网络环境下也可完整演示与回测。
   - 支持 **CSV 自定义行情导入** (`POST /api/upload_csv`)。

2. **技术指标与形态扫描 (`core/indicators.py`)**
   - 趋势类：`MA(5/10/20/60/120)`、`EMA(12/26)`、`BOLL(20,2)`、`SuperTrend(10,3)`、`ADX/DMI(14)`
   - 动量类：`MACD(12,26,9)`、`RSI(6/12/14/24)`、`KDJ(9,3,3)`、`CCI(20)`、`WR(14)`
   - 量价与波动：`ATR(14)`、`NATR`、`OBV`、`量比(VOL_RATIO)`、`VWAP(20)`
   - 支撑阻力与事件识别：枢轴点 (`P/R1/R2/S1/S2`)、斐波那契回撤、均线/MACD/KDJ 金叉死叉、布林带收口突破、放量异动、RSI 顶底背离。

3. **多因子量化评分与风控诊断 (`core/analyzer.py`)**
   - 5 维度加权量化评分（趋势 30% + 动量 25% + 量价资金 20% + 风险控制 15% + 均值位置 10%）。
   - 计算年化收益、年化波动率、夏普比率、索提诺比率、最大回撤、95% 日 VaR 及 ATR 动态止损/止盈参考。

4. **机器学习趋势预测 (`core/predictor.py`)**
   - 基于严格因果特征矩阵（无未来函数泄露），融合 `HistGradientBoostingRegressor`、`RandomForestRegressor` 与 `Ridge` 进行多周期直接预测（5–30 交易日）。
   - 使用 `TimeSeriesSplit` 进行样本外（OOS）滚动验证，输出方向准确率、RMSE、MAE 与 Top 8 特征权重。
   - 结合 400 条蒙特卡洛路径输出 80% / 95% 置信区间与 P10~P90 扇形预测带。

5. **策略回测实验室 (`core/backtester.py`)**
   - 内置 5 套策略：`ma_cross`、`macd_rsi`、`boll_reversion`、`supertrend`、`ml_signal`（滚动样本外训练）。
   - 严格 T+1 信号执行，支持自定义初始资金、单边手续费（bps）、止损与止盈阈值，对比买入持有基准输出 Alpha、夏普、卡玛比率、胜率及交易明细。

6. **自选池追踪与预警雷达 (`core/watchlist.py`)**
   - 本地持久化自选池与预警规则（`data/watchlist.json`），支持全池多因子批量扫描与规则触发监控。

## 启动方式

1. 双击运行 [start.bat](file:///f:/work/反重力/经济学/start.bat)，或在终端执行：
   ```powershell
   python app.py
   ```
2. 浏览器访问 `http://127.0.0.1:8080`。

## 运行自动化测试

```powershell
python -m unittest tests/test_engine.py -v
```

> 免责声明：本应用所有量化评分、机器学习预测及回测结果仅供量化研究与学习参考，不构成任何真实投资建议。
