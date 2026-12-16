@echo off
chcp 65001 >nul
echo 正在启动 QuantPulse 股市指标追踪分析预测平台...
start "" http://127.0.0.1:8080
python app.py
pause
