@echo off
title Hybrid Movie Recommender App
echo ========================================================
echo Starting Hybrid Movie Recommender Web Application...
echo ========================================================
cd /d "%~dp0"
py -m streamlit run recommender_app\app.py
if %ERRORLEVEL% NEQ 0 (
    python -m streamlit run recommender_app\app.py
)
pause
