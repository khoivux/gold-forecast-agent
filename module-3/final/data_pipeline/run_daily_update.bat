@echo off
rem Cap nhat du lieu hang ngay cho module-3/final, roi du bao phien ke tiep bang SGD + P3 cho demo
rem (final\experiment\forecast.py). Dang ky voi Task Scheduler (xem feature_shortlist.md muc 5).
rem Log ghi them vao final\logs\update.log (du lieu) va final\logs\forecast.log (du bao);
rem ma thoat khac 0 neu mot trong hai buoc loi.
rem File nay nam o final\data_pipeline -> thu muc module-3 la hai cap tren.
cd /d "%~dp0..\.."
if not exist "final\logs" mkdir "final\logs"
set PYTHONIOENCODING=utf-8
python -m final.data_pipeline.update_daily >> "final\logs\update.log" 2>&1
set UPDATE_EXIT=%ERRORLEVEL%
rem Du bao can CapyMOA + Java: dung moi truong .venv cua module-3 neu co. Van chay khi buoc tren co nguon loi
rem (khi do du lieu cu hon, xem as_of trong JSON).
set FORECAST_PY=python
if exist ".venv\Scripts\python.exe" set FORECAST_PY=.venv\Scripts\python.exe
"%FORECAST_PY%" -m final.experiment.forecast >> "final\logs\forecast.log" 2>&1
set FORECAST_EXIT=%ERRORLEVEL%
rem Du bao + giai thich (XAI + LLM) cho API final\experiment\api.py -> forecast_xai_latest.json
"%FORECAST_PY%" -m final.experiment.forecast_xai >> "final\logs\forecast.log" 2>&1
if "%FORECAST_EXIT%"=="0" set FORECAST_EXIT=%ERRORLEVEL%
if not "%UPDATE_EXIT%"=="0" exit /b %UPDATE_EXIT%
exit /b %FORECAST_EXIT%
