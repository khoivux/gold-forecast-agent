@echo off
rem Du bao phien ke tiep bang SGD + P3 cho demo (final\experiment\forecast.py). Du lieu doc tu database cua
rem module-1 (bang features_daily), nen KHONG tai du lieu o day: chay sau khi module-1 cap nhat xong
rem (00:30 New York, thu Ba - thu Bay; hen Task Scheduler tu 13:00 gio Viet Nam).
rem Log ghi them vao final\logs\forecast.log; ma thoat khac 0 neu mot buoc loi.
rem File nay nam o final\data_pipeline -> thu muc module-3 la hai cap tren.
cd /d "%~dp0..\.."
if not exist "final\logs" mkdir "final\logs"
set PYTHONIOENCODING=utf-8
rem Du bao can CapyMOA + Java: dung moi truong .venv cua module-3 neu co. Module-1 chua cap nhat thi du bao
rem tren ban cu (xem as_of va data.source trong JSON).
set FORECAST_PY=python
if exist ".venv\Scripts\python.exe" set FORECAST_PY=.venv\Scripts\python.exe
"%FORECAST_PY%" -m final.experiment.forecast >> "final\logs\forecast.log" 2>&1
set FORECAST_EXIT=%ERRORLEVEL%
rem Du bao + giai thich (XAI + LLM) cho API final\experiment\api.py -> forecast_xai_latest.json
"%FORECAST_PY%" -m final.experiment.forecast_xai >> "final\logs\forecast.log" 2>&1
if "%FORECAST_EXIT%"=="0" set FORECAST_EXIT=%ERRORLEVEL%
exit /b %FORECAST_EXIT%
