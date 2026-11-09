@echo off
rem Cap nhat du lieu hang ngay cho module-3/final. Dang ky voi Task Scheduler (xem feature_shortlist.md muc 5).
rem Log ghi them vao final\logs\update.log; ma thoat 1 neu co nguon loi.
rem File nay nam o final\data_pipeline -> thu muc module-3 la hai cap tren.
cd /d "%~dp0..\.."
if not exist "final\logs" mkdir "final\logs"
set PYTHONIOENCODING=utf-8
python -m final.data_pipeline.update_daily >> "final\logs\update.log" 2>&1
exit /b %ERRORLEVEL%
