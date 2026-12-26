"""Chạy hằng ngày: bật PostgreSQL (nếu dùng) → data-pipeline cập nhật dữ liệu → ocl-xai học và dự báo.

Cách hẹn giờ chọn ở ``schedule.json`` (trường ``method``):

- ``windows``: Windows Task Scheduler canh giờ (giờ của máy), không cần mở terminal;
- ``python``: tiến trình Python canh giờ theo múi giờ cấu hình, phải để chạy liên tục;
- ``off``: không tự chạy.

Dùng Python của data-pipeline, từ thư mục gốc::

    data-pipeline\\.venv\\Scripts\\python.exe scripts\\daily.py apply    # sau mỗi lần sửa schedule.json
    data-pipeline\\.venv\\Scripts\\python.exe scripts\\daily.py serve    # chỉ cho method = python
    data-pipeline\\.venv\\Scripts\\python.exe scripts\\daily.py run      # chạy công việc ngay một lần
    data-pipeline\\.venv\\Scripts\\python.exe scripts\\daily.py status
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "schedule.json"
LOG_DIR = ROOT / "data-pipeline" / "logs"
TASK_SCRIPT = ROOT / "scripts" / "daily_task.ps1"
METHODS = ("windows", "python", "off")
DAYS = {"mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday", "fri": "Friday",
        "sat": "Saturday", "sun": "Sunday"}
KEEP_LOGS = 30
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def load_config(path: Path = CONFIG) -> dict:
    """Đọc và kiểm tra ``schedule.json``; sai thì ValueError nói rõ chỗ sai."""
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    method = cfg.get("method")
    if method not in METHODS:
        raise ValueError(f"method phải là một trong {METHODS}, đang là {method!r}")
    if method != "off":
        spec = cfg.get(method) or {}
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", str(spec.get("time", ""))):
            raise ValueError(f"{method}.time phải dạng HH:MM, đang là {spec.get('time')!r}")
        days = spec.get("days") or []
        if not days or any(d not in DAYS for d in days):
            raise ValueError(f"{method}.days phải lấy trong {list(DAYS)}, đang là {days}")
        if method == "python":
            from zoneinfo import ZoneInfo

            ZoneInfo(spec.get("timezone", ""))
    return cfg


def say(text: str) -> None:
    if sys.stdout is not None:  # pythonw (Task Scheduler) không có console
        print(text, flush=True)


# ───────────────────────────────────────── công việc hằng ngày ──

def uses_local_postgres() -> bool:
    env = ROOT / "data-pipeline" / ".env"
    return env.exists() and re.search(r"(?m)^DATABASE_URL=postgres.*@(localhost|127\.0\.0\.1)",
                                      env.read_text(encoding="utf-8-sig")) is not None


def run_job() -> int:
    """Chạy một lần, ghi ``data-pipeline/logs/daily_<ngày>.log``; trả mã thoát của ``run_project.py``."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"daily_{datetime.now():%Y-%m-%d}.log"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    python = Path(sys.executable).with_name("python.exe" if os.name == "nt" else "python")
    with open(log_path, "a", encoding="utf-8") as log:
        def note(text: str) -> None:
            log.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n")
            log.flush()

        def call(cmd: list[str]) -> int:
            return subprocess.call(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=NO_WINDOW)

        note("daily run: start")
        portable = Path(os.environ.get("LOCALAPPDATA", "")) / "PostgreSQL-portable" / "pgsql" / "bin" / "pg_ctl.exe"
        if portable.exists() and uses_local_postgres():
            call(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                  str(ROOT / "data-pipeline" / "scripts" / "postgres.ps1"), "start"])
        code = call([str(python), "-u", str(ROOT / "run_project.py"), "--no-serve"])
        note(f"daily run: exit {code}")
    for old in sorted(LOG_DIR.glob("daily_*.log"), reverse=True)[KEEP_LOGS:]:
        old.unlink()
    say(f"exit {code}, log: {log_path}")
    return code


# ───────────────────────────────────────── hai cách hẹn giờ ──

def windows_task(action: str, *args: str) -> int:
    return subprocess.call(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TASK_SCRIPT),
                            action, *args])


def apply(cfg: dict) -> int:
    """Cài tác vụ Windows nếu chọn ``windows``, ngược lại gỡ để hai cách không cùng chạy."""
    if cfg["method"] == "windows":
        spec = cfg["windows"]
        return windows_task("install", "-Time", spec["time"], "-Days", ",".join(DAYS[d] for d in spec["days"]))
    code = windows_task("remove")
    if cfg["method"] == "python":
        say("Chọn cách python: chạy `scripts\\daily.py serve` và để terminal mở.")
    return code


def build_scheduler(spec: dict, job=run_job):
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    hour, minute = (int(x) for x in spec["time"].split(":"))
    scheduler = BlockingScheduler()
    trigger = CronTrigger(day_of_week=",".join(spec["days"]), hour=hour, minute=minute, timezone=spec["timezone"])
    # lỡ giờ vì máy ngủ: còn trong 6 tiếng thì chạy bù một lần
    scheduler.add_job(job, trigger, id="daily", coalesce=True, max_instances=1, misfire_grace_time=6 * 3600)
    return scheduler


def serve(cfg: dict) -> int:
    if cfg["method"] != "python":
        say(f"schedule.json đang chọn method = {cfg['method']!r}; đổi thành 'python' rồi chạy `apply`.")
        return 2
    spec = cfg["python"]
    scheduler = build_scheduler(spec)
    say(f"Đang canh giờ: {spec['time']} {spec['timezone']} ({', '.join(spec['days'])}). Ctrl+C để dừng.")
    try:
        scheduler.start()
    except KeyboardInterrupt:
        say("Đã dừng.")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "apply", "serve", "status"))
    command = parser.parse_args(argv).command
    if command == "run":
        return run_job()
    cfg = load_config()
    if command == "apply":
        return apply(cfg)
    if command == "serve":
        return serve(cfg)
    say(f"method = {cfg['method']}")
    return windows_task("status")


if __name__ == "__main__":
    sys.exit(main())
