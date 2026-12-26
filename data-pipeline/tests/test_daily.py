"""Cấu hình lịch chạy hằng ngày (schedule.json + scripts/daily.py ở thư mục gốc)."""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("daily", ROOT / "scripts" / "daily.py")
daily = importlib.util.module_from_spec(spec)
spec.loader.exec_module(daily)


def _config(tmp_path, **changes):
    cfg = json.loads((ROOT / "schedule.json").read_text(encoding="utf-8"))
    cfg.update(changes)
    path = tmp_path / "schedule.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


@pytest.mark.parametrize("method", ["windows", "python", "off"])
def test_repo_config_is_valid_for_every_method(tmp_path, method):
    assert daily.load_config(_config(tmp_path, method=method))["method"] == method


@pytest.mark.parametrize("changes", [
    {"method": "both"},
    {"method": "windows", "windows": {"time": "25:00", "days": ["tue"]}},
    {"method": "windows", "windows": {"time": "13:00", "days": ["thu3"]}},
])
def test_bad_config_is_rejected(tmp_path, changes):
    with pytest.raises(ValueError):
        daily.load_config(_config(tmp_path, **changes))


def test_apply_installs_only_for_windows(monkeypatch):
    calls = []
    monkeypatch.setattr(daily, "windows_task", lambda *a: calls.append(a) or 0)
    daily.apply({"method": "windows", "windows": {"time": "14:05", "days": ["tue", "sat"]}})
    daily.apply({"method": "python"})
    daily.apply({"method": "off"})
    assert calls == [("install", "-Time", "14:05", "-Days", "Tuesday,Saturday"), ("remove",), ("remove",)]


def test_python_scheduler_follows_configured_timezone():
    scheduler = daily.build_scheduler({"timezone": "America/New_York", "time": "00:30", "days": ["tue"]}, job=print)
    trigger = scheduler.get_jobs()[0].trigger
    now = datetime(2026, 12, 3, 12, 0, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))
    following = trigger.get_next_fire_time(None, now).astimezone(ZoneInfo("Asia/Ho_Chi_Minh"))
    assert following == datetime(2026, 12, 8, 12, 30, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))


def test_serve_refuses_other_method():
    assert daily.serve({"method": "windows"}) == 2
