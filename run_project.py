"""Chạy trọn vòng đời của dự án trên máy (localhost), một lệnh:

    1. Dữ liệu (module-1): chưa có database → tải lịch sử từ 2003 (``scripts.backfill``); đã có → cập nhật các
       phiên mới (``data_agent.scheduler --once``). Feature Store 21 feature ghi vào bảng ``features_daily``.
    2. Mô hình (module-3): ``final.experiment.forecast_xai`` đọc ``features_daily``, học online + continual
       (SGD + P3: replay, phát hiện drift, học tăng cường) TĂNG DẦN từ trạng thái đã lưu, dự báo phiên kế tiếp,
       tính XAI (attribution → concept → evidence) và lời giải thích (Claude nếu có ``ANTHROPIC_API_KEY``,
       không thì bản mặc định dựng từ XAI + concept).
    3. Web: ``final.experiment.api`` phục vụ trang ``http://127.0.0.1:8001/`` và API cho Agent của module-1.

Chạy từ thư mục gốc (Python bất kỳ, chỉ dùng thư viện chuẩn; mỗi module chạy bằng ``.venv`` của nó nếu có)::

    python run_project.py                 # cả 3 bước, rồi mở trình duyệt
    python run_project.py --skip-data     # bỏ bước 1 (dùng dữ liệu đã có)
    python run_project.py --no-serve      # chỉ bước 1 và 2 (ví dụ chạy theo lịch hằng ngày)
    python run_project.py --serve-only    # chỉ mở web trên kết quả đã có
    python run_project.py --rebuild       # học lại mô hình từ 2003 thay vì học tăng dần
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
M1 = ROOT / "module-1"
M3 = ROOT / "module-3"


def python_of(module_dir: Path) -> str:
    """``.venv`` của module nếu có, không thì Python đang chạy file này."""
    venv = module_dir / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return str(venv) if venv.exists() else sys.executable


def run(step: str, module_dir: Path, *args: str) -> None:
    """Chạy một lệnh ``python -m ...`` trong thư mục module; lỗi thì dừng cả vòng."""
    cmd = [python_of(module_dir), "-m", *args]
    print(f"\n=== {step} ===\n$ ({module_dir.name}) {' '.join(cmd[1:])}", flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    started = time.time()
    code = subprocess.call(cmd, cwd=module_dir, env=env)
    if code != 0:
        sys.exit(f"Bước '{step}' lỗi (mã {code}).")
    print(f"--- xong sau {time.time() - started:.0f} giây", flush=True)


def has_features() -> bool:
    """Database của module-1 (PostgreSQL hoặc SQLite, theo ``module-1/.env``) đã có bảng features_daily chưa."""
    code = ("import sys; from data_agent import storage; "
            "sys.exit(0 if storage.has_table(storage.FEATURE_TABLE) else 3)")
    result = subprocess.call([python_of(M1), "-c", code], cwd=M1, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if result not in (0, 3):
        sys.exit("Không mở được database của module-1. Nếu dùng PostgreSQL, bật server: "
                 "powershell -ExecutionPolicy Bypass -File module-1/scripts/postgres.ps1")
    return result == 0


def main() -> None:
    for stream in (sys.stdout, sys.stderr):      # Windows: đầu ra chuyển vào file mặc định cp1252, không in được tiếng Việt
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap =argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-data", action="store_true", help="không tải / cập nhật dữ liệu")
    ap.add_argument("--no-serve", action="store_true", help="không mở web sau khi dự báo")
    ap.add_argument("--serve-only", action="store_true", help="chỉ mở web trên kết quả đã có")
    ap.add_argument("--rebuild", action="store_true", help="học lại mô hình từ đầu")
    ap.add_argument("--no-llm", action="store_true", help="không gọi Claude, dùng giải thích mặc định")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    if not args.serve_only:
        if not args.skip_data:
            if has_features():
                run("1. Cập nhật dữ liệu (module-1)", M1, "data_agent.scheduler", "--once")
            else:
                run("1. Tải dữ liệu lịch sử từ 2003 (module-1, lần đầu, vài phút)", M1, "scripts.backfill")
        if not has_features():
            sys.exit("Chưa có Feature Store (bảng features_daily) trong database của module-1.")
        model_args = ["final.experiment.forecast_xai"] + (["--rebuild"] if args.rebuild else []) \
            + (["--no-llm"] if args.no_llm else [])
        run("2. Học online + continual, dự báo, XAI, giải thích (module-3)", M3, *model_args)

    if args.no_serve:
        return
    url = f"http://127.0.0.1:{args.port}/"
    print(f"\n=== 3. Web: {url} (Ctrl+C để dừng) ===", flush=True)
    api_args = ["final.experiment.api", "--port", str(args.port)] + (["--no-llm"] if args.no_llm else [])
    server = subprocess.Popen([python_of(M3), "-m", *api_args], cwd=M3,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    try:
        if not args.no_browser:
            import urllib.request
            for _ in range(60):                     # đợi server sẵn sàng rồi mới mở trình duyệt
                try:
                    urllib.request.urlopen(url + "health", timeout=1)
                    webbrowser.open(url)
                    break
                except OSError:
                    if server.poll() is not None:
                        break
                    time.sleep(0.5)
        server.wait()
    except KeyboardInterrupt:
        server.terminate()


if __name__ == "__main__":
    main()
