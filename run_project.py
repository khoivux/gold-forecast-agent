"""Chạy trọn vòng đời của dự án trên máy (localhost), một lệnh:

    1. Dữ liệu (data-pipeline): chưa có database → tải lịch sử từ 2003 (``scripts.backfill``); đã có → cập nhật các
       phiên mới (``data_agent.scheduler --once``). Feature Store 21 feature ghi vào bảng ``features_daily``.
    2. Mô hình (ocl-xai): ``final.experiment.forecast_xai`` đọc ``features_daily``, học online + continual
       (SGD + P3: replay, phát hiện drift, học tăng cường) TĂNG DẦN từ trạng thái đã lưu, dự báo phiên kế tiếp,
       tính XAI (attribution → concept → evidence) và lời giải thích (Claude nếu có ``ANTHROPIC_API_KEY``,
       không thì bản mặc định dựng từ XAI + concept).
    3. Lịch sử (data-pipeline): ``data_agent.forecast_history`` lưu dự báo vào bảng ``forecast_history``.
    4. Web (data-pipeline, ``http://127.0.0.1:3333/``): nến + lịch sử từ database, dự báo + giải thích từ API của
       ocl-xai (``final.experiment.api``, cổng 3334, cũng là nơi Agent hỏi dự báo, XAI và drift).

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
M1 = ROOT / "data-pipeline"
M3 = ROOT / "ocl-xai"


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
    """Database của data-pipeline (PostgreSQL hoặc SQLite, theo ``data-pipeline/.env``) đã có bảng features_daily chưa."""
    code = ("import sys; from data_agent import storage; "
            "sys.exit(0 if storage.has_table(storage.FEATURE_TABLE) else 3)")
    result = subprocess.call([python_of(M1), "-c", code], cwd=M1, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if result not in (0, 3):
        sys.exit("Không mở được database của data-pipeline. Nếu dùng PostgreSQL, bật server: "
                 "powershell -ExecutionPolicy Bypass -File data-pipeline/scripts/postgres.ps1")
    return result == 0


def main() -> None:
    for stream in (sys.stdout, sys.stderr):      # Windows: đầu ra chuyển vào file mặc định cp1252, không in được tiếng Việt
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-data", action="store_true", help="không tải / cập nhật dữ liệu")
    ap.add_argument("--no-serve", action="store_true", help="không mở web sau khi dự báo")
    ap.add_argument("--serve-only", action="store_true", help="chỉ mở web trên kết quả đã có")
    ap.add_argument("--rebuild", action="store_true", help="học lại mô hình từ đầu")
    ap.add_argument("--no-llm", action="store_true", help="không gọi Claude, dùng giải thích mặc định")
    ap.add_argument("--port", type=int, default=3333, help="cổng trang web (data-pipeline)")
    ap.add_argument("--model-port", type=int, default=3334, help="cổng API mô hình (ocl-xai)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    if not args.serve_only:
        if not args.skip_data:
            if has_features():
                run("1. Cập nhật dữ liệu (data-pipeline)", M1, "data_agent.scheduler", "--once")
            else:
                run("1. Tải dữ liệu lịch sử từ 2003 (data-pipeline, lần đầu, vài phút)", M1, "scripts.backfill")
        if not has_features():
            sys.exit("Chưa có Feature Store (bảng features_daily) trong database của data-pipeline.")
        model_args = ["final.experiment.forecast_xai"] + (["--rebuild"] if args.rebuild else []) \
            + (["--no-llm"] if args.no_llm else [])
        run("2. Học online + continual, dự báo, XAI, giải thích (ocl-xai)", M3, *model_args)
        run("3. Lưu lịch sử dự báo (data-pipeline)", M1, "data_agent.forecast_history")

    if args.no_serve:
        return
    serve(args)


def wait_until_up(url: str, procs: list[subprocess.Popen]) -> bool:
    import urllib.request
    for _ in range(120):
        try:
            urllib.request.urlopen(url, timeout=1)
            return True
        except OSError:
            if any(p.poll() is not None for p in procs):
                return False
            time.sleep(0.5)
    return False


def serve(args) -> None:
    """Bật API mô hình (ocl-xai) và trang web (data-pipeline), mở trình duyệt, đợi đến khi bấm Ctrl+C."""
    model_url, web_url = f"http://127.0.0.1:{args.model_port}", f"http://127.0.0.1:{args.port}"
    print(f"\n=== 4. Web: {web_url}/  (API mô hình: {model_url}/docs; Ctrl+C để dừng) ===", flush=True)
    base = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    model = subprocess.Popen([python_of(M3), "-m", "final.experiment.api", "--port", str(args.model_port)]
                             + (["--no-llm"] if args.no_llm else []), cwd=M3, env=base)
    # Agent và trang web của data-pipeline hỏi mô hình qua địa chỉ này (không đặt thì Agent trả số mô phỏng)
    web_env = {**base, "MODEL_API_URL": model_url, "M2_XAI_URL": model_url, "M3_CONTINUAL_URL": model_url}
    web = subprocess.Popen([python_of(M1), "-m", "uvicorn", "api.main:app", "--port", str(args.port)], cwd=M1,
                           env=web_env)
    procs = [model, web]
    try:
        if wait_until_up(model_url + "/health", procs) and wait_until_up(web_url + "/health", procs):
            if not args.no_browser:
                webbrowser.open(web_url + "/")
        else:
            print("Một máy chủ không khởi động được, xem thông báo lỗi ở trên.", flush=True)
        while all(p.poll() is None for p in procs):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()
