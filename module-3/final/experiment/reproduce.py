"""Kiểm tra tái lập: dựng lại mọi kết quả đã lưu rồi so TỪNG BYTE với file trong ``final/results/``.

Không ghi gì vào ``results/``: lượt chạy so trong bộ nhớ, bảng và hình ghi vào thư mục tạm rồi so.

- ``runs``: chạy lại mọi lượt ``results/<thiết kế>/<model>/seed<n>/`` (A, B, A_noexam), so ``predictions.csv``,
  ``drift_events*.csv``, ``weights_*.csv`` và phần đếm trong ``run_info.json`` (``cost``, trừ thời gian).
- ``tables``: ``metrics_all_pipelines.{md,csv}`` và ``metrics_all_pipelines_ranking.csv`` (``tables.py``).
- ``storage``: ``results/cost/A/min_storage*`` (``min_storage.py``).
- ``figures``: hình 6 (``figures.py``), hình 7 (``results/cost/fig7_pipeline_cost.py``, từ số đo đã lưu) và hình 8
  (``drift_figure.py``).

Không kiểm: thời gian đo trong ``results/cost/`` (số đo, đổi theo máy — ``cost.py`` tự kiểm dự báo của nó trùng
``predictions.csv``), model đã lưu (``.pkl.gz``, có phần Java), và ``tune`` / ``calibrate_detectors`` (đầu vào của mọi
lượt, chạy lâu; kết quả của chúng nằm trong ``config/tuned.yaml``, ``config/detectors.yaml``).

Chạy từ ``module-3/``::

    python -m final.experiment.reproduce                    # mọi phần (vài phút, ARF/SGBR chậm nhất)
    python -m final.experiment.reproduce --only tables figures
    python -m final.experiment.reproduce --only runs --designs A --models sgd
    python -m final.experiment.reproduce --data f5        # dataset thử nghiệm phụ: chỉ runs và tables

Thoát mã 1 nếu có file lệch.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from final.experiment.config import DESIGNS, MODELS, RESULTS_DIR, results_dir
from final.experiment.run import drift_file
from final.experiment.runner import RunResult, Setup

PARTS = ("runs", "tables", "storage", "figures")
RUN_DESIGNS = ("A", "B", "A_noexam")
TABLE_FILES = ("metrics_all_pipelines.md", "metrics_all_pipelines.csv", "metrics_all_pipelines_ranking.csv")
STORAGE_FILES = ("min_storage.csv", "min_storage_windows.csv", "min_storage.json")
FIG7_INPUTS = ("retrain.csv", "summary.csv", "min_storage.csv")


def _bytes(data: bytes) -> bytes:
    """Bỏ khác biệt xuống dòng (CRLF khi ghi trên Windows, LF khi git checkout)."""
    return data.replace(b"\r\n", b"\n")


def _csv(frame: pd.DataFrame, **kwargs) -> bytes:
    """CSV đúng như ``to_csv`` ghi ra file."""
    buf = io.StringIO()
    frame.to_csv(buf, lineterminator="\n", **kwargs)
    return buf.getvalue().encode("utf-8")


def same_file(new: Path, saved: Path) -> bool:
    return saved.exists() and _bytes(new.read_bytes()) == _bytes(saved.read_bytes())


# ---------------------------------------------------------------------------------------------------- lượt chạy

def compare_run(result: RunResult, folder: Path) -> list[str]:
    """Tên các file của lượt ``folder`` lệch với lần chạy lại (rỗng = trùng hết)."""
    bad = []
    if _csv(result.predictions, float_format="%.10g") != _bytes((folder / "predictions.csv").read_bytes()):
        bad.append("predictions.csv")
    for pipeline, events in result.drift.items():
        if _csv(events, index=False) != _bytes((folder / drift_file(pipeline)).read_bytes()):
            bad.append(drift_file(pipeline))
    for pipeline, frame in result.weights.items():
        path = folder / f"weights_{pipeline}.csv"
        if path.exists() and _csv(frame, float_format="%.10g") != _bytes(path.read_bytes()):
            bad.append(path.name)
    saved = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))["cost"]
    counts = {k: v for k, v in result.cost.items() if not k.startswith("seconds")}
    if counts != {k: v for k, v in saved.items() if not k.startswith("seconds")}:
        bad.append("run_info.json (cost)")
    return bad


def check_runs(designs: list[str], models: list[str], data: str | None = None) -> dict[str, list[str]]:
    report = {}
    for design in designs:
        folders = [f for m in models for f in sorted((results_dir(data) / design / m).glob("seed*"))]
        if not folders:
            continue
        setup = Setup.load(design, data=data)
        for folder in folders:
            model, seed = folder.parent.name, int(folder.name.removeprefix("seed"))
            key = f"{design}/{model}/seed{seed}"
            report[key] = compare_run(setup.run(model, seed), folder)
            print(f"  {key}: {'trùng' if not report[key] else 'LỆCH ' + ', '.join(report[key])}", flush=True)
    return report


# ---------------------------------------------------------------------------------------------- bảng, hình, lưu trữ

def check_files(names: tuple[str, ...], new_dir: Path, saved_dir: Path, label: str) -> dict[str, list[str]]:
    bad = [n for n in names if not same_file(new_dir / n, saved_dir / n)]
    print(f"  {label}: {'trùng' if not bad else 'LỆCH ' + ', '.join(bad)}", flush=True)
    return {label: bad}


def check_tables(tmp: Path, data: str | None = None) -> dict[str, list[str]]:
    from final.experiment import tables

    saved = results_dir(data)
    designs = DESIGNS if data is None else tuple(d for d in DESIGNS if (saved / d).exists())
    tables.main(tmp, data, designs)
    return check_files(TABLE_FILES, tmp, saved, "bảng")


def check_storage(tmp: Path) -> dict[str, list[str]]:
    from final.experiment import min_storage

    min_storage.main(["--design", "A", "--out", str(tmp)])
    return check_files(STORAGE_FILES, tmp, RESULTS_DIR / "cost" / "A", "min_storage (A)")


def check_figures(tmp: Path) -> dict[str, list[str]]:
    from final.experiment import drift_figure, figures

    saved = RESULTS_DIR / "figures"
    out = tmp / "figures"
    names = [p.name for p in figures.render([6], out)]
    drift_figure.main(out / drift_figure.OUT.name)
    names.append(drift_figure.OUT.name)
    # hình 7: chạy script trên bản sao số đo đã lưu (script ghi vào ../figures cạnh nó)
    cost = tmp / "cost"
    (cost / "A").mkdir(parents=True)
    script = RESULTS_DIR / "cost" / "fig7_pipeline_cost.py"
    shutil.copy(script, cost / script.name)
    for name in FIG7_INPUTS:
        shutil.copy(RESULTS_DIR / "cost" / "A" / name, cost / "A" / name)
    subprocess.run([sys.executable, str(cost / script.name)], check=True, stdout=subprocess.DEVNULL)
    names.append("fig7_pipeline_cost.png")
    return check_files(tuple(names), out, saved, "hình")


# ---------------------------------------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--designs", nargs="+", choices=RUN_DESIGNS, default=list(RUN_DESIGNS), help="cho phần runs")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS), help="cho phần runs")
    parser.add_argument("--data", help="dataset thử nghiệm phụ (datasets.py): chỉ kiểm runs và tables")
    args = parser.parse_args(argv)
    if args.data is not None:
        args.only = [p for p in args.only if p in ("runs", "tables")]

    report: dict[str, list[str]] = {}
    with tempfile.TemporaryDirectory(prefix="reproduce_") as tmp_name:
        tmp = Path(tmp_name)
        for part in args.only:
            print(f"[{part}]", flush=True)
            if part == "runs":
                report |= check_runs(args.designs, args.models, args.data)
            elif part == "tables":
                (tmp / part).mkdir()
                report |= check_tables(tmp / part, args.data)
            else:
                (tmp / part).mkdir()
                report |= {"storage": check_storage, "figures": check_figures}[part](tmp / part)
    bad = {k: v for k, v in report.items() if v}
    print(f"{len(report) - len(bad)}/{len(report)} mục trùng từng byte" + ("" if not bad else f"; LỆCH: {bad}"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
