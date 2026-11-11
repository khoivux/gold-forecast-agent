"""Chạy thử nghiệm chính: 4 model × 3 pipeline trên một thiết kế đánh giá (protocol mục 3.5, 5, 6).

Mỗi (thiết kế, model, seed) là **một lượt** chạy P1/P2/P3 chung. Kết quả ghi vào
``final/results/<thiết kế>/<model>/seed<k>/``. Script **không ghi đè** kết quả đã có: protocol chỉ cho chạy đoạn
test một lần (mục 6.4–6.5); muốn chạy lại phải xoá thư mục kết quả bằng tay và ghi rõ lý do.

Model được lưu trong ``models/`` của mỗi lượt (đọc lại bằng ``final.experiment.models.load_model``):
``start.pkl.gz`` (điểm xuất phát của P2/P3 sau pretrain), ``p1`` / ``p2`` / ``p3.pkl.gz`` (model cuối),
``regime<i>_p2`` / ``regime<i>_p3.pkl.gz`` (ảnh chụp cuối mỗi chế độ, thiết kế A). Model cây nặng (hàng trăm MB mỗi
lượt) nên không vào git — xem ``module-3/.gitignore``. Model tuyến tính có thêm
``weights_p2.csv`` / ``weights_p3.csv``: trọng số dùng để dự báo ở từng phiên online.

``--extract-models``: với lượt đã có kết quả nhưng chưa có ``models/``, chạy lại (tất định: cùng code, cùng seed),
**kiểm tra dự báo, drift và ma trận quên trùng khớp** với kết quả đã lưu, rồi mới ghi model. Không khớp → dừng.

Chạy từ ``module-3/``::

    python -m final.experiment.run --design A                       # 4 model, seed 1
    python -m final.experiment.run --design A --seeds 1 2 3 4 5     # độ vững: nhiều seed (mục 5.5)
    python -m final.experiment.run --design A --retrain             # thêm offline train lại mỗi 63 phiên (D12)
    python -m final.experiment.run --design A --seeds 1 2 3 4 5 --extract-models   # lấy model cho lượt đã chạy
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from final.data_pipeline.snapshot import load_snapshot
from final.experiment.config import RESULTS_DIR, load_detectors, load_experiment, load_tuned
from final.experiment.continual import ContinualConfig, DetectorConfig
from final.experiment.data import Dataset, Design, Prepared, prepare
from final.experiment.models import model_params, save_model
from final.experiment.runner import RunResult, run, run_offline_retrain

MODELS = ("sgd", "pa", "arf", "sgbr")
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "capymoa")


def run_dir(design: str, model: str, seed: int) -> Path:
    """Thư mục kết quả của một lượt chạy."""
    return RESULTS_DIR / design / model / f"seed{seed}"


def provenance(config: dict, params: dict, continual: ContinualConfig, detectors: dict, seed: int) -> dict:
    """Thông tin để tái lập: commit, phiên bản thư viện, SHA-256 snapshot, mọi tham số."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "final"], capture_output=True, text=True).stdout)
    _, _, manifest = load_snapshot(config["data"]["snapshot"])
    return {"git_commit": commit, "git_dirty": dirty, "python": platform.python_version(),
            "packages": {p: version(p) for p in PACKAGES}, "snapshot": manifest["tag"],
            "snapshot_sha256": manifest["sha256"], "seed": seed, "model_params": params,
            "continual": continual.__dict__, "detectors": detectors}


def save_models(result: RunResult, folder: Path) -> None:
    """Ghi model cuối, điểm xuất phát, ảnh chụp từng chế độ và đường đi trọng số (model tuyến tính)."""
    target = folder / "models"
    target.mkdir()
    for name, model in result.models.items():
        save_model(model, target / f"{name}.pkl.gz")
    for pipeline in ("p2", "p3"):             # ảnh chụp của P1 luôn trùng p1.pkl
        for regime, model in result.snapshots.get(pipeline, []):
            save_model(model, target / f"regime{regime}_{pipeline}.pkl.gz")
    for pipeline, frame in result.weights.items():
        frame.to_csv(folder / f"weights_{pipeline}.csv", float_format="%.10g")


def verify_same(result: RunResult, folder: Path) -> None:
    """Dự báo, mốc drift và ma trận quên của lần chạy lại phải trùng kết quả đã lưu (sai khác chỉ do làm tròn CSV)."""
    saved = pd.read_csv(folder / "predictions.csv", index_col="timestamp", parse_dates=True)
    new = result.predictions
    same = (saved.index.equals(new.index)
            and all(np.allclose(saved[p], new[p], rtol=1e-8, atol=1e-14) for p in ("p1", "p2", "p3")))
    drift = pd.read_csv(folder / "drift_events.csv", parse_dates=["timestamp"])
    same &= (drift["timestamp"].tolist() == result.drift_events["timestamp"].tolist()
             and drift["kinds"].tolist() == result.drift_events["kinds"].tolist())
    for pipeline, matrix in result.forgetting.items():
        stored = pd.read_csv(folder / f"forgetting_{pipeline}.csv").to_numpy()
        same &= np.allclose(stored, matrix, rtol=1e-8, atol=1e-14, equal_nan=True)
    if not same:
        raise RuntimeError(f"{folder}: chạy lại KHÔNG trùng kết quả đã lưu — không ghi model")


def save(result: RunResult, folder: Path, info: dict) -> None:
    """Ghi kết quả một lượt chạy (kể cả model)."""
    folder.mkdir(parents=True)
    result.predictions.to_csv(folder / "predictions.csv", float_format="%.10g")
    result.drift_events.to_csv(folder / "drift_events.csv", index=False)
    pd.Series(result.feature_warnings, name="timestamp").to_csv(folder / "feature_warnings.csv", index=False)
    for pipeline, matrix in result.forgetting.items():
        pd.DataFrame(matrix).to_csv(folder / f"forgetting_{pipeline}.csv", index=False, float_format="%.10g")
    (folder / "run_info.json").write_text(json.dumps({**info, "cost": result.cost}, indent=2, ensure_ascii=False,
                                                     default=str), encoding="utf-8")
    save_models(result, folder)


def run_one(prepared: Prepared, config: dict, tuned: dict, detectors: dict, model: str, seed: int,
            retrain: bool, extract: bool = False) -> None:
    """Một lượt (model, seed) của thiết kế đã chuẩn bị. ``extract``: chỉ lấy model cho lượt đã chạy."""
    folder = run_dir(prepared.design.name, model, seed)
    if extract and (not folder.exists() or (folder / "models").exists()):
        print(f"bỏ qua {folder} — chưa chạy hoặc đã có model")
        return
    if folder.exists() and not extract:
        print(f"bỏ qua {folder} — đã có kết quả (không ghi đè)")
        return
    params = model_params(config["models"][model], tuned["models"][model])
    continual = ContinualConfig.build(config["continual"], **tuned["continual"])   # chung cho 4 model
    result = run(prepared, model, params, continual, DetectorConfig.from_dict(detectors), seed,
                 config["continual"]["feature_ks"])
    if extract:
        verify_same(result, folder)
        save_models(result, folder)
        print(f"đã lấy model (trùng kết quả cũ) {folder}", flush=True)
        return
    save(result, folder, provenance(config, params, continual, detectors, seed))
    if retrain:
        series = run_offline_retrain(prepared, model, params, seed, config["offline_retrain_every"])
        series.to_csv(folder / "p1_retrain.csv", float_format="%.10g")
    print(f"xong {folder}  {result.cost}", flush=True)


def main() -> None:
    """Đọc tham số dòng lệnh rồi chạy."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--design", required=True, help="A, B, S2012, S2016, S2020")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--retrain", action="store_true", help="thêm offline train lại định kỳ (D12, thiết kế A)")
    parser.add_argument("--extract-models", action="store_true", help="lấy model cho lượt đã chạy (có kiểm tra)")
    args = parser.parse_args()
    if args.design == "tune":
        parser.error("thiết kế tune chạy bằng python -m final.experiment.tune")

    config = load_experiment()
    prepared = prepare(Dataset.load(config), Design.from_config(args.design, config), config)
    tuned, detectors = load_tuned(), load_detectors()
    for model in args.models:
        for seed in args.seeds:
            run_one(prepared, config, tuned, detectors, model, seed, args.retrain, args.extract_models)


if __name__ == "__main__":
    main()
