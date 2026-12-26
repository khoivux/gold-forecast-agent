"""Dataset thử nghiệm thứ hai (và thứ ba...): chạy cùng 4 pipeline × 4 model trên một bảng feature khác để so MAE,
DA, MSE, RMSE với dataset chính.

Chỉ dùng cho thí nghiệm (``tune``, ``run``, ``tables``, ``reproduce`` với ``--data <tên>``). Dự báo hằng ngày, web, XAI
và ``concepts.yaml`` vẫn dùng dataset chính (snapshot trong ``experiment.yaml``); không lệnh nào ở đây đụng tới chúng.

Mỗi dataset nằm ở ``final/data/datasets/<tên>/``: ``features_daily.csv`` (bản đã chuẩn hoá cột) và ``dataset.json``
(feature, cột σ, ngày bắt đầu, SHA-256). Kết quả ghi vào ``final/results/data_<tên>/`` (cùng cấu trúc
``<thiết kế>/<model>/seed<k>/`` như kết quả chính). Siêu tham số: ``config/tuned_<tên>.yaml`` nếu đã tune riêng,
không thì dùng ``tuned.yaml`` của dataset chính.

File CSV đưa vào cần:

- cột ngày: ``timestamp`` hoặc ``date`` (hoặc cột đầu tiên), mỗi dòng một phiên;
- các cột feature (mặc định: mọi cột số trừ ngày, ``gold_price``, ``target_return``; chọn bằng ``--features``);
- nhãn ``target_return`` = ln(P_{t+1}/P_t), hoặc cột ``gold_price`` để tự tính;
- cột σ để chia nhãn (mặc định ``vol_20``), hoặc ``gold_price`` để tự tính σ20 như ``vol_20`` của data-pipeline
  (độ lệch chuẩn 20 lợi suất gần nhất, ddof = 1).

Feature phải đã lùi đúng thời điểm (point-in-time) như dataset chính; script không kiểm tra được điều đó. Dòng đầu
thiếu feature (khởi động cửa sổ trượt) bị bỏ; thiếu ở giữa thì báo lỗi, không tự điền.

Chạy từ ``ocl-xai/``::

    python -m final.experiment.datasets add duong/toi/file.csv --name f5 --features ret_1 mom_5 vol_20 dxy_ret_5 oil_ret_5
    python -m final.experiment.datasets list
    python -m final.experiment.run --data f5 --design A
    python -m final.experiment.tables --data f5
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from final.experiment.config import FINAL, load_experiment
from final.features.schema import TARGET
from final.snapshot import _sha256

DATA_DIR = FINAL / "data" / "datasets"
FILE = "features_daily.csv"
MANIFEST = "dataset.json"
PRICE = "gold_price"
SIGMA_WINDOW = 20
COMPUTED_SIGMA = "sigma_20"       # tên cột σ khi tự tính từ gold_price


def folder(name: str) -> Path:
    return DATA_DIR / name


def _read_csv(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    date = next((c for c in ("timestamp", "date") if c in raw.columns), raw.columns[0])
    frame = raw.drop(columns=date)
    frame.index = pd.DatetimeIndex(pd.to_datetime(raw[date]), name="timestamp")
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("cột ngày phải tăng dần và không trùng")
    return frame


def build(raw: pd.DataFrame, features: list[str] | None, sigma: str) -> tuple[pd.DataFrame, dict]:
    """Chuẩn hoá bảng đưa vào thành ``timestamp, <feature>, [σ], target_return`` + thông tin cho manifest."""
    if features is None:
        features = [c for c in raw.columns if c not in (PRICE, TARGET, COMPUTED_SIGMA)
                    and pd.api.types.is_numeric_dtype(raw[c])]
    missing = [c for c in features if c not in raw.columns]
    if missing or not features:
        raise ValueError(f"không có cột feature {missing or '(trống)'}")

    if TARGET in raw.columns:
        target = raw[TARGET].astype(float)
    elif PRICE in raw.columns:
        target = np.log(raw[PRICE].shift(-1) / raw[PRICE])
    else:
        raise ValueError(f"cần cột {TARGET} hoặc {PRICE} để có nhãn")

    frame = raw[features].astype(float)
    if sigma in raw.columns:
        sigma_column = sigma
        if sigma not in features:
            frame[sigma] = raw[sigma].astype(float)
    elif PRICE in raw.columns:
        sigma_column = COMPUTED_SIGMA
        frame[COMPUTED_SIGMA] = np.log(raw[PRICE] / raw[PRICE].shift(1)).rolling(SIGMA_WINDOW).std(ddof=1)
    else:
        raise ValueError(f"không có cột σ '{sigma}' và không có {PRICE} để tự tính")
    frame[TARGET] = target

    inputs = frame[list(dict.fromkeys([*features, sigma_column]))]
    ready = inputs.notna().all(axis=1) & (frame[sigma_column] > 0)
    if not ready.any():
        raise ValueError("không có phiên nào đủ feature và σ > 0")
    start = ready.idxmax()
    bad = ~ready.loc[start:]
    if bad.any():
        dates = ", ".join(f"{d:%Y-%m-%d}" for d in bad[bad].index[:5])
        raise ValueError(f"thiếu feature hoặc σ ≤ 0 sau phiên bắt đầu {start:%Y-%m-%d}: {dates}"
                         + (" ..." if bad.sum() > 5 else ""))
    frame = frame.loc[start:]
    if frame[TARGET].iloc[:-1].isna().any():
        raise ValueError(f"{TARGET} thiếu ở giữa bảng (chỉ phiên cuối được trống)")
    info = {"features": features, "sigma_column": sigma_column, "start": f"{start:%Y-%m-%d}",
            "rows": len(frame), "first": f"{frame.index[0]:%Y-%m-%d}", "last": f"{frame.index[-1]:%Y-%m-%d}"}
    return frame, info


def runnable(info: dict, config: dict) -> dict[str, str]:
    """Thiết kế nào chạy được trên khoảng ngày của dataset (cần có phiên trước online_end và sau test_start)."""
    first, last = pd.Timestamp(info["first"]), pd.Timestamp(info["last"])
    out = {}
    for name, spec in config["designs"].items():
        end = pd.Timestamp(spec.get("data_end") or last)
        ok = first <= pd.Timestamp(spec["online_end"]) and pd.Timestamp(spec["test_start"]) < min(last, end)
        out[name] = "được" if ok else "không (dữ liệu không phủ đoạn học hoặc đoạn test)"
    return out


def add(csv: Path, name: str, features: list[str] | None = None, sigma: str = "vol_20") -> dict:
    """Chép ``csv`` thành dataset ``name`` (không ghi đè dataset đã có)."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("tên dataset chỉ gồm chữ, số, '_' và '-'")
    target = folder(name)
    if target.exists():
        raise FileExistsError(f"đã có dataset {name} ({target}); xoá thư mục đó nếu muốn tạo lại")
    frame, info = build(_read_csv(csv), features, sigma)
    target.mkdir(parents=True)
    frame.to_csv(target / FILE, float_format="%.10g")
    manifest = {"name": name, "source": str(Path(csv).resolve()), "created": datetime.now().isoformat(timespec="seconds"),
                **info, "sha256": _sha256(target / FILE)}
    (target / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def load(name: str) -> tuple[pd.DataFrame, dict]:
    """Bảng và manifest của dataset ``name``; kiểm SHA-256 (file bị sửa tay → lỗi)."""
    target = folder(name)
    if not (target / MANIFEST).exists():
        known = ", ".join(sorted(p.name for p in DATA_DIR.glob("*") if (p / MANIFEST).exists())) or "chưa có"
        raise FileNotFoundError(f"không có dataset {name} (đã có: {known}); tạo bằng python -m final.experiment.datasets add")
    manifest = json.loads((target / MANIFEST).read_text(encoding="utf-8"))
    if _sha256(target / FILE) != manifest["sha256"]:
        raise ValueError(f"{target / FILE} khác SHA-256 trong {MANIFEST} (file đã bị sửa)")
    frame = pd.read_csv(target / FILE, index_col="timestamp", parse_dates=True)
    return frame, manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    new = sub.add_parser("add", help="tạo dataset từ một file CSV")
    new.add_argument("csv", type=Path)
    new.add_argument("--name", required=True)
    new.add_argument("--features", nargs="+", help="mặc định: mọi cột số trừ ngày, gold_price, target_return")
    new.add_argument("--sigma", default="vol_20", help="cột σ chia nhãn; không có thì tự tính từ gold_price")
    sub.add_parser("list", help="liệt kê các dataset đã tạo")
    args = parser.parse_args(argv)

    if args.command == "list":
        for path in sorted(DATA_DIR.glob(f"*/{MANIFEST}")):
            m = json.loads(path.read_text(encoding="utf-8"))
            print(f"{m['name']}: {len(m['features'])} feature, {m['first']} → {m['last']} ({m['rows']} phiên), σ = {m['sigma_column']}")
        return
    manifest = add(args.csv, args.name, args.features, args.sigma)
    print(f"→ {folder(args.name)}")
    print(f"  {len(manifest['features'])} feature: {', '.join(manifest['features'])}")
    print(f"  σ = {manifest['sigma_column']}; {manifest['first']} → {manifest['last']}, {manifest['rows']} phiên")
    for design, verdict in runnable(manifest, load_experiment()).items():
        print(f"  thiết kế {design}: {verdict}")


if __name__ == "__main__":
    main()
