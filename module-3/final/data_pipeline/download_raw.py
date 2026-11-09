"""Tải toàn bộ dữ liệu thô vào ``final/data/raw/``.

Mỗi chuỗi một file CSV (cột ``date,<tên>``), giá trị đúng như nguồn công bố: chưa
lùi ngày, chưa điền chỗ trống. File ``_manifest.json`` ghi mỗi chuỗi lấy từ nguồn
nào, bao nhiêu dòng, tải lúc nào, để dữ liệu dùng trong luận văn truy được về gốc.

Dùng cho lần tải đầu tiên hoặc khi muốn tải lại từ đầu; cập nhật hằng ngày thì
dùng ``update_daily``. Chạy từ thư mục ``module-3/``::

    python -m final.data_pipeline.download_raw            # file nào đã có thì dùng lại
    python -m final.data_pipeline.download_raw --refresh  # tải lại tất cả
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from final.data_pipeline import sources

# Thư mục module-3/final; mọi đường dẫn trong config/data.yaml tính từ đây.
FINAL = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    """Đọc ``final/config/data.yaml`` (danh sách nguồn, độ trễ, mốc thời gian...)."""
    return yaml.safe_load((FINAL / "config" / "data.yaml").read_text(encoding="utf-8"))


def _fetch(name: str, spec: dict, start: str, cache: dict) -> tuple[pd.Series, str]:
    """Tải một chuỗi theo khai báo ``spec`` trong config, từ ngày ``start``.

    Trả về (chuỗi, mô tả nguồn thực tế đã dùng). Mô tả được ghi vào manifest, nên
    biết được lần tải đó lấy từ FRED hay từ Treasury dự phòng.

    - ``cache`` giữ file GPR đã tải, để ba cột GPR chỉ tải một lần.
    - Với ``kind: fred``: thử FRED trước; lỗi kết nối thì chuyển sang ``fallback``
      (Treasury) nếu config có khai báo, không có thì báo lỗi.
    """
    kind = spec["kind"]
    if kind == "yahoo":
        return sources.fetch_yahoo(spec["ticker"], name, start), f"Yahoo {spec['ticker']}"
    if kind == "nyfed_effr":
        return sources.fetch_nyfed_effr(name, start), "NY Fed markets API (EFFR)"
    if kind == "gpr":
        if "gpr" not in cache:
            cache["gpr"] = sources.fetch_gpr_workbook()
        return sources.fetch_gpr(cache["gpr"], spec["column"], name), \
            f"Caldara-Iacoviello {spec['column']}"
    if kind == "gld":
        return sources.fetch_gld_tonnes(name), "SPDR Gold Shares GLD archive"
    if kind == "cftc":
        return sources.fetch_cftc_net(name, start), "CFTC COT legacy futures-only (088691)"
    if kind == "fred":
        try:
            return sources.fetch_fred(spec["series_id"], name), f"FRED {spec['series_id']}"
        except RuntimeError as error:
            fallback = spec.get("fallback")
            if not fallback:
                raise
            print(f"    FRED unreachable ({str(error)[:60]}...) -> U.S. Treasury")
            series = sources.fetch_treasury(fallback["curve"], fallback.get("column"), name, start)
            return series, f"U.S. Treasury {fallback['curve']} curve (thay FRED {spec['series_id']})"
    raise ValueError(f"unknown source kind {kind!r} for {name!r}")


def download_all(config: dict, refresh: bool = False) -> dict[str, pd.Series]:
    """Tải mọi chuỗi trong config, ghi mỗi chuỗi ra ``raw/<tên>.csv``.

    - Tải từ ``raw_buffer_start`` (sớm hơn ``start`` một tháng) để phiên đầu năm
      2003 đã có giá trị "hôm trước" sau khi lùi 1 ngày.
    - File đã có sẵn thì dùng lại, trừ khi ``refresh=True``: mạng lỗi giữa chừng
      thì không mất các chuỗi đã tải xong.
    - Cập nhật ``_manifest.json`` cho các chuỗi vừa tải.

    Trả về dict {tên: chuỗi} để nơi gọi dùng tiếp nếu cần.
    """
    data_cfg = config["data"]
    raw_dir = FINAL / data_cfg["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    start = data_cfg["raw_buffer_start"]
    cache: dict = {}
    out: dict[str, pd.Series] = {}

    for name, spec in data_cfg["sources"].items():
        path = raw_dir / f"{name}.csv"
        if path.exists() and not refresh:
            series = read_raw(path)
            tag = "cached"
        else:
            series, origin = _fetch(name, spec, start, cache)
            # FRED và GPR trả cả lịch sử dài; chỉ giữ từ mốc buffer trở đi.
            series = series[series.index >= pd.Timestamp(start)]
            series.to_csv(path, header=True)
            manifest[name] = {
                "source": origin,
                "rows": int(len(series)),
                "first": str(series.index[0].date()),
                "last": str(series.index[-1].date()),
                "downloaded": datetime.now().isoformat(timespec="seconds"),
            }
            tag = origin
        out[name] = series
        print(f"  {name:11} {series.index[0].date()} -> {series.index[-1].date()} "
              f"{len(series):>6} rows  [{tag}]")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def read_raw(path: Path) -> pd.Series:
    """Đọc lại một file ``raw/<tên>.csv`` thành ``pd.Series`` (index ngày).

    Làm tròn 6 chữ số giống ``sources._clean``, để chuỗi cũ đọc từ đĩa và chuỗi
    mới tải về so sánh được chính xác khi cập nhật hằng ngày.
    """
    frame = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return frame.iloc[:, 0].round(6)


def main() -> None:
    """Điểm chạy dòng lệnh: đọc tham số ``--refresh`` rồi gọi ``download_all``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="tải lại tất cả các chuỗi")
    args = parser.parse_args()
    print(f"Downloading raw series -> {FINAL / 'data/raw'}")
    download_all(load_config(), refresh=args.refresh)


if __name__ == "__main__":
    main()
