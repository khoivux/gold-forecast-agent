"""Căn các chuỗi thô theo lịch phiên giao dịch vàng → ``final/data/processed/gold_daily.csv``.

Ba quy tắc (lấy từ ``module-3/experiments/data_io/align.py`` — code cũ), đều để chống rò rỉ thông tin
tương lai:

1. **Lịch phiên vàng là lịch chuẩn.** Chỉ những ngày vàng COMEX có giá chốt mới
   thành một dòng; ``drop_sessions`` bỏ các ngày Yahoo vẫn ghi nhưng sàn không chốt.
2. **Độ trễ công bố.** Giá trị ghi ngày ``d`` chỉ được dùng từ phiên ``d + lag`` trở
   đi (tính theo ngày lịch). Mọi chuỗi trừ vàng có lag = 1 vì chúng chốt hoặc được
   công bố sau giờ chốt giá vàng COMEX (13:30 ET).
3. **Chỉ forward fill, không bao giờ nội suy.** Nội suy lấp chỗ trống hôm nay bằng
   số của ngày mai, tức là dùng thông tin tương lai.

Một điểm khác ``align.py``: **GPR của phiên thứ Hai.** File GPR có số liệu cả thứ
Bảy, Chủ nhật. Nếu chỉ lấy giá trị gần nhất thì phiên thứ Hai chỉ thấy Chủ nhật,
tin của thứ Sáu và thứ Bảy không phiên nào dùng. Ở đây mỗi phiên gộp mọi ngày GPR
kể từ mốc của phiên trước (``gpr_agg``, mặc định max, để một cú sốc cuối tuần
không bị trung bình làm mờ đi).

Các cột đầu ra là **mức thô** (chưa phải feature); 18 feature ở mục 3 của
``feature_shortlist.md`` sẽ được tính từ file này.

Chạy từ ``module-3/`` sau ``download_raw``::

    python -m final.data_pipeline.build_processed
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from final.data_pipeline.download_raw import FINAL, load_config, read_raw

GPR_KIND = "gpr"


def _lag_ffill(series: pd.Series, calendar: pd.DatetimeIndex, lag: int) -> tuple[pd.Series, int]:
    """Gán cho mỗi phiên giá trị mới nhất được ghi trước phiên đó ít nhất ``lag`` ngày.

    Cách làm: dời nhãn ngày của chuỗi lên ``lag`` ngày (giá trị ngày d trở thành
    "dùng được từ ngày d + lag"), rồi forward fill sang các phiên của lịch vàng.
    Ghép hợp với lịch trước khi fill để không bỏ sót giá trị rơi vào ngày vàng
    nghỉ (ví dụ lễ ở Anh / Mỹ khác nhau).

    Trả về (cột đã căn, số phiên phải forward fill vì không có giá trị đúng ngày).
    """
    shifted = series.copy()
    shifted.index = shifted.index + pd.Timedelta(days=lag)
    shifted = shifted[~shifted.index.duplicated(keep="last")]
    union = shifted.index.union(calendar)
    column = shifted.reindex(union).ffill().reindex(calendar)
    filled = int(column.notna().sum() - shifted.reindex(calendar).notna().sum())
    return column, filled


def _lag_aggregate(series: pd.Series, calendar: pd.DatetimeIndex, lag: int, how: str) -> pd.Series:
    """Gộp mọi giá trị ghi trong khoảng (phiên trước − lag, phiên này − lag] vào phiên này.

    Dùng cho GPR (có số liệu cả cuối tuần). Với lag = 1, phiên thứ Hai gộp thứ Sáu,
    thứ Bảy, Chủ nhật; phiên sau ngày lễ gộp thêm cả ngày lễ. ``how`` là cách gộp:
    ``max`` (mặc định), ``mean``, hoặc ``last`` (= cách cũ, chỉ lấy ngày gần nhất).
    """
    if how == "last":
        return _lag_ffill(series, calendar, lag)[0]
    shifted = series.copy()
    shifted.index = shifted.index + pd.Timedelta(days=lag)
    # Mỗi ngày (đã dời) được gán cho phiên đầu tiên bằng hoặc sau nó. Lịch ở đây
    # vẫn gồm cả đoạn đệm trước 2003, nên phiên đầu tiên được giữ lại có phiên
    # liền trước thật, không bị gộp cả đoạn đệm vào.
    position = np.searchsorted(calendar.values, shifted.index.values, side="left")
    keep = position < len(calendar)  # ngày sau phiên cuối cùng: chưa có phiên để gán
    grouped = pd.Series(shifted.values[keep], index=calendar[position[keep]])
    return grouped.groupby(level=0).agg(how).reindex(calendar).ffill()


def build(config: dict) -> tuple[pd.DataFrame, list[str]]:
    """Dựng bảng đã căn lịch từ các file thô. Trả về (bảng, các dòng báo cáo).

    Các bước:
    1. Đọc 12 file thô; lấy lịch phiên từ giá vàng, bỏ ``drop_sessions``.
    2. Căn từng chuỗi theo lịch: GPR gộp theo ``gpr_agg``, chuỗi khác lùi + ffill.
    3. Cắt từ ``start``; bỏ các phiên đầu chưa đủ giá trị.
    4. Cảnh báo chuỗi nào kết thúc sớm hơn vàng (các phiên cuối đang dùng lại số cũ).
    5. Kiểm tra không còn ô trống (trừ đoạn trước khi chuỗi ``late_start`` tồn tại),
       ngày tăng dần, giá vàng dương.
    """
    data_cfg = config["data"]
    raw_dir = FINAL / data_cfg["raw_dir"]
    specs = data_cfg["sources"]
    raw = {name: read_raw(raw_dir / f"{name}.csv") for name in specs}

    # Căn trên mọi phiên có trong file thô (gồm cả đoạn đệm), đến cuối mới cắt tại
    # ``start``: nhờ vậy phiên đầu năm 2003 có lịch sử giống mọi phiên khác.
    gold = raw["gold"]
    calendar = gold.index[~gold.index.isin(pd.to_datetime(data_cfg.get("drop_sessions") or []))]
    calendar = pd.DatetimeIndex(calendar, name="timestamp")
    start = pd.Timestamp(data_cfg["start"])
    n_kept = int((calendar >= start).sum())

    frame = pd.DataFrame(index=calendar)
    frame["gold_price"] = gold.reindex(calendar)
    report = [f"  gold_price  {n_kept} sessions from {start.date()}"]

    for name, spec in specs.items():
        if name == "gold":
            continue
        lag = int(spec.get("publication_lag_days", 0))
        if spec["kind"] == GPR_KIND:
            how = data_cfg.get("gpr_agg", "max")
            frame[name] = _lag_aggregate(raw[name], calendar, lag, how)
            report.append(f"  {name:11} lag {lag}d, days since previous session folded by {how}")
        else:
            frame[name], _ = _lag_ffill(raw[name], calendar, lag)
            # Đếm số phiên phải ffill chỉ trong đoạn từ ``start`` (để báo cáo).
            # Con số ~22% là bình thường: với lag 1, phiên thứ Hai cần giá trị ngày
            # Chủ nhật, ngày không có giao dịch, nên lấy giá trị thứ Sáu.
            in_sample = calendar >= start
            _, filled = _lag_ffill(raw[name], calendar[in_sample], lag)
            report.append(f"  {name:11} lag {lag}d, forward-filled {filled:>4} sessions "
                          f"({100 * filled / n_kept:.1f}%)")

    frame = frame[frame.index >= start]
    # Đường cong thực của Treasury bắt đầu 02/01/2003, nên với độ trễ 1 ngày, phiên
    # đầu tiên chưa có lợi suất thực. Bỏ các dòng đầu chưa đủ (như align.py); còn ô
    # trống ở bất kỳ chỗ nào sau đó là lỗi.
    # Chuỗi ``late_start`` (GLD, có từ 18/11/2004) không tính vào việc này, nếu không
    # sẽ mất gần 2 năm dữ liệu của mọi chuỗi khác.
    late = [n for n, s in specs.items() if s.get("late_start")]
    first_full = frame.drop(columns=late).dropna().index[0]
    if first_full != frame.index[0]:
        report.append(f"  dropped {int((frame.index < first_full).sum())} leading session(s) "
                      f"with no lagged value yet; first row {first_full.date()}")
    frame = frame[frame.index >= first_full]
    # Chuỗi nào kết thúc trước vàng (ví dụ GPR cập nhật chậm vài ngày) thì các phiên
    # cuối đang dùng lại giá trị cũ do ffill: báo ra để người dùng biết.
    last = frame.index[-1]
    for name in specs:
        if name == "gold":
            continue
        lag = int(specs[name].get("publication_lag_days", 0))
        stale = int((frame.index > raw[name].index[-1] + pd.Timedelta(days=lag)).sum())
        if stale:
            report.append(f"  WARNING {name}: raw ends {raw[name].index[-1].date()}, last {stale} "
                          f"session(s) up to {last.date()} reuse that value")
    # Chuỗi ``late_start``: được trống trước giá trị đầu tiên của nó, sau đó thì không.
    for name in late:
        first = frame[name].first_valid_index()
        report.append(f"  {name:11} late start: empty before {first.date()} "
                      f"({int((frame.index < first).sum())} sessions)")
    missing = pd.Series({c: int(frame[c].loc[frame[c].first_valid_index():].isna().sum())
                         if c in late else int(frame[c].isna().sum()) for c in frame.columns})
    if missing.any():
        raise ValueError(f"gaps left after alignment:\n{missing[missing > 0]}")
    _check(frame)
    return frame, report


def _check(frame: pd.DataFrame) -> None:
    """Kiểm tra cấu trúc cuối cùng: ngày không trùng, tăng dần; giá vàng dương
    (giá ≤ 0 thì không tính được log return)."""
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise AssertionError("timestamps must be unique and ascending")
    if (frame["gold_price"] <= 0).any():
        raise AssertionError("non-positive gold price; log return undefined")


def main() -> None:
    """Điểm chạy dòng lệnh: dựng bảng, ghi ra ``processed_file`` và in báo cáo.
    Cũng được ``update_daily`` gọi lại sau khi cập nhật file thô."""
    config = load_config()
    frame, report = build(config)
    out = FINAL / config["data"]["processed_file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out)
    print("\n".join(report))
    print(f"\nSaved -> {out.relative_to(FINAL.parent)}  ({len(frame)} rows x {len(frame.columns)} cols)")


if __name__ == "__main__":
    main()
