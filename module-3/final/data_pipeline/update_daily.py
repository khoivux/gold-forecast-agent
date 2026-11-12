"""Cập nhật hằng ngày: kéo phần dữ liệu mới kể từ lần tải trước, rồi dựng lại file processed và feature.

- Mỗi chuỗi được tải lại ``overlap_days`` ngày lịch gần nhất và **ghi đè** lên file
  cũ, để bắt các số được sửa muộn (giá chốt hợp đồng tương lai chỉnh lại hôm sau,
  lợi suất được Treasury sửa, một ngày công bố trễ). Phần mới thì nối thêm vào cuối.
- File GPR là một file chứa cả lịch sử, nên lần nào cũng tải lại toàn bộ; script in
  ra số giá trị quá khứ mà tác giả đã sửa.
- Sau khi cập nhật file thô: dựng lại ``gold_daily.csv`` (``build_processed``) rồi
  ``features_daily.csv`` (``final.features.build_features``).
- Nguồn nào lỗi thì giữ nguyên file cũ, các nguồn khác vẫn chạy tiếp; mã thoát 1 để
  Task Scheduler / người dùng biết có lỗi.

Chạy từ thư mục ``module-3/`` (Task Scheduler gọi qua ``run_daily_update.bat``)::

    python -m final.data_pipeline.update_daily
    python -m final.data_pipeline.update_daily --overlap-days 30

Giờ chạy nên đặt (giờ Việt Nam, UTC+7): khoảng 07:00. Lúc đó ngày giao dịch Mỹ hôm
trước đã chốt đủ: vàng chốt 13:30 ET, đường cong Treasury ra cuối chiều ET; EFFR ra
9:00 ET hôm sau thì đã có độ trễ 1 ngày lo. Chạy sớm hơn cũng không sai, chỉ là ngày
mới nhất tạm được forward fill cho đến lần chạy sau.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime

import pandas as pd

from final.data_pipeline import build_processed
from final.data_pipeline.download_raw import FINAL, _fetch, load_config, read_raw
from final.features import build_features


def _merge(old: pd.Series, new: pd.Series) -> tuple[pd.Series, int, int]:
    """Ghép chuỗi mới tải vào chuỗi cũ trên đĩa; ngày nào có ở cả hai thì lấy số mới.

    Trả về (chuỗi đã ghép, số ngày mới thêm, số ngày cũ bị nguồn sửa số).
    """
    common = old.index.intersection(new.index)
    changed = int(((old.reindex(common) - new.reindex(common)).abs() > 1e-9).sum())
    added = int(len(new.index.difference(old.index)))
    merged = new.combine_first(old).sort_index()  # số mới ưu tiên, số cũ lấp phần còn lại
    merged.name = old.name
    merged.index.name = "date"
    return merged, added, changed


def update_all(config: dict, overlap_days: int = 10) -> list[str]:
    """Cập nhật mọi file thô trong ``raw/``. Trả về danh sách tên chuỗi bị lỗi.

    - Chưa có file: tải đủ từ ``raw_buffer_start`` (như ``download_raw``).
    - Đã có file: tải từ (ngày cuối trong file − ``overlap_days``), ghép bằng ``_merge``.
      Máy tắt nhiều ngày thì lần chạy sau tự bù, vì luôn tải từ ngày cuối đã lưu.
    - Mỗi chuỗi tải thành công thì cập nhật dòng tương ứng trong ``_manifest.json``.
    """
    data_cfg = config["data"]
    raw_dir = FINAL / data_cfg["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    buffer_start = pd.Timestamp(data_cfg["raw_buffer_start"])
    cache: dict = {}  # giữ file GPR để ba cột GPR chỉ tải một lần
    failures: list[str] = []

    for name, spec in data_cfg["sources"].items():
        path = raw_dir / f"{name}.csv"
        old = read_raw(path) if path.exists() else None
        start = buffer_start if old is None else old.index[-1] - pd.Timedelta(days=overlap_days)
        try:
            new, origin = _fetch(name, spec, str(start.date()), cache)
        except Exception as error:  # noqa: BLE001 - một nguồn hỏng không được làm dừng cả lượt
            failures.append(name)
            print(f"  {name:11} FAILED, kept previous file: {str(error)[:120]}")
            continue
        new = new[new.index >= buffer_start]
        if old is None:
            merged, added, changed = new, len(new), 0
        else:
            merged, added, changed = _merge(old, new)
        merged.to_csv(path, header=True)
        manifest[name] = {
            "source": origin,
            "rows": int(len(merged)),
            "first": str(merged.index[0].date()),
            "last": str(merged.index[-1].date()),
            "downloaded": datetime.now().isoformat(timespec="seconds"),
        }
        note = f", {changed} past value(s) revised" if changed else ""
        print(f"  {name:11} -> {merged.index[-1].date()}  +{added} new{note}  [{origin}]")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return failures


def main() -> int:
    """Điểm chạy dòng lệnh: cập nhật file thô, dựng lại file processed và file feature.

    Trả về mã thoát: 0 nếu mọi thứ ổn; 1 nếu có nguồn lỗi (dữ liệu cũ của nguồn đó
    được giữ, phần còn lại vẫn cập nhật) hoặc bước dựng lại bị lỗi (in traceback
    vào log để xem sau).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overlap-days", type=int, default=10,
                        help="tải lại bấy nhiêu ngày lịch trước ngày cuối đã lưu")
    args = parser.parse_args()

    print(f"=== update {datetime.now().isoformat(timespec='seconds')} ===")
    config = load_config()
    try:
        failures = update_all(config, args.overlap_days)
        print("Rebuilding processed dataset")
        build_processed.main()
        print("Rebuilding features")
        build_features.main()
    except Exception:  # noqa: BLE001 - ghi lỗi vào log cho Task Scheduler rồi báo thất bại
        traceback.print_exc()
        return 1
    if failures:
        print(f"Done with failures: {', '.join(failures)} (previous data kept)")
        return 1
    print("Done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
