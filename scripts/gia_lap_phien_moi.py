"""Giả lập vòng "có phiên mới → học → dự báo" bằng các phiên đã có trong database.

Lùi về ``--sessions`` phiên trước, coi như chưa biết các phiên sau đó, rồi mở từng phiên ra như dữ liệu vừa tải về.
Mỗi phiên đi qua đúng hàm chạy hằng ngày của module-3 (``forecast.forecast_live``): nạp trạng thái → học nhãn vừa
biết → dự báo. Chỉ đọc database; trạng thái mô hình nằm trong thư mục tạm và bị xoá khi xong, nên không đụng tới
``forecast_state.pkl.gz``, ``forecast_history`` hay trang web. Bước tải từ Internet được thay bằng dữ liệu đã lưu.

Chạy từ thư mục gốc (PostgreSQL phải đang bật)::

    module-3\\.venv\\Scripts\\python.exe scripts\\gia_lap_phien_moi.py
    module-3\\.venv\\Scripts\\python.exe scripts\\gia_lap_phien_moi.py --sessions 10 --pause
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "module-3"))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sessions", type=int, default=3, help="số phiên mới cần giả lập (mặc định 3)")
    ap.add_argument("--pause", action="store_true", help="dừng chờ Enter trước mỗi phiên, tiện khi trình bày")
    args = ap.parse_args()

    from final.experiment.config import load_detectors, load_experiment, load_tuned
    from final.experiment.data import Dataset, read_live
    from final.experiment.forecast import PIPELINE, drift_status, forecast_live

    config, tuned, detectors = load_experiment(), load_tuned(), load_detectors()
    full = read_live()
    if not 1 <= args.sessions <= 250:
        ap.error("--sessions phải từ 1 đến 250")
    n = len(full)

    def known_until(row: int):
        """Dữ liệu như hệ thống thấy vào cuối phiên ``row``: chưa có phiên sau, nhãn phiên cuối chưa biết."""
        frame = full.iloc[: row + 1].copy()
        frame.iloc[-1, frame.columns.get_loc("target_return")] = np.nan
        return frame

    def step(row: int, path: Path):
        dataset = Dataset.from_frame(known_until(row), config, "giả lập")
        fc, update = forecast_live(dataset, config, tuned, detectors, path)
        weights, _ = fc.result.models[PIPELINE].prediction_weights()
        return fc, update, np.array(weights, dtype=float)

    def show(row: int, fc) -> float:
        value, price = fc.forecasts[PIPELINE], float(full["gold_price"].iloc[row])
        print(f"  Dự báo phiên kế tiếp: {'TĂNG' if value > 0 else 'GIẢM'} {value * 100:+.3f}%"
              f"  → {price * math.exp(value):,.2f} USD")
        return value

    with tempfile.TemporaryDirectory(prefix="gia_lap_") as tmp:
        path = Path(tmp) / "state.pkl.gz"
        start = n - 1 - args.sessions
        print(f"=== Chuẩn bị: đưa hệ thống về cuối phiên {full.index[start].date()} ===")
        fc, update, weights = step(start, path)
        print(f"  Mô hình đã học online {update['sessions_learned_total']} phiên, trạng thái lưu ở thư mục tạm")
        value = show(start, fc)

        for i, row in enumerate(range(start + 1, n), 1):
            if args.pause:
                input("\n[Enter để nhận phiên mới] ")
            before, now = float(full["gold_price"].iloc[row - 1]), float(full["gold_price"].iloc[row])
            actual = math.log(now / before)
            print(f"\n=== Phiên mới {i}/{args.sessions}: {full.index[row].date()} ===")
            print(f"[1] Dữ liệu về: giá vàng {before:,.2f} → {now:,.2f} USD ({actual * 100:+.3f}%)")
            print(f"    Dự báo trước đó {value * 100:+.3f}%: {'ĐÚNG' if (value > 0) == (actual > 0) else 'SAI'} hướng")
            fc, update, new = step(row, path)
            if update["mode"] != "incremental":
                sys.exit(f"Mô hình phải học lại từ đầu, không đúng kịch bản: {update['reason']}")
            print(f"[2] Học tăng dần: nạp trạng thái cũ, học {update['learned_now']} phiên "
                  f"(tổng {update['sessions_learned_total']}), trọng số đổi {np.abs(new - weights).sum():.6f}")
            print(f"    Drift: {'đang thích nghi' if drift_status(fc)['adapting'] else 'không phát hiện'}")
            print("[3] Dự báo:")
            weights, value = new, show(row, fc)
    print("\nXong. Dữ liệu và mô hình thật không thay đổi.")


if __name__ == "__main__":
    main()
