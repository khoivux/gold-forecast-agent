"""Dựng lại và chỉ xuất file cho Module 3 (không ghi Feature Store). Chạy: python -m scripts.export_for_m3

Thư mục đích: M3_EXPORT_DIR trong .env (mặc định data/processed/m3).
"""
from features.builder import build_and_check
from features.export import export_for_m3

if __name__ == "__main__":
    panel, feats, _ = build_and_check()
    for path in export_for_m3(feats, panel).values():
        print("✅", path)
