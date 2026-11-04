"""Xuất Feature Store theo quy ước M2 (timestamp/gold_price/target_return). Chạy: python -m scripts.export_for_m2"""
from features.export import write_export

if __name__ == "__main__":
    print("✅", write_export())
