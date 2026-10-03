"""
Script test end-to-end toàn bộ pipeline.
Luồng: Load data → Tạo target → Train 6 models → Evaluate → Save → Predict

Chạy: python scripts/run_pipeline_test.py
"""

import sys
from pathlib import Path

# Thêm project root vào sys.path để import models.*
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np

from models.data_utils import (
    load_dataset,
    create_target_variable,
    get_feature_columns,
)
from models.train import train_and_evaluate_all, select_best_model
from models.predict import GoldPredictor


def main():
    data_path = project_root / "data" / "sample_gold_data.csv"

    if not data_path.exists():
        print("❌ Sample data chưa có. Đang generate...")
        import subprocess
        subprocess.run([
            sys.executable,
            str(project_root / "scripts" / "generate_sample_data.py")
        ], check=True)

    # ========== STEP 1: Load data ==========
    print("\n" + "=" * 70)
    print("STEP 1: Load dataset")
    print("=" * 70)

    df = load_dataset(str(data_path))
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")

    # ========== STEP 2: Tạo target variable ==========
    print("\n" + "=" * 70)
    print("STEP 2: Create target variable (24h gold return)")
    print("=" * 70)

    df = create_target_variable(df, gold_col='gold_price', horizon_hours=24)
    print(f"  Shape after target creation: {df.shape}")
    print(f"  Target stats:")
    print(f"    Mean: {df['target_return'].mean():.6f}")
    print(f"    Std:  {df['target_return'].std():.6f}")
    print(f"    Min:  {df['target_return'].min():.6f}")
    print(f"    Max:  {df['target_return'].max():.6f}")

    # ========== STEP 3: Get feature columns ==========
    feature_cols = get_feature_columns(df)
    print(f"\n  Feature columns ({len(feature_cols)}): {feature_cols}")

    # ========== STEP 4: Train & Evaluate tất cả 6 models ==========
    print("\n" + "=" * 70)
    print("STEP 4: Train & Evaluate all models (TimeSeriesSplit)")
    print("=" * 70)

    save_dir = project_root / "saved_models"
    results = train_and_evaluate_all(
        df, feature_cols,
        n_splits=3,       # 3 folds cho data mẫu nhỏ
        save_dir=str(save_dir),
    )

    # ========== STEP 5: Chọn best model ==========
    print("\n" + "=" * 70)
    print("STEP 5: Select best model")
    print("=" * 70)

    best_model_name = select_best_model(results)

    # ========== STEP 6: Test prediction ==========
    print("\n" + "=" * 70)
    print("STEP 6: Test GoldPredictor (production mode)")
    print("=" * 70)

    model_path = save_dir / f"{best_model_name.lower()}_best.joblib"
    predictor = GoldPredictor(str(model_path))

    # Lấy 1 sample feature row để test
    sample_features = df[feature_cols].iloc[[-1]]
    prediction = predictor.predict(sample_features)

    print(f"  Sample prediction:")
    for k, v in prediction.items():
        print(f"    {k}: {v}")

    # ========== DONE ==========
    print("\n" + "=" * 70)
    print("✅ PIPELINE TEST COMPLETE — ALL STEPS PASSED")
    print("=" * 70)
    print(f"\n  Saved models dir: {save_dir}")
    print(f"  Models saved: {list(save_dir.glob('*.joblib'))}")


if __name__ == "__main__":
    main()
