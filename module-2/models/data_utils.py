"""
Data utilities cho model training.
- Load và validate dataset
- Tạo target variable (gold return)
- TimeSeriesSplit cho walk-forward validation

Ref: final_document.md §6.1 — Target definition
     Member2.md — "TimeSeriesSplit / Walk-forward Validation"
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit


def load_dataset(filepath: str) -> pd.DataFrame:
    """Load dataset từ CSV/parquet."""
    if filepath.endswith('.parquet'):
        df = pd.read_parquet(filepath)
    else:
        df = pd.read_csv(filepath, parse_dates=['timestamp'])

    df = df.sort_values('timestamp').reset_index(drop=True)
    return df


def create_target_variable(df: pd.DataFrame,
                           gold_col: str = 'gold_price',
                           horizon_hours: int = 24) -> pd.DataFrame:
    """
    Tạo target variable: tỷ suất sinh lời tương lai.

    y(t) = [Gold(t+horizon) - Gold(t)] / Gold(t)

    Ref: final_document.md §6.1
    KHÔNG dự đoán giá tuyệt đối, mà dự đoán return.
    """
    df = df.copy()

    # Giả sử mỗi row cách nhau 1 giờ. Điều chỉnh shift theo data frequency thực tế.
    shift_periods = horizon_hours

    future_price = df[gold_col].shift(-shift_periods)
    df['target_return'] = (future_price - df[gold_col]) / df[gold_col]

    # Drop rows không có target (cuối dataset)
    df = df.dropna(subset=['target_return'])

    return df


def get_feature_columns(df: pd.DataFrame,
                        exclude_cols: list[str] | None = None) -> list[str]:
    """Lấy danh sách feature columns (loại trừ target, timestamp, etc.)."""
    if exclude_cols is None:
        exclude_cols = ['timestamp', 'date', 'target_return', 'gold_price']

    return [col for col in df.columns if col not in exclude_cols]


def create_time_splits(X: pd.DataFrame,
                       n_splits: int = 5,
                       test_size: int | None = None) -> list[tuple]:
    """
    Walk-forward TimeSeriesSplit.

    ⚠️ TUYỆT ĐỐI KHÔNG dùng k-fold random split cho time series!
    Random split gây rò rỉ dữ liệu tương lai vào training set.

    Returns:
        List of (train_indices, test_indices) tuples
    """
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    splits = list(tscv.split(X))
    return splits


def prepare_train_test(df: pd.DataFrame,
                       feature_cols: list[str],
                       train_idx: np.ndarray,
                       test_idx: np.ndarray):
    """Prepare X_train, X_test, y_train, y_test từ split indices."""
    X_train = df.iloc[train_idx][feature_cols]
    X_test = df.iloc[test_idx][feature_cols]
    y_train = df.iloc[train_idx]['target_return']
    y_test = df.iloc[test_idx]['target_return']

    return X_train, X_test, y_train, y_test
