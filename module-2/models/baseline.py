"""
Baseline Models: Linear Regression + Random Forest.
Đây là 2 model đầu tiên để so sánh performance floor.

Ref: final_document.md §6.2 — Baseline & Candidate Models
"""

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


def create_linear_regression(**kwargs) -> LinearRegression:
    """Baseline 1: Linear Regression — đơn giản nhất."""
    return LinearRegression(**kwargs)


def create_random_forest(n_estimators: int = 100,
                         max_depth: int | None = 10,
                         random_state: int = 42,
                         **kwargs) -> RandomForestRegressor:
    """Baseline 2: Random Forest — tree-based baseline."""
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
        **kwargs
    )
