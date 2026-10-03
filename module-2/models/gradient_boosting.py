"""
Gradient Boosting (sklearn) — để so sánh với XGBoost/LightGBM.

Ref: final_document.md §6.2
"""

from sklearn.ensemble import GradientBoostingRegressor


def create_gradient_boosting(n_estimators: int = 300,
                             max_depth: int = 5,
                             learning_rate: float = 0.05,
                             random_state: int = 42,
                             **kwargs) -> GradientBoostingRegressor:
    """Gradient Boosting Regressor (sklearn built-in)."""
    return GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        **kwargs
    )
