"""
AdaBoost (sklearn) — để so sánh.

Ref: final_document.md §6.2
"""

from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor


def create_adaboost(n_estimators: int = 200,
                    learning_rate: float = 0.05,
                    random_state: int = 42,
                    **kwargs) -> AdaBoostRegressor:
    """AdaBoost Regressor với DecisionTree base estimator."""
    base_estimator = DecisionTreeRegressor(max_depth=4, random_state=random_state)
    return AdaBoostRegressor(
        estimator=base_estimator,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=random_state,
        **kwargs
    )
