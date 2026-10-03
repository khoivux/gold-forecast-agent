"""
Production Prediction Module.
Load trained model, predict gold return.

Ref: final_document.md §6
"""

import joblib
import pandas as pd
import numpy as np


class GoldPredictor:
    """Predictor cho production — load model + predict."""

    def __init__(self, model_path: str, model_version: str = "v1"):
        self.model = joblib.load(model_path)
        self.model_version = model_version
        self.model_name = type(self.model).__name__

    def predict(self, features: pd.DataFrame) -> dict:
        """
        Predict gold return từ features.

        Returns:
            dict with prediction details
        """
        raw_prediction = self.model.predict(features)[0]

        return {
            "expected_return": float(raw_prediction),
            "direction": "bullish" if raw_prediction > 0 else "bearish",
            "horizon": "24h",
            "model_version": self.model_version,
            "algorithm": self.model_name,
        }

    def predict_batch(self, features: pd.DataFrame) -> np.ndarray:
        """Predict batch — cho evaluation."""
        return self.model.predict(features)
