"""Stateful feature builder — features are produced *inside* the loop.

The spec picks approach B over "build the whole feature table first" for one
reason: if the future is not in memory, leakage is structurally impossible. This
class holds a handful of bounded deques and nothing else, so there is no array
of later values for a transform to accidentally reach into.

Contract: call :meth:`update` with day ``t``'s raw row, then :meth:`build` to get
the feature vector for day ``t``. Every value returned is computed from data up
to and including ``t``, never beyond.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

# Longest window any feature needs, in returns.
MAX_RETURNS = 60
MAX_PRICES = 52  # MA50 plus one extra for the MA20 slope
MAX_EXOG = 6     # today plus five back, for the 5-day changes


def _std(values) -> float:
    """Sample standard deviation; 0.0 when there is not enough to measure."""
    if len(values) < 2:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


class OnlineFeatureBuilder:
    """Builds one feature vector per session from bounded history.

    Parameters
    ----------
    feature_names:
        Which columns to emit, in order. Must be a subset of :attr:`AVAILABLE`.
    vol_window:
        Window for the volatility used to scale the target (default 20).
    """

    AVAILABLE = (
        # group 1 - the gold series' own past
        "ret_lag_1", "ret_lag_2", "ret_lag_3", "ret_lag_4", "ret_lag_5",
        "mom_5", "mom_20",
        "dist_ma_20", "dist_ma_50",
        # group 2 - volatility
        "vol_5", "vol_20", "vol_60", "vol_ratio_5_20",
        # group 3 - exogenous
        "dxy_ret_1", "dxy_ret_5",
        "real_yield_diff_1", "real_yield_diff_5",
        "vix_level", "vix_diff_5",
        # group 4 - interactions a tree cannot build on its own
        "gold_minus_dxy_5", "ma_20_slope",
    )

    def __init__(self, feature_names: list[str], vol_window: int = 20):
        unknown = set(feature_names) - set(self.AVAILABLE)
        if unknown:
            raise ValueError(f"unknown features: {sorted(unknown)}")

        self.names = list(feature_names)
        self.vol_window = int(vol_window)

        self._returns: deque[float] = deque(maxlen=MAX_RETURNS)
        self._prices: deque[float] = deque(maxlen=MAX_PRICES)
        self._dxy: deque[float] = deque(maxlen=MAX_EXOG)
        self._real_yield: deque[float] = deque(maxlen=MAX_EXOG)
        self._vix: deque[float] = deque(maxlen=MAX_EXOG)
        self._dxy_returns: deque[float] = deque(maxlen=MAX_EXOG)

        self._prev_price: float | None = None
        self._prev_dxy: float | None = None
        self._n_seen = 0

    # ------------------------------------------------------------------ state

    def update(self, gold_price: float, dxy: float, vix: float, real_yield: float) -> None:
        """Ingest day ``t``. Call exactly once per session, before :meth:`build`."""
        if self._prev_price is not None and self._prev_price > 0:
            self._returns.append(math.log(gold_price / self._prev_price))
        if self._prev_dxy is not None and self._prev_dxy > 0:
            self._dxy_returns.append(math.log(dxy / self._prev_dxy))

        self._prices.append(float(gold_price))
        self._dxy.append(float(dxy))
        self._vix.append(float(vix))
        self._real_yield.append(float(real_yield))

        self._prev_price = float(gold_price)
        self._prev_dxy = float(dxy)
        self._n_seen += 1

    @property
    def warmup_needed(self) -> int:
        """Sessions required before every requested feature is well defined."""
        needs = {
            "ret_lag_1": 2, "ret_lag_2": 3, "ret_lag_3": 4, "ret_lag_4": 5,
            "ret_lag_5": 6, "mom_5": 6, "mom_20": 21,
            "dist_ma_20": 20, "dist_ma_50": 50,
            "vol_5": 6, "vol_20": 21, "vol_60": 61, "vol_ratio_5_20": 21,
            "dxy_ret_1": 2, "dxy_ret_5": 6,
            "real_yield_diff_1": 2, "real_yield_diff_5": 6,
            "vix_level": 1, "vix_diff_5": 6,
            "gold_minus_dxy_5": 6, "ma_20_slope": 21,
        }
        # the target is scaled by vol_window, so that window must be filled too
        return max([needs[name] for name in self.names] + [self.vol_window + 1])

    def ready(self) -> bool:
        return self._n_seen >= self.warmup_needed

    @property
    def target_volatility(self) -> float:
        """Realised volatility over ``vol_window`` returns, known at ``t``."""
        if len(self._returns) < self.vol_window:
            return 0.0
        return _std(list(self._returns)[-self.vol_window:])

    @property
    def last_price(self) -> float:
        return self._prices[-1]

    # --------------------------------------------------------------- features

    def _value(self, name: str) -> float:
        rets = list(self._returns)
        prices = list(self._prices)

        if name.startswith("ret_lag_"):
            k = int(name.rsplit("_", 1)[1])
            return rets[-k] if len(rets) >= k else 0.0

        if name == "mom_5":
            return float(np.sum(rets[-5:])) if len(rets) >= 5 else 0.0
        if name == "mom_20":
            return float(np.sum(rets[-20:])) if len(rets) >= 20 else 0.0

        if name == "dist_ma_20":
            if len(prices) < 20:
                return 0.0
            return prices[-1] / float(np.mean(prices[-20:])) - 1.0
        if name == "dist_ma_50":
            if len(prices) < 50:
                return 0.0
            return prices[-1] / float(np.mean(prices[-50:])) - 1.0

        if name == "vol_5":
            return _std(rets[-5:])
        if name == "vol_20":
            return _std(rets[-20:])
        if name == "vol_60":
            return _std(rets[-60:])
        if name == "vol_ratio_5_20":
            vol20 = _std(rets[-20:])
            return _std(rets[-5:]) / vol20 if vol20 > 1e-12 else 1.0

        if name == "dxy_ret_1":
            return self._dxy_returns[-1] if self._dxy_returns else 0.0
        if name == "dxy_ret_5":
            if len(self._dxy) < 6 or self._dxy[-6] <= 0:
                return 0.0
            return math.log(self._dxy[-1] / self._dxy[-6])

        # Yields can be negative, so take a difference, never a ratio.
        if name == "real_yield_diff_1":
            return self._real_yield[-1] - self._real_yield[-2] if len(self._real_yield) >= 2 else 0.0
        if name == "real_yield_diff_5":
            return self._real_yield[-1] - self._real_yield[-6] if len(self._real_yield) >= 6 else 0.0

        if name == "vix_level":
            return self._vix[-1]
        if name == "vix_diff_5":
            return self._vix[-1] - self._vix[-6] if len(self._vix) >= 6 else 0.0

        if name == "gold_minus_dxy_5":
            gold_5 = float(np.sum(rets[-5:])) if len(rets) >= 5 else 0.0
            dxy_5 = self._value("dxy_ret_5")
            return gold_5 - dxy_5

        if name == "ma_20_slope":
            if len(prices) < 21:
                return 0.0
            ma_now = float(np.mean(prices[-20:]))
            ma_prev = float(np.mean(prices[-21:-1]))
            return ma_now / ma_prev - 1.0 if ma_prev > 0 else 0.0

        raise ValueError(f"unhandled feature {name!r}")

    def build(self) -> np.ndarray:
        """Feature vector for the current session."""
        return np.array([self._value(name) for name in self.names], dtype=np.float64)
