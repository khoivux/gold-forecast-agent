"""Stateful feature builders — features are produced *inside* the loop.

The spec picks this over "build the whole feature table first" for one reason:
if the future is not in memory, leakage is structurally impossible. These
classes hold a handful of bounded deques and nothing else, so there is no array
of later values for a transform to accidentally reach into.

Contract for both builders: call :meth:`update` with day ``t``'s raw row, then
:meth:`build` for day ``t``'s feature vector. Every value returned comes from
data up to and including ``t``, never beyond.

Two builders, because the right input representation is an empirical question:

:class:`OnlineFeatureBuilder`
    Summary statistics over several windows — returns, momentum, realised
    volatility, distance to a moving average. A 20-session window is compressed
    into a handful of numbers that each mean something.

:class:`FlattenedWindowBuilder`
    The raw window itself: ``lookback`` days of every series, laid end to end.
    Included so the comparison can be made rather than argued about. With four
    series and a 20-day window that is 80 inputs; with nine series, 180. On
    roughly 3,200 offline samples the spec's own samples-per-parameter rule
    puts that in the territory it rejects models for.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

MAX_RETURNS = 60
MAX_PRICES = 52
MAX_EXOG = 22

# Series quoted as a price: changes are log returns.
PRICE_SERIES = ("dxy", "oil", "sp500", "silver")
# Series quoted as a rate or an index level: changes are differences, because a
# yield can be zero or negative and a ratio would be undefined or explosive.
LEVEL_SERIES = ("real_yield", "nominal_10y", "breakeven", "vix")

GOLD_FEATURES = (
    "ret_lag_1", "ret_lag_2", "ret_lag_3", "ret_lag_4", "ret_lag_5",
    "mom_5", "mom_20",
    "dist_ma_20", "dist_ma_50",
    "vol_5", "vol_20", "vol_60", "vol_ratio_5_20",
    "ma_20_slope",
    "drawdown_60",
)

# Aimed at the volatility task specifically.
#
# ``abs_ret_1`` plus the three log volatilities are the HAR-RV decomposition
# (Corsi, 2009): tomorrow's volatility from a daily, a weekly and a monthly
# component. Logs matter because realised volatility is close to log-normal,
# so a linear model in log space is far better specified than one in levels -
# and under-predicting peaks is exactly what a level-space linear fit on a
# right-skewed target produces.
#
# The semivolatilities capture the leverage effect: a fall raises future
# volatility more than a rise of the same size. A symmetric volatility measure
# cannot see that asymmetry at all.
VOLATILITY_FEATURES = (
    "abs_ret_1",
    "log_vol_5", "log_vol_20", "log_vol_60",
    "semivol_neg_20", "semivol_pos_20", "semivol_ratio_20",
    "jump_count_20",
)


def _std(values) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def available_features(columns, volatility_extras: bool = False) -> list[str]:
    """Every feature derivable from the columns present in the data."""
    names = list(GOLD_FEATURES)
    if volatility_extras:
        names += list(VOLATILITY_FEATURES)
    for series in columns:
        if series == "gold_price":
            continue
        if series in PRICE_SERIES:
            names += [f"{series}_ret_1", f"{series}_ret_5", f"{series}_ret_20"]
        elif series in LEVEL_SERIES:
            names += [f"{series}_level", f"{series}_diff_1", f"{series}_diff_5",
                      f"{series}_diff_20"]
    if "dxy" in columns:
        names.append("gold_minus_dxy_5")
    if "sp500" in columns:
        names.append("gold_minus_sp500_5")
    return names


class OnlineFeatureBuilder:
    """Summary statistics over several lookback windows, updated one day at a time."""

    def __init__(self, feature_names: list[str], vol_window: int = 20,
                 series: tuple[str, ...] = ()):
        self.names = list(feature_names)
        self.vol_window = int(vol_window)
        self.series = tuple(series) if series else self._infer_series(self.names)

        self._returns: deque[float] = deque(maxlen=MAX_RETURNS)
        self._prices: deque[float] = deque(maxlen=MAX_PRICES)
        self._exog: dict[str, deque[float]] = {
            s: deque(maxlen=MAX_EXOG) for s in self.series
        }
        self._prev_price: float | None = None
        self._n_seen = 0

    @staticmethod
    def _infer_series(names: list[str]) -> tuple[str, ...]:
        found = []
        for series in PRICE_SERIES + LEVEL_SERIES:
            if any(n.startswith(f"{series}_") or n == f"{series}_level" for n in names):
                found.append(series)
        return tuple(found)

    # ------------------------------------------------------------------ state

    def update(self, row) -> None:
        """Ingest day ``t``. ``row`` is a mapping with ``gold_price`` plus series."""
        price = float(row["gold_price"])
        if self._prev_price is not None and self._prev_price > 0:
            self._returns.append(math.log(price / self._prev_price))
        self._prices.append(price)
        self._prev_price = price

        for series, history in self._exog.items():
            if series in row:
                history.append(float(row[series]))

        self._n_seen += 1

    @property
    def warmup_needed(self) -> int:
        """Sessions required before every requested feature is well defined."""
        need = self.vol_window + 1
        for name in self.names:
            if name in ("vol_60", "drawdown_60", "log_vol_60"):
                need = max(need, 61)
            elif name == "dist_ma_50":
                need = max(need, 51)
            elif name in ("mom_20", "vol_20", "vol_ratio_5_20", "ma_20_slope") \
                    or name.endswith("_20") or name.endswith("_ret_20"):
                need = max(need, 21)
            else:
                need = max(need, 7)
        return need

    def ready(self) -> bool:
        return self._n_seen >= self.warmup_needed

    @property
    def target_volatility(self) -> float:
        if len(self._returns) < self.vol_window:
            return 0.0
        return _std(list(self._returns)[-self.vol_window:])

    @property
    def last_price(self) -> float:
        return self._prices[-1]

    # --------------------------------------------------------------- features

    def _value(self, name: str) -> float:
        rets, prices = list(self._returns), list(self._prices)

        if name.startswith("ret_lag_"):
            k = int(name.rsplit("_", 1)[1])
            return rets[-k] if len(rets) >= k else 0.0
        if name in ("mom_5", "mom_20"):
            k = int(name.rsplit("_", 1)[1])
            return float(np.sum(rets[-k:])) if len(rets) >= k else 0.0
        if name in ("dist_ma_20", "dist_ma_50"):
            k = int(name.rsplit("_", 1)[1])
            if len(prices) < k:
                return 0.0
            return prices[-1] / float(np.mean(prices[-k:])) - 1.0
        if name in ("vol_5", "vol_20", "vol_60"):
            return _std(rets[-int(name.rsplit("_", 1)[1]):])
        if name == "vol_ratio_5_20":
            vol20 = _std(rets[-20:])
            return _std(rets[-5:]) / vol20 if vol20 > 1e-12 else 1.0
        if name == "ma_20_slope":
            if len(prices) < 21:
                return 0.0
            now, prev = float(np.mean(prices[-20:])), float(np.mean(prices[-21:-1]))
            return now / prev - 1.0 if prev > 0 else 0.0
        if name == "abs_ret_1":
            return abs(rets[-1]) if rets else 0.0
        if name.startswith("log_vol_"):
            k = int(name.rsplit("_", 1)[1])
            return float(np.log(_std(rets[-k:]) + 1e-6))
        if name in ("semivol_neg_20", "semivol_pos_20"):
            window = np.asarray(rets[-20:], dtype=float)
            if window.size < 3:
                return 0.0
            side = window[window < 0] if "neg" in name else window[window > 0]
            # Root mean square of one side only, scaled to stay comparable
            # with a two-sided standard deviation.
            return float(np.sqrt(np.sum(side ** 2) / max(window.size - 1, 1)))
        if name == "semivol_ratio_20":
            up = self._value("semivol_pos_20")
            return self._value("semivol_neg_20") / up if up > 1e-9 else 1.0
        if name == "jump_count_20":
            window = np.asarray(rets[-20:], dtype=float)
            if window.size < 3:
                return 0.0
            threshold = 2.0 * _std(window)
            return float(np.mean(np.abs(window) > threshold)) if threshold > 1e-12 else 0.0

        if name == "drawdown_60":
            if len(prices) < 10:
                return 0.0
            peak = float(np.max(prices[-60:]))
            return prices[-1] / peak - 1.0 if peak > 0 else 0.0

        if name == "gold_minus_dxy_5":
            gold = float(np.sum(rets[-5:])) if len(rets) >= 5 else 0.0
            return gold - self._value("dxy_ret_5")
        if name == "gold_minus_sp500_5":
            gold = float(np.sum(rets[-5:])) if len(rets) >= 5 else 0.0
            return gold - self._value("sp500_ret_5")

        # exogenous: {series}_level | {series}_ret_k | {series}_diff_k
        # Match the longest known series name first: several of them contain an
        # underscore ("real_yield", "nominal_10y"), so splitting on the first
        # one would read "real_yield_level" as series "real".
        series = next(
            (s for s in sorted(self._exog, key=len, reverse=True)
             if name.startswith(f"{s}_")),
            None,
        )
        if series is None:
            raise ValueError(f"unhandled feature {name!r}")
        history = self._exog[series]
        suffix = name[len(series) + 1:]
        values = list(history)
        if suffix == "level":
            return values[-1] if values else 0.0

        kind, _, k_text = suffix.partition("_")
        k = int(k_text)
        if len(values) < k + 1:
            return 0.0
        if kind == "ret":
            return math.log(values[-1] / values[-1 - k]) if values[-1 - k] > 0 else 0.0
        if kind == "diff":
            return values[-1] - values[-1 - k]
        raise ValueError(f"unhandled feature {name!r}")

    def build(self) -> np.ndarray:
        return np.array([self._value(n) for n in self.names], dtype=np.float64)


class FlattenedWindowBuilder:
    """The raw ``lookback``-day window of every series, laid end to end.

    Values are expressed as changes rather than levels — a flattened window of
    raw prices would carry the level, and tree models cannot extrapolate past
    the range they were trained on. Even so this produces ``lookback x n_series``
    inputs that are almost perfectly collinear with one another: the gold price
    on day t-1 and on day t-2 correlate at about 0.999.

    Here to be measured against, not to be used.
    """

    def __init__(self, series: list[str], lookback: int = 20, vol_window: int = 20):
        self.series = list(series)
        self.lookback = int(lookback)
        self.vol_window = int(vol_window)

        self._changes: dict[str, deque[float]] = {
            s: deque(maxlen=self.lookback) for s in self.series
        }
        self._previous: dict[str, float] = {}
        self._returns: deque[float] = deque(maxlen=max(self.lookback, vol_window))
        self._n_seen = 0

        self.names = [f"{s}_t-{i}" for s in self.series for i in range(self.lookback)]

    def update(self, row) -> None:
        for series in self.series:
            key = "gold_price" if series == "gold" else series
            value = float(row[key])
            previous = self._previous.get(series)
            if previous is not None:
                if series in LEVEL_SERIES:
                    change = value - previous
                else:
                    change = math.log(value / previous) if previous > 0 and value > 0 else 0.0
                self._changes[series].append(change)
                if series == "gold":
                    self._returns.append(change)
            self._previous[series] = value
        self._n_seen += 1

    @property
    def warmup_needed(self) -> int:
        return max(self.lookback, self.vol_window) + 2

    def ready(self) -> bool:
        return self._n_seen >= self.warmup_needed

    @property
    def target_volatility(self) -> float:
        if len(self._returns) < self.vol_window:
            return 0.0
        return _std(list(self._returns)[-self.vol_window:])

    @property
    def last_price(self) -> float:
        return self._previous.get("gold", 0.0)

    def build(self) -> np.ndarray:
        out = []
        for series in self.series:
            values = list(self._changes[series])
            padded = [0.0] * (self.lookback - len(values)) + values
            out.extend(padded[-self.lookback:][::-1])   # t-0 first
        return np.array(out, dtype=np.float64)
