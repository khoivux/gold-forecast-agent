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

MAX_RETURNS = 260
MAX_PRICES = 260
# 253 rather than 22 so a 252-session change is available: that is what turns
# a CPI index level into a year-on-year inflation rate, which is the only
# stationary thing a price index offers.
MAX_EXOG = 260

# Series quoted as a price: changes are log returns.
PRICE_SERIES = ("dxy", "oil", "sp500", "silver", "cpi")
# Series quoted as a rate or an index level: changes are differences, because a
# yield can be zero or negative and a ratio would be undefined or explosive.
LEVEL_SERIES = ("real_yield", "nominal_10y", "nominal_2y", "breakeven", "vix",
                "gpr", "gpr_threat", "gpr_act",
                # round 27: CBOE gold implied volatility, already dimensionless
                # (see data_io.align.add_gvz_columns); 0 before 2009-09
                "gvzr", "gvzd",
                # round 30: GLD flow, CFTC net positioning, EPU, EFFR
                # (see data_io.drivers.add_driver_columns)
                "gldf", "cftcn", "epu", "effr")

# Round 27: option-implied volatility inputs for the volatility task.
GVZ_FEATURES = ("gvzr_level", "gvzd_level")

# Round 30: one feature per new driver channel - ETF demand, speculative
# positioning, policy uncertainty, policy rate.
DRIVER_FEATURES = ("gldf_level", "cftcn_level", "epu_log_ratio_30", "effr_diff_20")

GOLD_FEATURES = (
    "ret_lag_1", "ret_lag_2", "ret_lag_3", "ret_lag_4", "ret_lag_5",
    "mom_5", "mom_20",
    "dist_ma_20", "dist_ma_50",
    "vol_5", "vol_20", "vol_60", "vol_ratio_5_20",
    "ma_20_slope",
    "drawdown_60",
)

# Everything data-pipeline and module-2 carry that this project did not. Kept as
# its own block so the contribution of the new information class can be
# measured rather than assumed, and so a negative result is reportable.
#
# Three of the four groups cost no new data at all - they are transforms of
# series already downloaded. Only GPR is a new source, and it is the only one
# that is a different kind of information rather than a different view of the
# same prices.
M1_FEATURES = (
    # new information class: newspaper-derived geopolitical risk
    "gpr_ratio_30", "gpr_diff_1", "gpr_diff_5", "gpr_threat_minus_act",
    # macro combinations data-pipeline had and this project did not
    "yield_curve_slope", "yield_curve_slope_diff_5", "cpi_ret_252",
    # cross-asset, from series already present
    "gold_silver_ratio_diff_5", "dxy_momentum_7d", "dxy_vol_14",
    # the technical indicators module-2 asked for, rescaled to be comparable
    "rsi_14", "macd_diff", "bb_width_20",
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


def feature_names_for(spec: str, config: dict) -> list[str]:
    """Feature list for a task's ``features`` setting ("core", "full", "vol", "vol_gvz", ...).

    One place for the choice, so a new option (round 27's "vol_gvz") cannot be
    silently read as a different set by scripts that compared against "vol".
    """
    if spec == "vol":
        return config["features"]["full_set"] + list(VOLATILITY_FEATURES)
    if spec == "vol_gvz":
        return config["features"]["full_set"] + list(VOLATILITY_FEATURES) + list(GVZ_FEATURES)
    return list(config["features"][f"{spec}_set"])


def _std(values) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def available_features(columns, volatility_extras: bool = False) -> list[str]:
    """Every feature derivable from the columns present in the data."""
    names = list(GOLD_FEATURES) + list(M1_FEATURES)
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

        # MACD state: two price EMAs and one EMA of their difference.
        self._ema12: float | None = None
        self._ema26: float | None = None
        self._macd_signal: float | None = None

    # Derived features read series whose names do not appear in them:
    # "yield_curve_slope" needs two yields, "rsi_14" needs none. Inference by
    # prefix cannot see those, so they are declared.
    DERIVED_SERIES = {
        "gold_silver_ratio_diff_5": ("silver",),
        "yield_curve_slope": ("nominal_10y", "nominal_2y"),
        "yield_curve_slope_diff_5": ("nominal_10y", "nominal_2y"),
        "gpr_ratio_30": ("gpr",),
        "epu_log_ratio_30": ("epu",),
        "gpr_threat_minus_act": ("gpr_threat", "gpr_act"),
        "dxy_vol_14": ("dxy",),
        "dxy_momentum_7d": ("dxy",),
        # round 38: found when backward elimination dropped every dxy_* input
        # but kept this one, which reads dxy_ret_5 internally
        "gold_minus_dxy_5": ("dxy",),
        "gold_minus_sp500_5": ("sp500",),
    }

    @staticmethod
    def _infer_series(names: list[str]) -> tuple[str, ...]:
        found = []
        for series in PRICE_SERIES + LEVEL_SERIES:
            if any(n.startswith(f"{series}_") or n == f"{series}_level" for n in names):
                found.append(series)
        for name in names:
            for series in OnlineFeatureBuilder.DERIVED_SERIES.get(name, ()):
                if series not in found:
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

        for attr, span in (("_ema12", 12), ("_ema26", 26)):
            a = 2.0 / (span + 1.0)
            prev = getattr(self, attr)
            setattr(self, attr, price if prev is None else a * price + (1 - a) * prev)
        if self._ema12 is not None and self._ema26 is not None:
            macd = self._ema12 - self._ema26
            a = 2.0 / (9 + 1.0)
            self._macd_signal = (
                macd if self._macd_signal is None
                else a * macd + (1 - a) * self._macd_signal
            )

        for series, history in self._exog.items():
            if series in row:
                history.append(float(row[series]))

        self._n_seen += 1

    @property
    def warmup_needed(self) -> int:
        """Sessions required before every requested feature is well defined."""
        need = self.vol_window + 1
        if "cpi_ret_252" in self.names:
            need = max(need, 253)
        if any(n in self.names for n in
               ("gpr_ratio_30", "epu_log_ratio_30", "macd_diff", "bb_width_20", "dxy_vol_14",
                "rsi_14", "gold_silver_ratio_diff_5")):
            need = max(need, 31)
        for name in self.names:
            # Any mom_k / vol_k / dist_ma_k, at whatever k, needs k+1 periods.
            if name != "vol_ratio_5_20":
                for prefix in ("mom_", "vol_", "dist_ma_"):
                    if name.startswith(prefix) and name[len(prefix):].isdigit():
                        need = max(need, int(name[len(prefix):]) + 1)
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
        if name.startswith("mom_"):
            k = int(name.rsplit("_", 1)[1])
            return float(np.sum(rets[-k:])) if len(rets) >= k else 0.0
        if name.startswith("dist_ma_"):
            k = int(name.rsplit("_", 1)[1])
            if len(prices) < k:
                return 0.0
            return prices[-1] / float(np.mean(prices[-k:])) - 1.0
        if name.startswith("vol_") and name != "vol_ratio_5_20":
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

        # ---- taken from data-pipeline / module-2's feature list -------------------
        if name == "dxy_momentum_7d":
            return self._value("dxy_ret_7")

        if name == "gold_silver_ratio_diff_5":
            # Gold relative to silver. Both are precious metals with the same
            # industrial and monetary demand, so the ratio strips out the part
            # of a move that is "metals" and leaves the part that is "gold".
            # data-pipeline carries it as a level; a level is non-stationary over
            # twenty years, so the five-session log change is used instead.
            silver = list(self._exog.get("silver", []))
            if len(prices) < 6 or len(silver) < 6 or silver[-1] <= 0 or silver[-6] <= 0:
                return 0.0
            now = prices[-1] / silver[-1]
            then = prices[-6] / silver[-6]
            return math.log(now / then) if then > 0 else 0.0

        if name == "yield_curve_slope":
            # 10Y minus 2Y. Mean-reverting and bounded, so a level is legitimate
            # here in a way it is not for a price. The economically meaningful
            # combination of the two yields, which a model given both separately
            # would have to discover from a short, collinear sample.
            ten = list(self._exog.get("nominal_10y", []))
            two = list(self._exog.get("nominal_2y", []))
            if not ten or not two:
                return 0.0
            return ten[-1] - two[-1]

        if name == "yield_curve_slope_diff_5":
            ten = list(self._exog.get("nominal_10y", []))
            two = list(self._exog.get("nominal_2y", []))
            if len(ten) < 6 or len(two) < 6:
                return 0.0
            return (ten[-1] - two[-1]) - (ten[-6] - two[-6])

        if name == "gpr_ratio_30":
            # Today's geopolitical risk against its own recent normal. The level
            # drifts with how much news is printed; the ratio is the surprise,
            # which is what an asset price should respond to.
            history = list(self._exog.get("gpr", []))
            if len(history) < 30:
                return 1.0
            baseline = float(np.mean(history[-30:]))
            return history[-1] / baseline if baseline > 1e-9 else 1.0

        if name == "epu_log_ratio_30":
            # Same idea as gpr_ratio_30, in logs: the daily EPU count is far
            # more right-skewed (a quiet day reads 3, a crisis day 1000), and
            # a log ratio is symmetric between a doubling and a halving.
            history = list(self._exog.get("epu", []))
            if len(history) < 30:
                return 0.0
            baseline = float(np.mean(history[-30:]))
            return (math.log(history[-1] / baseline)
                    if baseline > 1e-9 and history[-1] > 0 else 0.0)

        if name == "gpr_threat_minus_act":
            # Caldara & Iacoviello find threats move prices more than realised
            # acts, because an act is usually already priced by the time it
            # happens. The difference isolates the forward-looking half.
            threat = list(self._exog.get("gpr_threat", []))
            act = list(self._exog.get("gpr_act", []))
            if not threat or not act:
                return 0.0
            return threat[-1] - act[-1]

        if name == "dxy_vol_14":
            history = list(self._exog.get("dxy", []))
            if len(history) < 15:
                return 0.0
            rets = [math.log(history[i] / history[i - 1])
                    for i in range(len(history) - 14, len(history))
                    if history[i - 1] > 0]
            return _std(rets)

        if name == "rsi_14":
            # Centred on zero and divided by 100, so it sits on the same scale
            # as every other feature here. Module-2 keeps it on 0-100, which on
            # a linear model forces a coefficient four orders of magnitude away
            # from the others and makes the fit numerically lopsided.
            if len(rets) < 14:
                return 0.0
            window = np.asarray(rets[-14:], dtype=float)
            gain = float(np.mean(np.clip(window, 0.0, None)))
            loss = float(np.mean(np.clip(-window, 0.0, None)))
            if gain + loss <= 1e-12:
                return 0.0
            return gain / (gain + loss) - 0.5

        if name == "macd_diff":
            # MACD normalised by price. Module-2 uses the raw difference of two
            # EMAs, which carries the price level: the same crossover is worth
            # $4 at $900 gold and $17 at $3800, so the raw value is not
            # comparable across a sample where gold quadrupled.
            if (len(prices) < 26 or self._ema12 is None
                    or self._macd_signal is None or prices[-1] <= 0):
                return 0.0
            macd = self._ema12 - self._ema26
            return float((macd - self._macd_signal) / prices[-1])

        if name == "bb_width_20":
            if len(prices) < 20:
                return 0.0
            window = np.asarray(prices[-20:], dtype=float)
            mid = float(np.mean(window))
            return 4.0 * float(np.std(window, ddof=1)) / mid if mid > 0 else 0.0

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
            # Both ends must be positive: WTI settled below zero on 2020-04-20.
            return (math.log(values[-1] / values[-1 - k])
                    if values[-1] > 0 and values[-1 - k] > 0 else 0.0)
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
