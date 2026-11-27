"""HAR + implied volatility, learned online — the volatility model chosen in round 28.

Round 27 found that adding CBOE's gold implied volatility (GVZ) to HAR beats the
SGD learner M2 with the same information; round 28 confirmed both "implied
volatility helps" and "HAR + IV beats M2 + IV" on silver (VXSLV) and WTI (OVX),
assets the gold result never saw (results/preregistration.log). This module is
the online form of that model:

* HAR-log (Corsi 2009) in the specification of experiments/compare_har.py:
  ln sd_next5 ~ 1 + ln max(|r_t|, 1e-4) + ln rms5 + ln rms22, plus
  ln(GVZ / 100 / sqrt 252) and the 5-session change of ln GVZ.
* Recursive least squares with forgetting 1 — the exact online form of the
  expanding-window OLS that was tested. Memory is a 6 x 6 matrix, a weight
  vector and the last 22 returns; nothing else is stored.
* Labels enter only when they have matured (emitted ``horizon`` sessions ago).
* GVZ starts in 2009-09. Until the HAR + GVZ part has seen ``min_rows`` matured
  labels, forecasts come from a plain HAR-log learned the same way from 2003.

The forecast is returned on the project's volatility label,
ln(sd of next 5 returns / sd of last 20), so it slots into every table that
reports M2.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class _RLS:
    def __init__(self, k: int, ridge: float = 1e-10):
        self.w = np.zeros(k)
        self.p = np.eye(k) / ridge
        self.n = 0

    def predict(self, z: np.ndarray) -> float:
        return float(z @ self.w)

    def learn(self, z: np.ndarray, y: float) -> None:
        pz = self.p @ z
        gain = pz / (1.0 + z @ pz)
        self.w = self.w + gain * (y - z @ self.w)
        self.p = self.p - np.outer(gain, pz)
        self.p = 0.5 * (self.p + self.p.T)     # keep it symmetric: rounding drifts otherwise
        self.n += 1


class HARImpliedVolOnline:
    """Online HAR (+ implied volatility). Call ``step`` once per session, in order."""

    def __init__(self, horizon: int = 5, past: int = 20, min_rows: int = 250):
        self.horizon = int(horizon)
        self.past = int(past)
        self.min_rows = int(min_rows)
        self.har = _RLS(4)
        self.har_iv = _RLS(6)
        self._returns: deque[float] = deque(maxlen=max(22, past))
        self._prev_price: float | None = None
        self._pending: deque[tuple] = deque()      # (step, z_har, z_iv or None)
        self._future: deque[float] = deque()       # returns after each pending emission
        self._step = -1

    def _features(self, iv: float | None, iv_5ago: float | None):
        r = np.asarray(self._returns, dtype=float)
        d = abs(r[-1])
        w = np.sqrt(np.mean(r[-5:] ** 2))
        m = np.sqrt(np.mean(r[-22:] ** 2))
        z_har = np.array([1.0, np.log(max(d, 1e-4)), np.log(w), np.log(m)])
        z_iv = None
        if iv is not None and iv > 0:
            # The 5-session change is 0 until five sessions of implied volatility exist,
            # the same convention as data_io.align.add_gvz_columns.
            change = np.log(iv) - np.log(iv_5ago) if iv_5ago is not None and iv_5ago > 0 else 0.0
            z_iv = np.r_[z_har, np.log(iv) - np.log(100 * np.sqrt(252)), change]
        return z_har, z_iv

    def step(self, price: float, iv: float | None = None, iv_5ago: float | None = None):
        """Ingest session t's close (and the implied volatility known at t).

        Returns the forecast of ln(sd next ``horizon`` / sd last ``past``) made
        at t, or None while warming up. Matured labels are learned first, so the
        forecast never uses a label that would not yet be known.
        """
        self._step += 1
        if self._prev_price is not None and self._prev_price > 0 and price > 0:
            ret = float(np.log(price / self._prev_price))
            self._returns.append(ret)
            for item in self._pending:
                item[3].append(ret)
        self._prev_price = price

        # Learn every pending emission whose next ``horizon`` returns are complete.
        while self._pending and len(self._pending[0][3]) >= self.horizon:
            _, z_har, z_iv, fut = self._pending.popleft()
            sd_next = float(np.std(np.asarray(fut[:self.horizon]), ddof=1))
            if sd_next > 1e-12:
                y = np.log(sd_next)
                self.har.learn(z_har, y)
                if z_iv is not None:
                    self.har_iv.learn(z_iv, y)

        if len(self._returns) < 22:
            return None
        sd20 = float(np.std(np.asarray(self._returns)[-self.past:], ddof=1))
        if sd20 <= 1e-12:
            return None
        z_har, z_iv = self._features(iv, iv_5ago)
        self._pending.append((self._step, z_har, z_iv, []))
        if z_iv is not None and self.har_iv.n >= self.min_rows:
            y_hat = self.har_iv.predict(z_iv)
        elif self.har.n >= self.min_rows:
            y_hat = self.har.predict(z_har)
        else:
            return None
        return y_hat - np.log(sd20)


def run_har_iv(prices, iv, lag_5) -> np.ndarray:
    """Forecast for every session of a price series (NaN while warming up).

    ``iv`` is the implied volatility known at each session (NaN when missing),
    ``lag_5`` the same series five sessions earlier.
    """
    model = HARImpliedVolOnline()
    out = np.full(len(prices), np.nan)
    for i, price in enumerate(prices):
        a = iv[i] if np.isfinite(iv[i]) else None
        b = lag_5[i] if np.isfinite(lag_5[i]) else None
        value = model.step(float(price), a, b)
        if value is not None:
            out[i] = value
    return out
