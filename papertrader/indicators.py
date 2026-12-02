"""Technical indicators on pandas OHLCV frames."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """VWAP that resets every trading day (index must be tz-aware IST timestamps)."""
    tp = (df["high"] + df["low"] + df["close"]) / 3
    day = df.index.date
    pv = (tp * df["volume"]).groupby(day).cumsum()
    vv = df["volume"].groupby(day).cumsum()
    vwap = pv / vv.replace(0, np.nan)
    return vwap.fillna(tp)


def pct_change_n(s: pd.Series, n: int) -> float:
    if len(s) <= n:
        return float("nan")
    return float(s.iloc[-1] / s.iloc[-1 - n] - 1)


def annual_vol(s: pd.Series, n: int = 60) -> float:
    r = s.pct_change().dropna().iloc[-n:]
    return float(r.std() * np.sqrt(252)) if len(r) > 5 else float("nan")


def zscore(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    sd = s.std()
    if not sd or np.isnan(sd):
        return s * 0
    return (s - s.mean()) / sd
