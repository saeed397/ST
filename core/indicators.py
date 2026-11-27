"""
core/indicators.py
فصل ۳ (ATR و پروفایل نوسان اختصاصی هر رمزارز)
فصل ۴ (Pivot و خط روند با زاویه نرمال‌شده)
فصل ۵ (قدرت خطوط با تلورانس تطبیقی ATR)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def compute_atr(df: pd.DataFrame, period: int) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=period, min_periods=max(2, period // 2)).mean()
    return atr


@dataclass
class CoinVolatilityProfile:
    """اثر انگشت نوسانی اختصاصی همان رمزارز در همان تایم‌فریم."""
    atr_value: float
    atr_pct: float
    median_body_atr: float
    strong_body_atr: float
    wick_ratio_median: float
    equal_level_tol_atr: float
    min_sweep_atr: float
    sr_cluster_tol_atr: float


def compute_coin_profile(df: pd.DataFrame, atr_series: pd.Series) -> CoinVolatilityProfile:
    """استخراج آستانه‌های تطبیقی از رفتار تاریخی واقعی همین رمزارز (بدون اعداد ثابت مشترک)."""
    valid_atr = atr_series.dropna()
    atr_val = float(valid_atr.iloc[-1]) if not valid_atr.empty else float((df["High"] - df["Low"]).mean())
    atr_val = max(atr_val, float(df["Close"].iloc[-1]) * 1e-4)

    aligned_atr = atr_series.bfill().replace(0, np.nan).fillna(atr_val)
    bodies = (df["Close"] - df["Open"]).abs()
    body_atr = (bodies / aligned_atr).replace([np.inf, -np.inf], np.nan).dropna()

    wicks = (df["High"] - df["Low"]) - bodies
    wick_atr = (wicks / aligned_atr).replace([np.inf, -np.inf], np.nan).dropna()

    atr_pct = float(((aligned_atr / df["Close"]) * 100.0).median())
    median_body_atr = float(np.clip(body_atr.median(), 0.25, 1.2)) if not body_atr.empty else 0.5
    strong_body_atr = float(np.clip(body_atr.quantile(0.75), 0.75, 2.2)) if not body_atr.empty else 1.0
    wick_ratio_median = float(np.clip(wick_atr.median(), 0.2, 2.5)) if not wick_atr.empty else 0.5

    equal_level_tol_atr = float(np.clip(0.22 + 0.18 * wick_ratio_median, 0.20, 0.55))
    min_sweep_atr = float(np.clip(0.08 + 0.08 * wick_ratio_median, 0.06, 0.25))
    sr_cluster_tol_atr = float(np.clip(0.35 + 0.20 * median_body_atr, 0.35, 0.75))

    return CoinVolatilityProfile(
        atr_value=atr_val,
        atr_pct=atr_pct,
        median_body_atr=median_body_atr,
        strong_body_atr=strong_body_atr,
        wick_ratio_median=wick_ratio_median,
        equal_level_tol_atr=equal_level_tol_atr,
        min_sweep_atr=min_sweep_atr,
        sr_cluster_tol_atr=sr_cluster_tol_atr,
    )


def find_pivots(df: pd.DataFrame, window: int) -> tuple[list[int], list[int]]:
    """
    فصل ۴.۱: Pivot High = سقفی بالاتر یا مساوی با window کندل قبل و بعد از خودش.
    Pivot Low = کف پایین‌تر یا مساوی با window کندل قبل و بعد.
    """
    highs = df["High"].values
    lows = df["Low"].values
    n = len(df)
    ph, pl = [], []
    if n < 2 * window + 1:
        return ph, pl
    for i in range(window, n - window):
        seg_h = highs[i - window : i + window + 1]
        seg_l = lows[i - window : i + window + 1]
        if highs[i] == seg_h.max() and np.argmax(seg_h) == window:
            ph.append(i)
        if lows[i] == seg_l.min() and np.argmin(seg_l) == window:
            pl.append(i)
    return ph, pl


@dataclass
class TrendLine:
    kind: str  # "RESISTANCE" | "SUPPORT"
    slope: float
    intercept: float
    x0: int
    x1: int
    touches: int
    age_candles: int
    angle_degrees: float
    current_price: float
    distance_pct: float
    velocity: str
    strength_score: float
    strength_class: str
    touch_indices: list[int] = field(default_factory=list)

    def value_at(self, x: int) -> float:
        return self.slope * x + self.intercept


def _fit_line(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    if len(xs) < 2:
        return 0.0, float(ys[-1]) if len(ys) else 0.0
    slope, intercept = np.polyfit(xs, ys, 1)
    return float(slope), float(intercept)


def _count_distinct_touches(
    df: pd.DataFrame,
    slope: float,
    intercept: float,
    kind: str,
    atr_value: float,
    min_gap: int,
    start_x: int,
) -> tuple[int, list[int]]:
    """شمارش برخوردهای مستقل با تلورانس مبتنی بر ATR و جلوگیری از شمارش تکراری کندل‌های چسبیده."""
    n = len(df)
    xs = np.arange(n)
    line_vals = slope * xs + intercept
    price = df["High"].values if kind == "RESISTANCE" else df["Low"].values
    closes = df["Close"].values

    tol = np.maximum(atr_value * 0.28, np.abs(line_vals) * 0.0012)
    raw_hits = np.where((xs >= start_x) & (np.abs(price - line_vals) <= tol))[0]

    distinct: list[int] = []
    for idx in raw_hits:
        if kind == "RESISTANCE" and closes[idx] > line_vals[idx] + tol[idx] * 0.75:
            continue
        if kind == "SUPPORT" and closes[idx] < line_vals[idx] - tol[idx] * 0.75:
            continue
        if not distinct or (idx - distinct[-1]) >= min_gap:
            distinct.append(int(idx))
    return len(distinct), distinct


def _velocity_of_departure(df: pd.DataFrame, touch_indices: list[int], atr_series: pd.Series, kind: str) -> str:
    """فصل ۵.۵: سرعت دورشدن جهت‌دار قیمت پس از آخرین برخورد با خط بر حسب ATR."""
    if not touch_indices:
        return "SLOW"
    last = touch_indices[-1]
    n = len(df)
    if last >= n - 2:
        return "SLOW"
    horizon = min(5, n - 1 - last)
    close = df["Close"].values
    move = (close[last] - close[last + horizon]) if kind == "RESISTANCE" else (close[last + horizon] - close[last])
    atr_at = float(atr_series.iloc[last]) if (last < len(atr_series) and not pd.isna(atr_series.iloc[last])) else float(
        atr_series.dropna().median() if not atr_series.dropna().empty else 1e-9
    )
    atr_at = max(atr_at, 1e-9)
    ratio = move / (atr_at * math.sqrt(horizon))
    return "FAST" if ratio >= 0.85 else "SLOW"


def _strength_score(
    touches: int,
    age_candles: int,
    angle: float,
    distance_pct: float,
    velocity: str,
    n_total: int,
) -> tuple[float, str]:
    """فصل ۵: میانگین وزنی فاکتورها (وزن قوی=۳، متوسط=۲، ضعیف=۱)."""
    touch_score = min(100.0, (touches / 5.0) * 100.0)
    age_score = min(100.0, (age_candles / max(1, n_total)) * 135.0)

    angle_abs = min(abs(angle), 90.0)
    if angle_abs <= 45:
        angle_score = 100.0 - (angle_abs / 45.0) * 20.0
    elif angle_abs <= 60:
        angle_score = 80.0 - ((angle_abs - 45.0) / 15.0) * 20.0
    else:
        angle_score = max(0.0, 60.0 - (angle_abs - 60.0) * 2.5)

    dist_score = max(0.0, 100.0 - abs(distance_pct) * 6.5)
    vel_score = 85.0 if velocity == "FAST" else 40.0

    weights = {"touch": 3, "age": 3, "angle": 2, "dist": 2, "vel": 1}
    total_w = sum(weights.values())
    score = (
        touch_score * weights["touch"]
        + age_score * weights["age"]
        + angle_score * weights["angle"]
        + dist_score * weights["dist"]
        + vel_score * weights["vel"]
    ) / total_w
    score = float(np.clip(score, 0, 100))

    if touches >= 4 and score >= 55:
        cls = "STRONG"
    elif touches >= 3 or score >= 45:
        cls = "MEDIUM"
    else:
        cls = "WEAK"
    return score, cls


def build_trendline(
    df: pd.DataFrame,
    pivot_idx: list[int],
    kind: str,
    atr_value: float,
    atr_series: pd.Series,
    pivot_window: int,
) -> TrendLine | None:
    """ساخت خط روند معتبر با ارزیابی خط ساختاری ۲ پیوت آخر در برابر رگرسیون ۳-۴ پیوت آخر."""
    if len(pivot_idx) < 2:
        return None

    used = pivot_idx[-4:] if len(pivot_idx) > 4 else pivot_idx
    xs = np.array(used, dtype=float)
    price_col = df["High"] if kind == "RESISTANCE" else df["Low"]
    ys = price_col.values[used].astype(float)
    min_gap = max(3, pivot_window // 2)

    x_struct = np.array([used[-2], used[-1]], dtype=float)
    y_struct = price_col.values[[used[-2], used[-1]]].astype(float)
    slope_s, intercept_s = _fit_line(x_struct, y_struct)

    slope_r, intercept_r = _fit_line(xs, ys)

    touches_s, idx_s = _count_distinct_touches(df, slope_s, intercept_s, kind, atr_value, min_gap, used[-2])
    touches_r, idx_r = _count_distinct_touches(df, slope_r, intercept_r, kind, atr_value, min_gap, used[0])

    if touches_r > touches_s or (touches_r == touches_s and len(used) >= 3):
        slope, intercept, touches, touch_idx = slope_r, intercept_r, touches_r, idx_r
        x0 = used[0]
    else:
        slope, intercept, touches, touch_idx = slope_s, intercept_s, touches_s, idx_s
        x0 = used[-2]

    n = len(df)
    x1 = n - 1
    age_candles = max(1, x1 - x0)

    norm_slope = slope / max(atr_value, 1e-9)
    angle_degrees = math.degrees(math.atan(norm_slope)) if not np.isnan(norm_slope) else 0.0

    current_price = float(df["Close"].iloc[-1])
    line_now = float(slope * (n - 1) + intercept)
    distance_pct = ((current_price - line_now) / line_now) * 100.0 if line_now else 0.0

    velocity = _velocity_of_departure(df, touch_idx, atr_series, kind)
    score, cls = _strength_score(touches, age_candles, angle_degrees, distance_pct, velocity, n)

    return TrendLine(
        kind=kind,
        slope=slope,
        intercept=intercept,
        x0=x0,
        x1=x1,
        touches=max(touches, 2),
        age_candles=age_candles,
        angle_degrees=angle_degrees,
        current_price=line_now,
        distance_pct=float(distance_pct),
        velocity=velocity,
        strength_score=score,
        strength_class=cls,
        touch_indices=touch_idx,
    )