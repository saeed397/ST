"""
core/patterns.py
فصل ۶: شناسایی الگوهای کلاسیک با شیب نرمال‌شده
فصل ۷: اعتبارسنجی الگو (بلوغ/Apex، حجم، تقارن، فضای خالی، کارایی واقعی از بک‌تست)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .indicators import CoinVolatilityProfile, TrendLine


@dataclass
class PatternResult:
    pattern_name: str
    pattern_status: str  # CONSOLIDATING | APPROACHING_BREAKOUT | BREAKING_OUT | SWEEP_REJECTION
    maturity_pct: float
    volume_trend: str  # DECREASING | FLAT | INCREASING
    breakout_volume_ratio: float
    temporal_symmetry_pct: float
    white_space: str  # YES | NO
    white_space_quality: str  # HIGH | MEDIUM | LOW
    historical_efficiency: float | None
    geometric_target: float | None
    bias: str  # BULLISH | BEARISH | NEUTRAL


def _classify_shape(upper: TrendLine, lower: TrendLine, atr_value: float) -> tuple[str, str]:
    """تشخیص الگو بر اساس شیب نرمال‌شده نسبت به ATR (مقیاس‌پذیر برای هر قیمت)."""
    up_norm = upper.slope / max(atr_value, 1e-9)
    lo_norm = lower.slope / max(atr_value, 1e-9)
    flat_th = 0.04

    up_flat = abs(up_norm) < flat_th
    lo_flat = abs(lo_norm) < flat_th
    up_rising = up_norm > flat_th
    lo_rising = lo_norm > flat_th
    up_falling = up_norm < -flat_th
    lo_falling = lo_norm < -flat_th

    converging = (up_norm - lo_norm) < -flat_th * 0.5

    if up_flat and lo_flat:
        return "مستطیل (Rectangle)", "NEUTRAL"
    if up_flat and lo_rising:
        return "مثلث صعودی (Ascending Triangle)", "BULLISH"
    if lo_flat and up_falling:
        return "مثلث نزولی (Descending Triangle)", "BEARISH"
    if up_falling and lo_rising:
        return "مثلث متقارن (Symmetrical Triangle)", "NEUTRAL"
    if up_rising and lo_rising:
        if converging:
            return "کنج صعودی (Rising Wedge)", "BEARISH"
        return "کانال صعودی (Ascending Channel)", "BULLISH"
    if up_falling and lo_falling:
        if converging:
            return "کنج نزولی (Falling Wedge)", "BULLISH"
        return "کانال نزولی (Descending Channel)", "BEARISH"
    if converging:
        return "کنج (Wedge)", "NEUTRAL"
    return "بدون الگوی کامل — نزدیک‌ترین فرم در حال شکل‌گیری", "NEUTRAL"


def _volume_trend(df: pd.DataFrame, x0: int, x1: int) -> str:
    if "Volume" not in df.columns or df["Volume"].isna().all():
        return "FLAT"
    seg = df["Volume"].iloc[x0 : x1 + 1].dropna()
    if len(seg) < 4:
        return "FLAT"
    half = len(seg) // 2
    first, second = float(seg.iloc[:half].mean()), float(seg.iloc[half:].mean())
    if first <= 0:
        return "FLAT"
    if second < first * 0.85:
        return "DECREASING"
    if second > first * 1.15:
        return "INCREASING"
    return "FLAT"


def _breakout_volume_ratio(df: pd.DataFrame) -> float:
    if "Volume" not in df.columns or df["Volume"].isna().all():
        return 1.0
    vol = df["Volume"].dropna()
    if len(vol) < 15:
        return 1.0
    recent_avg = float(vol.iloc[-15:-1].mean())
    if recent_avg <= 0:
        return 1.0
    last = float(vol.iloc[-1])
    return float(last / recent_avg)


def _temporal_symmetry(upper: TrendLine, lower: TrendLine) -> float:
    age_u = max(1, upper.age_candles)
    age_l = max(1, lower.age_candles)
    diff_pct = abs(age_u - age_l) / max(age_u, age_l) * 100.0
    return round(max(0.0, 100.0 - diff_pct), 1)


def _apex_maturity(df: pd.DataFrame, upper: TrendLine, lower: TrendLine) -> float:
    n = len(df)
    slope_diff = upper.slope - lower.slope
    if abs(slope_diff) < 1e-9:
        age = max(upper.age_candles, lower.age_candles)
        return float(np.clip((age / max(1, n)) * 100.0, 0, 100))
    x_apex = (lower.intercept - upper.intercept) / slope_diff
    start_x = min(upper.x0, lower.x0)
    total_span = x_apex - start_x
    elapsed = (n - 1) - start_x
    if total_span <= 0:
        return 85.0
    maturity = (elapsed / total_span) * 100.0
    return float(np.clip(maturity, 0, 120))


def _white_space(df: pd.DataFrame, upper: TrendLine, lower: TrendLine) -> tuple[str, str]:
    x0 = min(upper.x0, lower.x0)
    x1 = len(df) - 1
    span = max(1, x1 - x0)
    density = span / max(1, (upper.touches + lower.touches))
    if density > 18:
        return "YES", "LOW"
    if density > 9:
        return "YES", "MEDIUM"
    return "NO", "HIGH"


def _pattern_status(
    df: pd.DataFrame,
    maturity_pct: float,
    upper_now: float,
    lower_now: float,
    atr: float,
) -> str:
    """تمایز کلیدی: عبور سایه و بسته شدن داخل خط = SWEEP_REJECTION؛ کلوز بیرون = BREAKING_OUT."""
    close_now = float(df["Close"].iloc[-1])
    high_now = float(df["High"].iloc[-1])
    low_now = float(df["Low"].iloc[-1])
    buf = atr * 0.1

    if close_now > upper_now + buf or close_now < lower_now - buf:
        return "BREAKING_OUT"
    if (high_now > upper_now + buf and close_now <= upper_now) or (
        low_now < lower_now - buf and close_now >= lower_now
    ):
        return "SWEEP_REJECTION"
    if maturity_pct >= 72:
        return "APPROACHING_BREAKOUT"
    return "CONSOLIDATING"


def _compute_real_historical_efficiency(
    df: pd.DataFrame,
    upper: TrendLine,
    lower: TrendLine,
    profile: CoinVolatilityProfile,
) -> float | None:
    """محاسبه کارایی تاریخی واقعی الگو و واکنش خطوط از تاریخچه کندل‌های همین رمزارز."""
    n = len(df)
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    atr = profile.atr_value

    successes = 0
    trials = 0

    for idx in upper.touch_indices:
        if idx >= n - 6:
            continue
        trials += 1
        entry = closes[idx]
        target = entry - atr * 1.5
        stop = highs[idx] + atr * 0.8
        for k in range(idx + 1, min(idx + 16, n)):
            if highs[k] > stop:
                break
            if lows[k] <= target:
                successes += 1
                break

    for idx in lower.touch_indices:
        if idx >= n - 6:
            continue
        trials += 1
        entry = closes[idx]
        target = entry + atr * 1.5
        stop = lows[idx] - atr * 0.8
        for k in range(idx + 1, min(idx + 16, n)):
            if lows[k] < stop:
                break
            if highs[k] >= target:
                successes += 1
                break

    if trials < 4:
        return None
    return round((successes / trials) * 100.0, 1)


def _geometric_target(
    pattern_name: str,
    upper: TrendLine,
    lower: TrendLine,
    breakout_price: float,
    bias: str,
) -> float | None:
    height = abs(upper.current_price - lower.current_price)
    if height <= 0:
        return None
    direction = 1 if bias == "BULLISH" else (-1 if bias == "BEARISH" else 1)
    return float(breakout_price + direction * height)


def analyze_pattern(
    df: pd.DataFrame,
    upper: TrendLine,
    lower: TrendLine,
    profile: CoinVolatilityProfile,
) -> PatternResult:
    atr = profile.atr_value
    pattern_name, bias = _classify_shape(upper, lower, atr)

    x0 = min(upper.x0, lower.x0)
    x1 = len(df) - 1
    maturity = _apex_maturity(df, upper, lower)
    vol_trend = _volume_trend(df, x0, x1)
    breakout_ratio = _breakout_volume_ratio(df)
    symmetry = _temporal_symmetry(upper, lower)
    white_space, ws_quality = _white_space(df, upper, lower)

    current_price = float(df["Close"].iloc[-1])
    status = _pattern_status(df, maturity, upper.current_price, lower.current_price, atr)
    historical_efficiency = _compute_real_historical_efficiency(df, upper, lower, profile)
    target = _geometric_target(pattern_name, upper, lower, current_price, bias)

    return PatternResult(
        pattern_name=pattern_name,
        pattern_status=status,
        maturity_pct=round(min(maturity, 100.0), 1),
        volume_trend=vol_trend,
        breakout_volume_ratio=round(breakout_ratio, 2),
        temporal_symmetry_pct=symmetry,
        white_space=white_space,
        white_space_quality=ws_quality,
        historical_efficiency=historical_efficiency,
        geometric_target=target,
        bias=bias,
    )