"""
core/liquidity.py
فصل ۱۰: نقدینگی و فرضیه Stop-Hunt / Liquidity Sweep
فصل ۱۱: کالیبراسیون اختصاصی عمق شکار از بک‌تست واقعی همان رمزارز در همان تایم‌فریم

فرآیند ۴ مرحله‌ای معتبر:
1. Sweep (شکار): عبور سایه از سطح مهم (حداقل به اندازه نویز اختصاصی کوین)
2. Reclaim (بازگشت): بسته شدن کندل داخل سطح (نه شکست واقعی / Breakout)
3. Displacement (حرکت قدرتمند): کندل قدرتمند برگشتی در جهت مخالف شکار
4. CHoCH (تغییر ساختار): شکست سقف/کف مهم قبلی در جهت جدید
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .indicators import CoinVolatilityProfile, find_pivots


@dataclass
class LiquidityZone:
    side: str  # BUY_SIDE | SELL_SIDE
    structural_level: float
    zone_lower: float
    zone_upper: float
    zone_mid: float
    source: str
    strength: str
    equal_level_count: int = 1


@dataclass
class StopHuntCalibration:
    hypothesis_status: str
    calibrated_boundary: float
    optimized_limit_price: float
    sweep_depth_pct: float
    backtest_volatility_multiplier: float
    safe_boundary_multiplier: float
    calibration_status: str  # CALIBRATED | PARTIALLY_CALIBRATED | NOT_CALIBRATED
    sample_size: int
    completed_4stage_count: int
    sweep_reclaim_rate_pct: float
    backtest_win_rate_pct: float
    active_stages: dict = field(default_factory=dict)
    evidence_for: list[str] = field(default_factory=list)
    evidence_against: list[str] = field(default_factory=list)


def _select_liquidity_target(
    df: pd.DataFrame,
    pivot_idx: list[int],
    side: str,
    profile: CoinVolatilityProfile,
    pivot_window: int,
) -> tuple[float, str, int]:
    """شناسایی بهترین سطح تجمع نقدینگی (Equal Highs/Lows یا آخرین سوئینگ معتبر)."""
    current_price = float(df["Close"].iloc[-1])
    atr = profile.atr_value
    eq_tol = atr * profile.equal_level_tol_atr

    minor_w = max(2, pivot_window // 2)
    minor_ph, minor_pl = find_pivots(df, minor_w)
    base_idx = sorted(set(pivot_idx + minor_pl)) if side == "BUY_SIDE" else sorted(set(pivot_idx + minor_ph))

    prices_arr = df["Low"].values if side == "BUY_SIDE" else df["High"].values
    n = len(df)
    recent_floor = max(0, n - 120)

    candidates = []
    for idx in base_idx:
        if idx < recent_floor:
            continue
        lvl = float(prices_arr[idx])
        if side == "BUY_SIDE" and lvl <= current_price + atr * 0.35:
            eq_count = sum(1 for j in base_idx if j >= recent_floor and abs(float(prices_arr[j]) - lvl) <= eq_tol)
            dist_atr = abs(current_price - lvl) / atr
            score = eq_count * 2.5 - dist_atr * 0.35 + (idx / n) * 1.5
            candidates.append((score, lvl, "EQUAL_LOWS" if eq_count >= 2 else "PIVOT_LOW", eq_count))
        elif side == "SELL_SIDE" and lvl >= current_price - atr * 0.35:
            eq_count = sum(1 for j in base_idx if j >= recent_floor and abs(float(prices_arr[j]) - lvl) <= eq_tol)
            dist_atr = abs(lvl - current_price) / atr
            score = eq_count * 2.5 - dist_atr * 0.35 + (idx / n) * 1.5
            candidates.append((score, lvl, "EQUAL_HIGHS" if eq_count >= 2 else "PIVOT_HIGH", eq_count))

    if candidates:
        best = max(candidates, key=lambda x: x[0])
        return best[1], best[2], best[3]

    lookback = min(len(df), max(20, pivot_window * 3))
    if side == "BUY_SIDE":
        lvl = float(df["Low"].iloc[-lookback:].min())
        return lvl, "RECENT_SWING_LOW", 1
    lvl = float(df["High"].iloc[-lookback:].max())
    return lvl, "RECENT_SWING_HIGH", 1


def identify_liquidity_zone(
    df: pd.DataFrame,
    structural_level: float,
    profile: CoinVolatilityProfile,
    side: str,
    source: str,
    strength: str,
    median_mult: float,
    safe_mult: float,
    equal_count: int = 1,
) -> LiquidityZone:
    """محاسبه محدوده واقعی Liquidity Sweep بر اساس رفتار نوسانی و عمق شکار همان رمزارز."""
    atr = profile.atr_value
    inner_offset = max(atr * profile.min_sweep_atr, structural_level * 0.0008)
    outer_offset = max(atr * max(median_mult * 1.15, safe_mult * 0.9), atr * 0.45)

    if side == "BUY_SIDE":
        zone_upper = structural_level - inner_offset * 0.5
        zone_lower = structural_level - outer_offset
    else:
        zone_lower = structural_level + inner_offset * 0.5
        zone_upper = structural_level + outer_offset

    zone_mid = (zone_lower + zone_upper) / 2.0
    return LiquidityZone(
        side=side,
        structural_level=float(structural_level),
        zone_lower=float(zone_lower),
        zone_upper=float(zone_upper),
        zone_mid=float(zone_mid),
        source=source,
        strength=strength,
        equal_level_count=equal_count,
    )


def _detect_live_4_stages(
    df: pd.DataFrame,
    structural_level: float,
    side: str,
    profile: CoinVolatilityProfile,
    pivot_window: int,
) -> dict:
    """تشخیص وضعیت ۴ مرحله اصلی روی کندل‌های اخیر."""
    n = len(df)
    recent_start = max(2, n - max(12, pivot_window))
    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    atr = profile.atr_value
    min_sweep = atr * profile.min_sweep_atr
    strong_body = atr * profile.strong_body_atr

    sweep_idx: int | None = None
    reclaim_idx: int | None = None
    disp_idx: int | None = None
    choch_done = False

    if side == "BUY_SIDE":
        for i in range(recent_start, n):
            if lows[i] < structural_level - min_sweep:
                for r in range(i, min(i + 3, n)):
                    if closes[r] > structural_level:
                        sweep_idx = i
                        reclaim_idx = r
                        break
                if reclaim_idx is not None:
                    break
        if reclaim_idx is not None:
            for d in range(reclaim_idx, min(reclaim_idx + 4, n)):
                body = closes[d] - opens[d]
                if body >= strong_body and closes[d] > structural_level:
                    disp_idx = d
                    break
            prior_start = max(0, sweep_idx - max(10, pivot_window * 2))
            prior_high = float(highs[prior_start:sweep_idx].max()) if sweep_idx > prior_start else float(highs[sweep_idx])
            check_from = disp_idx if disp_idx is not None else reclaim_idx
            if any(closes[k] > prior_high or highs[k] > prior_high for k in range(check_from, n)):
                choch_done = True
    else:
        for i in range(recent_start, n):
            if highs[i] > structural_level + min_sweep:
                for r in range(i, min(i + 3, n)):
                    if closes[r] < structural_level:
                        sweep_idx = i
                        reclaim_idx = r
                        break
                if reclaim_idx is not None:
                    break
        if reclaim_idx is not None:
            for d in range(reclaim_idx, min(reclaim_idx + 4, n)):
                body = opens[d] - closes[d]
                if body >= strong_body and closes[d] < structural_level:
                    disp_idx = d
                    break
            prior_start = max(0, sweep_idx - max(10, pivot_window * 2))
            prior_low = float(lows[prior_start:sweep_idx].min()) if sweep_idx > prior_start else float(lows[sweep_idx])
            check_from = disp_idx if disp_idx is not None else reclaim_idx
            if any(closes[k] < prior_low or lows[k] < prior_low for k in range(check_from, n)):
                choch_done = True

    stages = {
        "sweep": sweep_idx is not None,
        "reclaim": reclaim_idx is not None,
        "displacement": disp_idx is not None,
        "choch": choch_done,
    }
    stage_count = sum(1 for v in stages.values() if v)
    if choch_done and disp_idx is not None:
        status = "CHOCH_CONFIRMED"
    elif disp_idx is not None:
        status = "DISPLACEMENT_CONFIRMED"
    elif reclaim_idx is not None:
        status = "RECLAIM_CONFIRMED"
    elif sweep_idx is not None:
        status = "SWEEP_IN_PROGRESS"
    else:
        status = "LIQUIDITY_ZONE_UNTESTED"

    stages["stage_count"] = stage_count
    stages["status"] = status
    return stages


def run_historical_stophunt_backtest(
    df: pd.DataFrame,
    atr_series: pd.Series,
    pivot_idx: list[int],
    side: str,
    profile: CoinVolatilityProfile,
    pivot_window: int,
    rr_target: float = 2.0,
) -> dict:
    """بک‌تست اختصاصی روی تاریخچه واقعی ۲۰۰ تا ۳۰۰+ کندل همان رمزارز در همان تایم‌فریم."""
    n = len(df)
    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values

    minor_w = max(2, pivot_window // 2)
    minor_ph, minor_pl = find_pivots(df, minor_w)
    scan_pivots = sorted(set(pivot_idx + (minor_pl if side == "BUY_SIDE" else minor_ph)))

    reclaim_ratios: list[float] = []
    all_sweep_attempts = 0
    reclaimed_count = 0
    completed_4stage = 0
    wins = 0
    evaluated_trades = 0

    for p in scan_pivots:
        if p >= n - 8 or p < 4:
            continue
        atr_p = float(atr_series.iloc[p]) if (p < len(atr_series) and not pd.isna(atr_series.iloc[p])) else profile.atr_value
        if atr_p <= 0:
            continue

        level = float(lows[p] if side == "BUY_SIDE" else highs[p])
        min_sweep = atr_p * profile.min_sweep_atr
        strong_body = atr_p * profile.strong_body_atr

        horizon_end = min(p + max(18, pivot_window * 3), n - 4)
        for w in range(p + 1, horizon_end):
            if side == "BUY_SIDE":
                if lows[w] < level - min_sweep:
                    all_sweep_attempts += 1
                    rec_idx = None
                    max_depth = level - lows[w]
                    for r in range(w, min(w + 3, n)):
                        max_depth = max(max_depth, level - lows[r])
                        if closes[r] > level:
                            rec_idx = r
                            break
                    if rec_idx is not None:
                        reclaimed_count += 1
                        ratio = max_depth / atr_p
                        if 0.05 <= ratio <= 4.5:
                            reclaim_ratios.append(float(ratio))

                        disp_idx = None
                        for d in range(rec_idx, min(rec_idx + 4, n)):
                            if (closes[d] - opens[d]) >= strong_body and closes[d] > level:
                                disp_idx = d
                                break
                        prior_high = float(highs[max(0, p):w].max()) if w > p else float(highs[p])
                        choch_idx = None
                        if disp_idx is not None:
                            for c in range(disp_idx, min(disp_idx + 8, n)):
                                if closes[c] > prior_high or highs[c] > prior_high:
                                    choch_idx = c
                                    break
                        if disp_idx is not None and choch_idx is not None:
                            completed_4stage += 1
                            entry_bt = float(closes[rec_idx])
                            sl_bt = float(level - max_depth - atr_p * 0.25)
                            risk_bt = max(entry_bt - sl_bt, atr_p * 0.3)
                            tp_bt = entry_bt + risk_bt * rr_target
                            evaluated_trades += 1
                            for k in range(rec_idx + 1, min(rec_idx + 35, n)):
                                if lows[k] <= sl_bt:
                                    break
                                if highs[k] >= tp_bt:
                                    wins += 1
                                    break
                    break
            else:
                if highs[w] > level + min_sweep:
                    all_sweep_attempts += 1
                    rec_idx = None
                    max_depth = highs[w] - level
                    for r in range(w, min(w + 3, n)):
                        max_depth = max(max_depth, highs[r] - level)
                        if closes[r] < level:
                            rec_idx = r
                            break
                    if rec_idx is not None:
                        reclaimed_count += 1
                        ratio = max_depth / atr_p
                        if 0.05 <= ratio <= 4.5:
                            reclaim_ratios.append(float(ratio))

                        disp_idx = None
                        for d in range(rec_idx, min(rec_idx + 4, n)):
                            if (opens[d] - closes[d]) >= strong_body and closes[d] < level:
                                disp_idx = d
                                break
                        prior_low = float(lows[max(0, p):w].min()) if w > p else float(lows[p])
                        choch_idx = None
                        if disp_idx is not None:
                            for c in range(disp_idx, min(disp_idx + 8, n)):
                                if closes[c] < prior_low or lows[c] < prior_low:
                                    choch_idx = c
                                    break
                        if disp_idx is not None and choch_idx is not None:
                            completed_4stage += 1
                            entry_bt = float(closes[rec_idx])
                            sl_bt = float(level + max_depth + atr_p * 0.25)
                            risk_bt = max(sl_bt - entry_bt, atr_p * 0.3)
                            tp_bt = entry_bt - risk_bt * rr_target
                            evaluated_trades += 1
                            for k in range(rec_idx + 1, min(rec_idx + 35, n)):
                                if highs[k] >= sl_bt:
                                    break
                                if lows[k] <= tp_bt:
                                    wins += 1
                                    break
                    break

    sample = len(reclaim_ratios)
    recent = reclaim_ratios[-30:] if sample > 30 else reclaim_ratios

    if sample >= 20:
        status = "CALIBRATED"
        median_mult = float(np.median(recent))
        safe_mult = float(np.quantile(recent, 0.80))
    elif sample >= 7:
        status = "PARTIALLY_CALIBRATED"
        median_mult = float(np.median(recent))
        safe_mult = float(np.quantile(recent, 0.80))
    elif sample >= 1:
        status = "PARTIALLY_CALIBRATED"
        median_mult = float(np.median(recent))
        safe_mult = float(max(recent) * 1.15)
    else:
        status = "NOT_CALIBRATED"
        median_mult = float(np.clip(0.55 + 0.65 * profile.wick_ratio_median, 0.65, 2.2))
        safe_mult = float(median_mult * 1.45)

    median_mult = float(np.clip(median_mult, 0.35, 3.0))
    safe_mult = float(np.clip(max(safe_mult, median_mult * 1.2), 0.55, 3.6))

    reclaim_rate = (reclaimed_count / all_sweep_attempts * 100.0) if all_sweep_attempts > 0 else 0.0
    win_rate = (wins / evaluated_trades * 100.0) if evaluated_trades > 0 else reclaim_rate * 0.65

    return {
        "median_mult": median_mult,
        "safe_mult": safe_mult,
        "sample_size": sample,
        "status": status,
        "all_attempts": all_sweep_attempts,
        "reclaimed_count": reclaimed_count,
        "completed_4stage": completed_4stage,
        "reclaim_rate_pct": round(reclaim_rate, 1),
        "win_rate_pct": round(float(np.clip(win_rate, 0.0, 100.0)), 1),
    }


def calibrate_stop_hunt(
    df: pd.DataFrame,
    profile: CoinVolatilityProfile,
    atr_series: pd.Series,
    pivot_idx: list[int],
    side: str,
    pivot_window: int,
    rr_target: float,
    line_strength_class: str,
) -> tuple[StopHuntCalibration, LiquidityZone]:
    """کالیبراسیون کامل Stop-Hunt و استخراج ناحیه نقدینگی از بک‌تست واقعی رمزارز."""
    structural_level, source_name, eq_count = _select_liquidity_target(
        df, pivot_idx, side, profile, pivot_window
    )
    bt = run_historical_stophunt_backtest(
        df, atr_series, pivot_idx, side, profile, pivot_window, rr_target
    )

    median_mult = bt["median_mult"]
    safe_mult = bt["safe_mult"]
    atr_val = profile.atr_value

    liq_zone = identify_liquidity_zone(
        df=df,
        structural_level=structural_level,
        profile=profile,
        side=side,
        source=source_name,
        strength=line_strength_class,
        median_mult=median_mult,
        safe_mult=safe_mult,
        equal_count=eq_count,
    )

    direction = -1 if side == "BUY_SIDE" else 1
    optimized_limit = structural_level + direction * median_mult * atr_val
    boundary = structural_level + direction * safe_mult * atr_val

    if side == "BUY_SIDE":
        optimized_limit = float(np.clip(optimized_limit, liq_zone.zone_lower + atr_val * 0.05, liq_zone.zone_upper))
        boundary = min(boundary, liq_zone.zone_lower - atr_val * 0.1)
    else:
        optimized_limit = float(np.clip(optimized_limit, liq_zone.zone_lower, liq_zone.zone_upper - atr_val * 0.05))
        boundary = max(boundary, liq_zone.zone_upper + atr_val * 0.1)

    sweep_depth_pct = abs(structural_level - boundary) / max(structural_level, 1e-9) * 100.0
    active_stages = _detect_live_4_stages(df, structural_level, side, profile, pivot_window)

    evidence_for, evidence_against = [], []
    if bt["status"] == "CALIBRATED":
        evidence_for.append(
            f"ضریب اختصاصی از {bt['sample_size']} رخداد تاریخی Sweep استخراج شد "
            f"(نرخ بازگشت: {bt['reclaim_rate_pct']:.0f}٪)."
        )
    elif bt["status"] == "PARTIALLY_CALIBRATED":
        evidence_for.append(f"ضریب از {bt['sample_size']} رخداد تاریخی این رمزارز استخراج شد.")
        evidence_against.append("تعداد رخدادها کمتر از ۲۰ مورد است؛ دقت با احتیاط بیشتر لحاظ شود.")
    else:
        evidence_against.append("رخداد Sweep کامل در پنجره اخیر یافت نشد؛ از پروفایل سایه اختصاصی کوین استفاده شد.")

    if active_stages["stage_count"] >= 2:
        evidence_for.append(f"{active_stages['stage_count']} مرحله از ۴ مرحله Stop-Hunt در کندل‌های اخیر فعال است.")

    calibration = StopHuntCalibration(
        hypothesis_status=active_stages["status"],
        calibrated_boundary=float(boundary),
        optimized_limit_price=float(optimized_limit),
        sweep_depth_pct=float(sweep_depth_pct),
        backtest_volatility_multiplier=float(median_mult),
        safe_boundary_multiplier=float(safe_mult),
        calibration_status=bt["status"],
        sample_size=bt["sample_size"],
        completed_4stage_count=bt["completed_4stage"],
        sweep_reclaim_rate_pct=bt["reclaim_rate_pct"],
        backtest_win_rate_pct=bt["win_rate_pct"],
        active_stages=active_stages,
        evidence_for=evidence_for,
        evidence_against=evidence_against,
    )
    return calibration, liq_zone