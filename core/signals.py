"""
core/signals.py
فصل ۹: سیگنال فوری و لیمیت
فصل ۱۳: مدیریت حدضرر ضدشکار و قیمت‌گذاری ۳ سطح ریسک (۴۰٪، ۶۵٪، ۸۰٪) بر مبنای سطوح واقعی و نوسان کوین
فصل ۱۴: امتیاز اطمینان ساختاری (غیرذهنی)
فصل ۱۶: فیلترهای سخت و تصمیم نهایی (همراه با تأیید تایم‌فریم بالاتر)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .indicators import CoinVolatilityProfile
from .liquidity import LiquidityZone, StopHuntCalibration

MIN_RR = 1.5


@dataclass
class RiskRow:
    risk_pct: int
    take_profit: float
    entry: float
    stop_loss: float
    rr: float


@dataclass
class SignalGroup:
    group_name: str  # "STANDARD" | "STOPHUNT"
    side: str  # BUY | SELL
    entry_price: float
    rows: list[RiskRow]
    trigger: str


@dataclass
class ConfidenceScore:
    total: float
    score_class: str
    components: dict[str, float]


def _pick_structural_stop_anchor(
    side: str,
    entry: float,
    liq_zone: LiquidityZone,
    stophunt_cal: StopHuntCalibration,
    level_info: dict,
    profile: CoinVolatilityProfile,
) -> float:
    """تعیین حدضرر پایه خارج از محدوده نقدینگی (ضد Stop-Hunt) تا حدضرر در تله شکار قرار نگیرد."""
    atr = profile.atr_value
    buffer = atr * (0.25 + 0.12 * profile.wick_ratio_median)

    if side == "BUY":
        safe_floor = min(liq_zone.zone_lower, stophunt_cal.calibrated_boundary) - buffer
        sup_levels = [
            p for p in (level_info.get("support_medium", []) + level_info.get("support_strong", []))
            if p < entry - atr * 0.45 and p <= liq_zone.zone_lower
        ]
        if sup_levels:
            nearest_safe_sup = max(sup_levels) - buffer * 0.6
            if (entry - nearest_safe_sup) <= (entry - safe_floor) * 1.45:
                return float(min(safe_floor, nearest_safe_sup))
        return float(safe_floor)

    safe_ceil = max(liq_zone.zone_upper, stophunt_cal.calibrated_boundary) + buffer
    res_levels = [
        p for p in (level_info.get("resistance_medium", []) + level_info.get("resistance_strong", []))
        if p > entry + atr * 0.45 and p >= liq_zone.zone_upper
    ]
    if res_levels:
        nearest_safe_res = min(res_levels) + buffer * 0.6
        if (nearest_safe_res - entry) <= (safe_ceil - entry) * 1.45:
            return float(max(safe_ceil, nearest_safe_res))
    return float(safe_ceil)


def _snap_tp_to_real_levels(
    side: str,
    entry: float,
    stop_loss: float,
    rr_target: float,
    level_info: dict,
    atr: float,
    tier_index: int,
) -> tuple[float, float]:
    """لنگر انداختن حدسود روی سطوح واقعی مقاومت/حمایت با تضمین حداقل R:R هدف."""
    direction = 1 if side == "BUY" else -1
    risk = abs(entry - stop_loss)
    min_tp = entry + direction * risk * rr_target
    ideal_tp = entry + direction * risk * (rr_target + tier_index * 0.18)

    if side == "BUY":
        candidates = sorted(
            p for p in (level_info.get("resistance_medium", []) + level_info.get("resistance_strong", []))
            if p >= min_tp - atr * 0.15
        )
        if candidates:
            picked = min(candidates, key=lambda p: abs(p - ideal_tp))
            if (picked - entry) / max(risk, 1e-9) >= rr_target * 0.96:
                tp = float(picked)
                return tp, float((tp - entry) / max(risk, 1e-9))
    else:
        candidates = sorted(
            (
                p for p in (level_info.get("support_medium", []) + level_info.get("support_strong", []))
                if p <= min_tp + atr * 0.15
            ),
            reverse=True,
        )
        if candidates:
            picked = min(candidates, key=lambda p: abs(p - ideal_tp))
            if (entry - picked) / max(risk, 1e-9) >= rr_target * 0.96:
                tp = float(picked)
                return tp, float((entry - tp) / max(risk, 1e-9))

    tp = float(ideal_tp)
    rr = abs(tp - entry) / max(risk, 1e-9)
    return tp, float(rr)


def build_risk_ladder(
    side: str,
    entry: float,
    base_stop: float,
    profile: CoinVolatilityProfile,
    rr_target: float,
    level_info: dict,
    risk_levels: tuple[int, ...] = (40, 65, 80),
) -> list[RiskRow]:
    """تولید ۳ قیمت‌گذاری دقیق برای درصد ریسک ۴۰٪، ۶۵٪ و ۸۰٪."""
    direction = 1 if side == "BUY" else -1
    atr = profile.atr_value
    rows: list[RiskRow] = []

    base_risk_dist = abs(entry - base_stop)
    min_sane_risk = atr * (0.45 + 0.15 * profile.wick_ratio_median)
    if base_risk_dist < min_sane_risk:
        base_risk_dist = min_sane_risk

    vol_factor = float(np.clip(0.85 + 0.25 * profile.wick_ratio_median, 0.85, 1.35))

    for idx, pct in enumerate(risk_levels):
        extra_mult = ((pct - 40) / 100.0) * vol_factor * 1.15
        stop_dist = base_risk_dist * (1.0 + extra_mult)
        stop_loss = float(entry - direction * stop_dist)
        if stop_loss <= 0:
            stop_loss = float(entry * 0.5)

        tp, real_rr = _snap_tp_to_real_levels(
            side, entry, stop_loss, rr_target, level_info, atr, idx
        )
        rows.append(
            RiskRow(
                risk_pct=pct,
                take_profit=tp,
                entry=float(entry),
                stop_loss=stop_loss,
                rr=real_rr,
            )
        )
    return rows


def structural_stop_loss(
    side: str,
    entry: float,
    liq_zone: LiquidityZone,
    stophunt_cal: StopHuntCalibration,
    level_info: dict,
    profile: CoinVolatilityProfile,
) -> float:
    return _pick_structural_stop_anchor(side, entry, liq_zone, stophunt_cal, level_info, profile)


def anti_hunt_stop_loss(
    side: str,
    liquidity_boundary: float,
    liq_zone: LiquidityZone,
    profile: CoinVolatilityProfile,
) -> float:
    """حدضرر ضد شکار — کاملاً خارج از مرز نهایی باکس نقدینگی و عمق شکار کالیبره‌شده."""
    buffer = profile.atr_value * (0.30 + 0.12 * profile.wick_ratio_median)
    if side == "BUY":
        return float(min(liquidity_boundary, liq_zone.zone_lower) - buffer)
    return float(max(liquidity_boundary, liq_zone.zone_upper) + buffer)


def immediate_signal(
    side: str,
    current_price: float,
    upper_strength: str,
    lower_strength: str,
    breakout_vol_ratio: float,
    pattern_status: str,
    maturity_pct: float,
    rr_check: float,
    stophunt_cal: StopHuntCalibration,
    htf_aligned: bool,
    require_htf_confirm: bool,
) -> tuple[str, str]:
    """تصمیم سیگنال استاندارد (فوری) با ترکیب ساختار، حجم، ۴ مرحله Stop-Hunt و تایم‌فریم بالاتر."""
    weak_line = (side == "BUY" and lower_strength == "WEAK") or (side == "SELL" and upper_strength == "WEAK")
    low_volume = breakout_vol_ratio < 1.15
    over_mature = maturity_pct > 85
    low_rr = rr_check < MIN_RR
    stage_count = stophunt_cal.active_stages.get("stage_count", 0)

    if low_rr:
        return "CANCEL_LOW_RR", "نسبت ریسک به ریوارد کمتر از حداقل مجاز (۱:۱.۵) است."
    if require_htf_confirm and not htf_aligned:
        return "HOLD", "الزام تأیید تایم‌فریم بالاتر فعال است و روند تایم‌فریم بالاتر هنوز هم‌سو نیست."
    if over_mature and stage_count < 3:
        return "HOLD", "بلوغ الگو بیش از ۸۵٪ — احتمال شکست جعلی (Fading) بالاست."
    if weak_line and low_volume and stage_count < 2:
        return "HOLD", "قدرت خط حمایت/مقاومت ضعیف و حجم شکست ناکافی — ورود فوری توصیه نمی‌شود."
    if stage_count >= 3:
        action = "LONG" if side == "BUY" else "SHORT"
        return action, f"تأیید {stage_count} مرحله از زنجیره Stop-Hunt (شکار، بازگشت، حرکت قدرتمند / تغییر ساختار)."
    if pattern_status == "BREAKING_OUT" and not low_volume:
        action = "LONG" if side == "BUY" else "SHORT"
        return action, "شکست معتبر ساختار همراه با تأیید حجمی."
    if pattern_status == "SWEEP_REJECTION":
        action = "LONG" if side == "BUY" else "SHORT"
        return action, "شکار سایه‌ای و بازگشت سریع داخل سطح (Sweep & Reclaim)."
    if pattern_status in ("APPROACHING_BREAKOUT", "CONSOLIDATING"):
        action = "LONG" if side == "BUY" else "SHORT"
        return action, "واکنش به دیوار ساختاری با شرایط قابل قبول."
    return "HOLD", "شرایط تأیید کامل شکست/واکنش هنوز فراهم نیست."


def limit_signal(
    side: str,
    calibration: StopHuntCalibration,
    rr_check: float,
) -> tuple[str, str]:
    """سیگنال دوم بر مبنای شکار همزمان محدوده Liquidity Sweep و Stop-Hunt."""
    if rr_check < MIN_RR:
        return "CANCEL_LOW_RR", "نسبت ریسک به ریوارد سیگنال لیمیت کمتر از حد مجاز است."
    action = "LIMIT_LONG" if side == "BUY" else "LIMIT_SHORT"
    stage_cnt = calibration.active_stages.get("stage_count", 0)
    trigger = (
        f"سفارش معلق روی ناحیه همپوشانی Liquidity Sweep و Stop-Hunt "
        f"(نرخ بازگشت تاریخی این رمزارز: {calibration.sweep_reclaim_rate_pct:.0f}٪ | "
        f"نرخ موفقیت ۴ مرحله‌ای: {calibration.backtest_win_rate_pct:.0f}٪)."
    )
    if stage_cnt >= 2:
        trigger += f" هم‌اکنون {stage_cnt} مرحله از ۴ مرحله شکار فعال شده است."
    if calibration.calibration_status == "NOT_CALIBRATED":
        trigger += " توجه: تعداد رخدادهای کامل تاریخی کم است و از پروفایل نوسان اختصاصی کوین استفاده شد."
    return action, trigger


def compute_confidence(
    upper_score: float,
    lower_score: float,
    breakout_vol_ratio: float,
    rr: float,
    maturity_pct: float,
    sr_confluence: bool,
    stophunt_quality: float,
) -> ConfidenceScore:
    """امتیاز اطمینان ساختاری از ۱۰۰."""
    c_upper = (upper_score / 100.0) * 20.0
    c_lower = (lower_score / 100.0) * 20.0

    vol_norm = float(np.clip((breakout_vol_ratio - 0.85) / 1.15, 0.0, 1.0))
    c_vol = vol_norm * 15.0

    rr_norm = float(np.clip((rr - MIN_RR) / (3.0 - MIN_RR), 0.0, 1.0))
    c_rr = rr_norm * 15.0

    if 50 <= maturity_pct <= 75:
        c_mat = 10.0
    elif 35 <= maturity_pct < 50 or 75 < maturity_pct <= 85:
        c_mat = 6.5
    else:
        c_mat = 2.5

    c_confluence = 10.0 if sr_confluence else 4.5
    c_stophunt = (float(np.clip(stophunt_quality, 0.0, 100.0)) / 100.0) * 10.0

    total = float(np.clip(c_upper + c_lower + c_vol + c_rr + c_mat + c_confluence + c_stophunt, 0.0, 100.0))

    if total >= 85:
        cls = "VERY_STRONG"
    elif total >= 70:
        cls = "VALID"
    elif total >= 55:
        cls = "MEDIUM"
    elif total >= 40:
        cls = "WEAK"
    else:
        cls = "REJECTED"

    return ConfidenceScore(
        total=round(total, 1),
        score_class=cls,
        components={
            "upper_line_strength": round(c_upper, 1),
            "lower_line_strength": round(c_lower, 1),
            "breakout_volume": round(c_vol, 1),
            "risk_reward": round(c_rr, 1),
            "pattern_maturity": round(c_mat, 1),
            "sr_confluence": round(c_confluence, 1),
            "stophunt_quality": round(c_stophunt, 1),
        },
    )


def apply_hard_filters(
    data_sufficient: bool,
    rr: float,
    entry_defined: bool,
    stop_defined: bool,
    sl_inside_liquidity: bool,
    pattern_valid: bool,
    htf_blocked: bool = False,
) -> tuple[bool, list[str]]:
    """فیلترهای سخت — در صورت نقض شرایط بنیادین، سیگنال مسدود می‌شود."""
    reasons: list[str] = []
    if not data_sufficient:
        reasons.append("کمبود داده تاریخی")
    if rr < MIN_RR:
        reasons.append("R:R کمتر از ۱:۱.۵")
    if not entry_defined or not stop_defined:
        reasons.append("ورود یا حدضرر مشخص نیست")
    if sl_inside_liquidity:
        reasons.append("حدضرر داخل ناحیه نقدینگی قرار دارد")
    if not pattern_valid:
        reasons.append("الگوی شناسایی‌شده معتبر نیست")
    if htf_blocked:
        reasons.append("عدم هم‌راستایی با تایم‌فریم بالاتر")
    return (len(reasons) == 0), reasons


def final_decision(action: str, hard_filters_passed: bool, score_class: str) -> str:
    if not hard_filters_passed:
        return "HOLD" if action == "HOLD" else "CANCEL_LOW_RR"
    if action in ("HOLD", "CANCEL_LOW_RR"):
        return action
    if score_class == "REJECTED":
        return "HOLD"
    mapping = {
        "LONG": "EXECUTE_LONG",
        "SHORT": "EXECUTE_SHORT",
        "LIMIT_LONG": "PLACE_LIMIT_LONG",
        "LIMIT_SHORT": "PLACE_LIMIT_SHORT",
    }
    return mapping.get(action, "HOLD")