"""
core/engine.py
موتور ارکستراسیون کامل پایپ‌لاین:
دریافت داده چندمنبعی -> پروفایل نوسان اختصاصی رمزارز -> پیوت و خط روند ->
شناسایی الگو + کارایی تاریخی واقعی -> سطوح افقی ۳+۳ واقعی ->
کالیبراسیون و بک‌تست ۴ مرحله‌ای Stop-Hunt / Liquidity Sweep ->
تأیید تایم‌فریم بالاتر -> قیمت‌گذاری استاندارد و Stop-Hunt -> فیلتر سخت و تصمیم نهایی.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import data_loader as dl
from . import indicators as ind
from . import levels as lv
from . import liquidity as liq
from . import patterns as pat
from . import signals as sig


@dataclass
class AnalysisResult:
    ok: bool
    reason: str = ""
    market: dict = field(default_factory=dict)
    profile: ind.CoinVolatilityProfile | None = None
    upper_line: ind.TrendLine | None = None
    lower_line: ind.TrendLine | None = None
    pattern: pat.PatternResult | None = None
    level_info: dict = field(default_factory=dict)
    liquidity_zone_buy: liq.LiquidityZone | None = None
    liquidity_zone_sell: liq.LiquidityZone | None = None
    stophunt_buy: liq.StopHuntCalibration | None = None
    stophunt_sell: liq.StopHuntCalibration | None = None
    standard_signal: dict = field(default_factory=dict)
    stophunt_signal: dict = field(default_factory=dict)
    confidence: sig.ConfidenceScore | None = None
    hard_filters_passed: bool = False
    hard_filter_reasons: list = field(default_factory=list)
    final_decision: str = "HOLD"
    ladder_buy: dict = field(default_factory=dict)
    ladder_sell: dict = field(default_factory=dict)
    sides: dict = field(default_factory=dict)
    htf_info: dict = field(default_factory=dict)


def _evaluate_htf_bias(display_symbol: str, timeframe: str) -> dict:
    """بررسی ساختار و جهت تایم‌فریم یک مرحله بالاتر."""
    htf = dl.higher_timeframe(timeframe)
    if not htf:
        return {"htf": None, "available": False, "bias": "NEUTRAL", "buy_aligned": True, "sell_aligned": True}

    htf_md = dl.load_market_data(display_symbol, htf)
    if not htf_md.ok or len(htf_md.df) < 30:
        return {"htf": htf, "available": False, "bias": "NEUTRAL", "buy_aligned": True, "sell_aligned": True}

    hdf = htf_md.df
    h_cfg = dl.TIMEFRAME_MATRIX[htf]
    h_atr_s = ind.compute_atr(hdf, h_cfg["atr_period"])
    h_prof = ind.compute_coin_profile(hdf, h_atr_s)
    h_pw = dl.resolve_pivot_window(htf, "متوسط")
    h_ph, h_pl = ind.find_pivots(hdf, h_pw)

    close_now = float(hdf["Close"].iloc[-1])
    ema_fast = float(hdf["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    ema_slow = float(hdf["Close"].ewm(span=50, adjust=False).mean().iloc[-1])

    up = ind.build_trendline(hdf, h_ph, "RESISTANCE", h_prof.atr_value, h_atr_s, h_pw) if len(h_ph) >= 2 else None
    lo = ind.build_trendline(hdf, h_pl, "SUPPORT", h_prof.atr_value, h_atr_s, h_pw) if len(h_pl) >= 2 else None

    bull_votes = 0
    bear_votes = 0
    if close_now > ema_fast and ema_fast >= ema_slow:
        bull_votes += 1
    elif close_now < ema_fast and ema_fast <= ema_slow:
        bear_votes += 1

    if lo is not None and lo.slope > 0:
        bull_votes += 1
    if up is not None and up.slope < 0:
        bear_votes += 1

    if len(h_ph) >= 2 and close_now > float(hdf["High"].iloc[h_ph[-2]]):
        bull_votes += 1
    if len(h_pl) >= 2 and close_now < float(hdf["Low"].iloc[h_pl[-2]]):
        bear_votes += 1

    if bull_votes > bear_votes:
        bias = "BULLISH"
    elif bear_votes > bull_votes:
        bias = "BEARISH"
    else:
        bias = "NEUTRAL"

    return {
        "htf": htf,
        "available": True,
        "bias": bias,
        "buy_aligned": bias in ("BULLISH", "NEUTRAL"),
        "sell_aligned": bias in ("BEARISH", "NEUTRAL"),
    }


def run_analysis(
    display_symbol: str,
    timeframe: str,
    side_preference: str,
    rr_target: float,
    require_htf_confirm: bool = False,
    pivot_sensitivity: str = "متوسط (پیش‌فرض پیشنهادی)",
) -> AnalysisResult:
    md = dl.load_market_data(display_symbol, timeframe)
    if not md.ok or not md.data_sufficient:
        return AnalysisResult(ok=False, reason=md.reason or "داده کافی نیست.")

    df = md.df
    cfg = dl.TIMEFRAME_MATRIX[timeframe]
    pivot_window = dl.resolve_pivot_window(timeframe, pivot_sensitivity)
    atr_period = cfg["atr_period"]

    atr_series = ind.compute_atr(df, atr_period)
    profile = ind.compute_coin_profile(df, atr_series)
    atr_value = profile.atr_value
    current_price = float(df["Close"].iloc[-1])

    pivot_highs, pivot_lows = ind.find_pivots(df, pivot_window)
    if len(pivot_highs) < 2 or len(pivot_lows) < 2:
        fallback_w = max(2, pivot_window - 2)
        pivot_highs, pivot_lows = ind.find_pivots(df, fallback_w)
        pivot_window = fallback_w

    if len(pivot_highs) < 2 or len(pivot_lows) < 2:
        return AnalysisResult(
            ok=False,
            reason="تعداد Pivotهای معتبر برای رسم خط روند کافی نیست؛ اطلاعات معتبر برای این بخش موجود نیست.",
        )

    upper_line = ind.build_trendline(df, pivot_highs, "RESISTANCE", atr_value, atr_series, pivot_window)
    lower_line = ind.build_trendline(df, pivot_lows, "SUPPORT", atr_value, atr_series, pivot_window)
    if upper_line is None or lower_line is None:
        return AnalysisResult(ok=False, reason="ساخت خط روند ممکن نشد.")

    pattern = pat.analyze_pattern(df, upper_line, lower_line, profile)
    level_info = lv.extract_levels(df, pivot_highs, pivot_lows, profile, pivot_window)

    stophunt_buy, liq_zone_buy = liq.calibrate_stop_hunt(
        df=df,
        profile=profile,
        atr_series=atr_series,
        pivot_idx=pivot_lows,
        side="BUY_SIDE",
        pivot_window=pivot_window,
        rr_target=rr_target,
        line_strength_class=lower_line.strength_class,
    )
    stophunt_sell, liq_zone_sell = liq.calibrate_stop_hunt(
        df=df,
        profile=profile,
        atr_series=atr_series,
        pivot_idx=pivot_highs,
        side="SELL_SIDE",
        pivot_window=pivot_window,
        rr_target=rr_target,
        line_strength_class=upper_line.strength_class,
    )

    htf_info = _evaluate_htf_bias(display_symbol, timeframe)

    def build_side(side: str) -> dict:
        stophunt_cal = stophunt_buy if side == "BUY" else stophunt_sell
        liq_zone = liq_zone_buy if side == "BUY" else liq_zone_sell
        htf_aligned = htf_info["buy_aligned"] if side == "BUY" else htf_info["sell_aligned"]

        base_stop = sig.structural_stop_loss(
            side, current_price, liq_zone, stophunt_cal, level_info, profile
        )
        std_rows = sig.build_risk_ladder(
            side, current_price, base_stop, profile, rr_target, level_info
        )
        std_rr = min(r.rr for r in std_rows) if std_rows else 0.0

        action, trigger = sig.immediate_signal(
            side=side,
            current_price=current_price,
            upper_strength=upper_line.strength_class,
            lower_strength=lower_line.strength_class,
            breakout_vol_ratio=pattern.breakout_volume_ratio,
            pattern_status=pattern.pattern_status,
            maturity_pct=pattern.maturity_pct,
            rr_check=std_rr,
            stophunt_cal=stophunt_cal,
            htf_aligned=htf_aligned,
            require_htf_confirm=require_htf_confirm,
        )

        entry_sh = stophunt_cal.optimized_limit_price
        base_stop_sh = sig.anti_hunt_stop_loss(
            side, stophunt_cal.calibrated_boundary, liq_zone, profile
        )
        sh_rows = sig.build_risk_ladder(
            side, entry_sh, base_stop_sh, profile, rr_target, level_info
        )
        sh_rr = min(r.rr for r in sh_rows) if sh_rows else 0.0
        sh_action, sh_trigger = sig.limit_signal(side, stophunt_cal, sh_rr)

        ladder = lv.build_target_ladder(current_price, atr_value, side, level_info)

        target_ref = std_rows[0].take_profit if std_rows else current_price
        sr_confluence = bool(
            (
                side == "BUY"
                and level_info["nearest_major_resistance"]
                and abs(level_info["nearest_major_resistance"] - target_ref) / max(current_price, 1e-9) < 0.025
            )
            or (
                side == "SELL"
                and level_info["nearest_major_support"]
                and abs(level_info["nearest_major_support"] - target_ref) / max(current_price, 1e-9) < 0.025
            )
        )

        cal_base = 70.0 if stophunt_cal.calibration_status == "CALIBRATED" else (
            50.0 if stophunt_cal.calibration_status == "PARTIALLY_CALIBRATED" else 30.0
        )
        stage_bonus = stophunt_cal.active_stages.get("stage_count", 0) * 7.5
        stophunt_quality = min(100.0, cal_base + stage_bonus)

        conf = sig.compute_confidence(
            upper_score=upper_line.strength_score,
            lower_score=lower_line.strength_score,
            breakout_vol_ratio=pattern.breakout_volume_ratio,
            rr=std_rr,
            maturity_pct=pattern.maturity_pct,
            sr_confluence=sr_confluence,
            stophunt_quality=stophunt_quality,
        )

        std_sl_first = std_rows[0].stop_loss if std_rows else base_stop
        sl_inside_liquidity = liq_zone.zone_lower <= std_sl_first <= liq_zone.zone_upper
        htf_blocked = bool(require_htf_confirm and not htf_aligned)

        passed, reasons = sig.apply_hard_filters(
            data_sufficient=md.data_sufficient,
            rr=std_rr,
            entry_defined=True,
            stop_defined=base_stop is not None,
            sl_inside_liquidity=sl_inside_liquidity,
            pattern_valid=pattern.pattern_status != "UNKNOWN",
            htf_blocked=htf_blocked,
        )
        decision = sig.final_decision(action, passed, conf.score_class)
        sh_decision = sig.final_decision(sh_action, (sh_rr >= sig.MIN_RR and md.data_sufficient), conf.score_class)

        return {
            "side": side,
            "standard": {
                "entry": current_price,
                "rows": std_rows,
                "action": action,
                "trigger": trigger,
                "rr": std_rr,
            },
            "stophunt": {
                "entry": entry_sh,
                "rows": sh_rows,
                "action": sh_action,
                "decision": sh_decision,
                "trigger": sh_trigger,
                "calibration": stophunt_cal,
                "liquidity_zone": liq_zone,
                "rr": sh_rr,
            },
            "ladder": ladder,
            "confidence": conf,
            "hard_filters_passed": passed,
            "hard_filter_reasons": reasons,
            "final_decision": decision,
            "htf_aligned": htf_aligned,
        }

    sides_to_build: list[str] = []
    if side_preference in ("BUY", "BOTH"):
        sides_to_build.append("BUY")
    if side_preference in ("SELL", "BOTH"):
        sides_to_build.append("SELL")

    if not sides_to_build:
        return AnalysisResult(ok=False, reason="جهت سیگنالی انتخاب نشده است.")

    built = {s: build_side(s) for s in sides_to_build}
    primary = built[sides_to_build[0]]

    return AnalysisResult(
        ok=True,
        market={
            "symbol": display_symbol,
            "timeframe": timeframe,
            "current_price": current_price,
            "candles_analyzed": md.candles_analyzed,
            "atr_value": atr_value,
            "atr_pct": profile.atr_pct,
            "atr_period": atr_period,
            "pivot_window": pivot_window,
            "data_source": md.data_source,
            "data_sufficient": md.data_sufficient,
            "reason": md.reason,
            "df": df,
        },
        profile=profile,
        upper_line=upper_line,
        lower_line=lower_line,
        pattern=pattern,
        level_info=level_info,
        liquidity_zone_buy=liq_zone_buy,
        liquidity_zone_sell=liq_zone_sell,
        stophunt_buy=stophunt_buy,
        stophunt_sell=stophunt_sell,
        standard_signal={s: built[s]["standard"] for s in built},
        stophunt_signal={s: built[s]["stophunt"] for s in built},
        confidence=primary["confidence"],
        hard_filters_passed=primary["hard_filters_passed"],
        hard_filter_reasons=primary["hard_filter_reasons"],
        final_decision=primary["final_decision"],
        ladder_buy=built.get("BUY", {}).get("ladder", {}),
        ladder_sell=built.get("SELL", {}).get("ladder", {}),
        sides=built,
        htf_info=htf_info,
    )