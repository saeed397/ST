"""
core/explanations.py
موتور تولید توضیحات ساده و عامیانه (Signal-as-Text / Conditional Matrix):
متن هر دکمه ℹ️ دقیقاً بر اساس داده‌ها و اعداد واقعی همان رمزارز در همان لحظه ساخته می‌شود.
"""

from __future__ import annotations


def _fmt_num(val: float | None) -> str:
    if val is None:
        return "نامشخص"
    if val >= 100:
        return f"{val:,.2f}"
    if val >= 1:
        return f"{val:,.4f}"
    return f"{val:,.6f}"


def generate_dynamic_explanations(res, side_data: dict, side: str, params: dict) -> dict[str, str]:
    """تولید ماتریس شرطی متن فارسی ساده متناسب با خروجی لحظه‌ای همان سیگنال."""
    symbol = res.market["symbol"]
    tf = res.market["timeframe"]
    price = res.market["current_price"]
    atr_pct = res.market.get("atr_pct", 0.0)

    up = res.upper_line
    low = res.lower_line
    pat = res.pattern
    ladder = side_data["ladder"]
    std = side_data["standard"]
    sh = side_data["stophunt"]
    cal = sh["calibration"]
    zone = sh["liquidity_zone"]
    conf = side_data["confidence"]
    htf = res.htf_info or {}

    side_fa = "خرید (Buy)" if side == "BUY" else "فروش (Sell)"

    target_line = low if side == "BUY" else up
    other_line = up if side == "BUY" else low
    target_name = "حمایت پایینی" if side == "BUY" else "مقاومت بالایی"
    if target_line.strength_score >= 65:
        line_verdict = f"این خط با امتیاز {target_line.strength_score:.0f} از ۱۰۰ و {target_line.touches} برخورد معتبر بسیار محکم است و تکیه‌گاه خوبی برای معامله {side_fa} محسوب می‌شود."
    elif target_line.strength_score >= 45:
        line_verdict = f"این خط با امتیاز {target_line.strength_score:.0f} در سطح متوسط قرار دارد؛ بهتر است حتماً با تأیید حجم یا منتظر ماندن برای نقطه Stop-Hunt معامله کنید."
    else:
        line_verdict = f"امتیاز {target_line.strength_score:.0f} ضعیف است (زیر ۴۰-۴۵)؛ به‌تنهایی به این خط اعتماد نکنید و حتماً مراقب شکست جعلی باشید."

    angle_note = (
        f"زاویه نرمال‌شده خط {abs(target_line.angle_degrees):.1f} درجه است که شیب ملایم و سالمی محسوب می‌شود."
        if abs(target_line.angle_degrees) <= 55
        else f"زاویه خط تند ({abs(target_line.angle_degrees):.1f} درجه) است؛ در زاویه‌های تند احتمال اصلاح ناگهانی بیشتر است."
    )
    line_text = (
        f"برای {symbol} در تایم‌فریم {tf}، وضعیت {target_name} مهم‌ترین معیار شماست. {line_verdict} "
        f"{angle_note} خط مقابل نیز امتیاز {other_line.strength_score:.0f} دارد."
    )

    if pat.maturity_pct > 85:
        mat_msg = f"بلوغ الگو به {pat.maturity_pct:.0f}٪ رسیده یعنی الگو خیلی کهنه شده و خطر حرکت فیک (برگشت ناگهانی بعد از شکست) زیاد است."
    elif 50 <= pat.maturity_pct <= 75:
        mat_msg = f"بلوغ الگو {pat.maturity_pct:.0f}٪ است که بهترین بازه طلایی (۵۰ تا ۷۵٪) برای آماده شدن جهت حرکت اصلی محسوب می‌شود."
    else:
        mat_msg = f"بلوغ الگو {pat.maturity_pct:.0f}٪ است؛ یعنی الگو هنوز جا برای نوسان داخل ساختار دارد."

    if pat.breakout_volume_ratio >= 1.2:
        vol_msg = f"حجم معاملات الان {pat.breakout_volume_ratio:.2f} برابر میانگین است که نشان‌دهنده ورود پول واقعی است."
    else:
        vol_msg = f"حجم معاملات الان {pat.breakout_volume_ratio:.2f} برابر میانگین است (کمی پایین)؛ پس برای ورود عجله نکنید."

    eff_msg = (
        f"در بک‌تست گذشته همین رمزارز، {pat.historical_efficiency:.0f}٪ واکنش‌ها به این خطوط موفق بوده‌اند."
        if pat.historical_efficiency is not None
        else "تعداد برخوردهای کامل قبلی برای آمار دقیق الگو کم بوده است."
    )
    pattern_text = (
        f"الگوی فعلی «{pat.pattern_name}» با وضعیت {pat.pattern_status} تشخیص داده شد. "
        f"{mat_msg} {vol_msg} {eff_msg}"
    )

    res_med = ladder.get("resistance_medium", [])
    res_str = ladder.get("resistance_strong", [])
    sup_med = ladder.get("support_medium", [])
    sup_str = ladder.get("support_strong", [])
    near_res = res_med[0] if res_med else (res_str[0] if res_str else None)
    near_sup = sup_med[0] if sup_med else (sup_str[0] if sup_str else None)
    res_dist = ((near_res - price) / price * 100.0) if near_res else 0.0
    sup_dist = ((price - near_sup) / price * 100.0) if near_sup else 0.0

    sr_text = (
        f"قیمت الان ({_fmt_num(price)}) بین نزدیک‌ترین حمایت واقعی ({_fmt_num(near_sup)} با فاصله {sup_dist:.1f}٪ پایین‌تر) "
        f"و نزدیک‌ترین مقاومت واقعی ({_fmt_num(near_res)} با فاصله {res_dist:.1f}٪ بالاتر) قرار دارد. "
        f"سطوح «قوی» (سبز/قرمز) جاهایی هستند که نهنگ‌ها و خریداران/فروشندگان بزرگ بارها قیمت را از آنجا برگردانده‌اند "
        f"و برای تعیین حد سود و حد ضرر مطمئن‌ترند؛ سطوح «متوسط» (زرد) ایستگاه‌های میانی قیمت هستند."
    )

    std_rows = std["rows"]
    std_decision = side_data["final_decision"]
    htf_str = ""
    if htf.get("available"):
        htf_tf = htf.get("htf")
        htf_bias = htf.get("bias")
        align_word = "هم‌سو" if side_data.get("htf_aligned") else "مخالف"
        htf_str = f" تایم‌فریم بالاتر ({htf_tf}) در وضعیت {htf_bias} و {align_word} با این سیگنال است."

    if std_decision in ("EXECUTE_LONG", "EXECUTE_SHORT"):
        std_status_msg = f"شرایط برای ورود فوری ({side_fa}) روی قیمت فعلی {_fmt_num(price)} قابل قبول است."
    else:
        reasons_txt = "، ".join(side_data["hard_filter_reasons"]) if side_data["hard_filter_reasons"] else std["trigger"]
        std_status_msg = f"الان ورود فوری توصیه نمی‌شود (وضعیت: {std_decision}) به دلیل: {reasons_txt}."

    std_range_msg = ""
    if len(std_rows) >= 3:
        std_range_msg = (
            f" ردیف ۴۰٪ محافظه‌کارترین گزینه است (حدضرر {_fmt_num(std_rows[0].stop_loss)} و حدسود {_fmt_num(std_rows[0].take_profit)}) "
            f"و ردیف ۸۰٪ برای نوسان‌گیری عمیق‌تر با حدضرر {_fmt_num(std_rows[2].stop_loss)} و هدف {_fmt_num(std_rows[2].take_profit)} طراحی شده است."
        )
    standard_text = (
        f"{std_status_msg}{htf_str} تمام اعداد دقیقاً بر اساس نوسان اختصاصی {symbol} "
        f"(میانگین نوسان {atr_pct:.2f}٪ در هر کندل {tf}) محاسبه شده‌اند.{std_range_msg}"
    )

    stages = cal.active_stages
    active_list = [
        name for key, name in [
            ("sweep", "۱-شکار با سایه"),
            ("reclaim", "۲-بازگشت داخل سطح"),
            ("displacement", "۳-حرکت قدرتمند"),
            ("choch", "۴-تغییر ساختار"),
        ]
        if stages.get(key)
    ]
    active_str = "، ".join(active_list) if active_list else "هنوز شکار جدیدی روی این محدوده رخ نداده (منتظر لمس قیمت)"
    sh_rows = sh["rows"]
    sh_tp = _fmt_num(sh_rows[0].take_profit) if sh_rows else "—"
    sh_sl = _fmt_num(sh_rows[0].stop_loss) if sh_rows else "—"

    stophunt_text = (
        f"بر اساس بک‌تست {res.market['candles_analyzed']} کندل گذشته {symbol} در تایم‌فریم {tf} "
        f"({cal.sample_size} نمونه شکار واقعی با نرخ بازگشت {cal.sweep_reclaim_rate_pct:.0f}٪ و ضریب نوسان {cal.backtest_volatility_multiplier:.2f}×ATR)، "
        f"محدوده جمع شدن حدضررها بین {_fmt_num(zone.zone_lower)} تا {_fmt_num(zone.zone_upper)} است. "
        f"نقطه بهینه سفارش معلق (Limit) روی {_fmt_num(cal.optimized_limit_price)} قرار دارد (با حدسود پایه {sh_tp} و حدضرر ضدشکار {sh_sl}). "
        f"وضعیت مراحل ۴گانه الان: {active_str}."
    )

    comp = conf.components
    fa_labels = {
        "upper_line_strength": "قدرت خط مقاومت",
        "lower_line_strength": "قدرت خط حمایت",
        "breakout_volume": "حجم معاملات",
        "risk_reward": "نسبت سود به ریسک",
        "pattern_maturity": "بلوغ الگو",
        "sr_confluence": "هم‌راستایی حمایت/مقاومت",
        "stophunt_quality": "کیفیت Stop-Hunt",
    }
    best_k = max(comp, key=lambda k: comp[k])
    worst_k = min(comp, key=lambda k: comp[k])
    if conf.total >= 70:
        conf_advice = "شرایط فنی تمیز و هماهنگ است."
    elif conf.total >= 55:
        conf_advice = "شرایط متوسط است؛ مدیریت سرمایه را دقیق رعایت کنید."
    else:
        conf_advice = "امتیاز پایین است؛ یا صبر کنید یا فقط با حجم کم روی سفارش Stop-Hunt ریسک کنید."

    confidence_text = (
        f"امتیاز کل این سیگنال {conf.total:.0f} از ۱۰۰ ({conf.score_class}) است. {conf_advice} "
        f"نقطه قوت فعلی «{fa_labels.get(best_k, best_k)}» ({comp[best_k]}) "
        f"و نقطه ضعف فعلی «{fa_labels.get(worst_k, worst_k)}» ({comp[worst_k]}) است."
    )

    return {
        "line_strength": line_text,
        "pattern": pattern_text,
        "support_resistance": sr_text,
        "standard_box": standard_text,
        "stophunt_box": stophunt_text,
        "confidence_score": confidence_text,
    }