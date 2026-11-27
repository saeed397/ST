"""
core/levels.py
فصل ۸: حمایت، مقاومت و اهداف قیمتی واقعی (سطوح افقی).
تولید دقیق ۳ مقاومت متوسط، ۳ مقاومت قوی، ۳ حمایت متوسط و ۳ حمایت قوی
مبتنی بر رفتار تاریخی و خوشه‌بندی تطبیقی ATR همان رمزارز.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import CoinVolatilityProfile, find_pivots


def _cluster_levels_atr(
    prices: np.ndarray,
    weights: np.ndarray,
    tol_abs: float,
) -> list[dict]:
    """خوشه‌بندی سطوح قیمتی نزدیک به هم با تلورانس مبتنی بر ATR واقعی کوین."""
    if len(prices) == 0:
        return []
    order = np.argsort(prices)
    prices = prices[order]
    weights = weights[order]

    clusters: list[dict] = []
    cur_prices = [float(prices[0])]
    cur_weight = float(weights[0])

    for p, w in zip(prices[1:], weights[1:]):
        ref = float(np.mean(cur_prices))
        if abs(float(p) - ref) <= tol_abs:
            cur_prices.append(float(p))
            cur_weight += float(w)
        else:
            clusters.append(
                {
                    "price": float(np.mean(cur_prices)),
                    "score": float(cur_weight),
                    "touches": len(cur_prices),
                }
            )
            cur_prices = [float(p)]
            cur_weight = float(w)

    clusters.append(
        {
            "price": float(np.mean(cur_prices)),
            "score": float(cur_weight),
            "touches": len(cur_prices),
        }
    )
    return clusters


def _pick_medium_and_strong(
    clusters: list[dict],
    current_price: float,
    direction: int,
    atr: float,
    df: pd.DataFrame,
) -> tuple[list[float], list[float]]:
    """
    جداکردن ۳ سطح متوسط واقعی و ۳ سطح قوی واقعی در جهت مشخص (1=مقاومت بالا، -1=حمایت پایین)
    با رعایت فاصله حداقلی مبتنی بر ATR.
    """
    filtered = [c for c in clusters if (c["price"] - current_price) * direction > atr * 0.15]
    by_distance = sorted(filtered, key=lambda c: (c["price"] - current_price) * direction)

    min_gap = atr * 0.40

    if len(by_distance) >= 6:
        scores = [c["score"] for c in by_distance]
        threshold = float(np.median(scores))
    else:
        threshold = 2.0

    strong_cands = [c for c in by_distance if c["score"] > threshold or c["touches"] >= 3]
    medium_cands = [c for c in by_distance if c not in strong_cands]

    def select_spaced(cands: list[dict], existing: list[float]) -> list[float]:
        out: list[float] = []
        for c in cands:
            p = float(c["price"])
            if any(abs(p - e) < min_gap for e in out + existing):
                continue
            out.append(p)
            if len(out) == 3:
                break
        return out

    strong = select_spaced(
        sorted(strong_cands, key=lambda c: (-c["score"], (c["price"] - current_price) * direction)),
        [],
    )
    medium = select_spaced(medium_cands, strong)

    if len(strong) < 3:
        remaining = [c for c in by_distance if all(abs(c["price"] - x) >= min_gap for x in strong + medium)]
        remaining_sorted = sorted(remaining, key=lambda c: -c["score"])
        for c in remaining_sorted:
            strong.append(float(c["price"]))
            if len(strong) == 3:
                break

    if len(medium) < 3:
        remaining = [c for c in by_distance if all(abs(c["price"] - x) >= min_gap for x in strong + medium)]
        for c in remaining:
            medium.append(float(c["price"]))
            if len(medium) == 3:
                break

    hist_range = float(df["High"].max() - df["Low"].min())
    step_unit = max(atr * 1.15, hist_range * 0.045)

    def complete_from_range(levels: list[float], other: list[float], mult_offset: float) -> list[float]:
        anchor = max(levels + other + [current_price]) if direction == 1 else min(levels + other + [current_price])
        k = 1
        while len(levels) < 3 and k <= 40:
            cand = anchor + direction * step_unit * (mult_offset + k * 0.85)
            if direction == -1 and cand <= 0:
                cand = max(current_price * (0.92 ** k), 1e-8)
            if cand > 0 and all(abs(cand - x) >= min_gap * 0.5 for x in levels + other):
                levels.append(float(cand))
            k += 1
        return sorted(levels, key=lambda p: (p - current_price) * direction)[:3]

    medium = complete_from_range(medium, strong, 0.4)
    strong = complete_from_range(strong, medium, 0.9)
    return medium, strong


def extract_levels(
    df: pd.DataFrame,
    pivot_highs: list[int],
    pivot_lows: list[int],
    profile: CoinVolatilityProfile,
    pivot_window: int,
) -> dict:
    """
    استخراج سطوح افقی واقعی از پیوت‌های ماژور (وزن ۲)، پیوت‌های مینور (وزن ۱)
    و نقاط تغییر نقش حمایت/مقاومت (S/R Flip) برای ساخت ۳+۳ مقاومت و ۳+۳ حمایت.
    """
    atr = profile.atr_value
    tol_abs = max(atr * profile.sr_cluster_tol_atr, float(df["Close"].iloc[-1]) * 0.0018)
    n = len(df)

    minor_w = max(2, pivot_window // 2)
    minor_ph, minor_pl = find_pivots(df, minor_w)

    high_prices: list[float] = []
    high_weights: list[float] = []
    low_prices: list[float] = []
    low_weights: list[float] = []

    def recency_weight(idx: int) -> float:
        return 1.0 + 0.6 * (idx / max(1, n - 1))

    for idx in pivot_highs:
        high_prices.append(float(df["High"].iloc[idx]))
        high_weights.append(2.0 * recency_weight(idx))
    for idx in minor_ph:
        if idx not in pivot_highs:
            high_prices.append(float(df["High"].iloc[idx]))
            high_weights.append(1.0 * recency_weight(idx))

    for idx in pivot_lows:
        low_prices.append(float(df["Low"].iloc[idx]))
        low_weights.append(2.0 * recency_weight(idx))
    for idx in minor_pl:
        if idx not in pivot_lows:
            low_prices.append(float(df["Low"].iloc[idx]))
            low_weights.append(1.0 * recency_weight(idx))

    current_price = float(df["Close"].iloc[-1])

    all_res_p = [p for p in high_prices] + [p for p in low_prices if p > current_price + atr * 0.15]
    all_res_w = [w for w in high_weights] + [w * 0.85 for p, w in zip(low_prices, low_weights) if p > current_price + atr * 0.15]

    all_sup_p = [p for p in low_prices] + [p for p in high_prices if p < current_price - atr * 0.15]
    all_sup_w = [w for w in low_weights] + [w * 0.85 for p, w in zip(high_prices, high_weights) if p < current_price - atr * 0.15]

    res_clusters = _cluster_levels_atr(np.array(all_res_p), np.array(all_res_w), tol_abs)
    sup_clusters = _cluster_levels_atr(np.array(all_sup_p), np.array(all_sup_w), tol_abs)

    res_medium, res_strong = _pick_medium_and_strong(res_clusters, current_price, 1, atr, df)
    sup_medium, sup_strong = _pick_medium_and_strong(sup_clusters, current_price, -1, atr, df)

    all_res_above = sorted(res_medium + res_strong)
    all_sup_below = sorted(sup_medium + sup_strong, reverse=True)

    return {
        "nearest_major_support": sup_strong[0] if sup_strong else (all_sup_below[0] if all_sup_below else None),
        "nearest_major_resistance": res_strong[0] if res_strong else (all_res_above[0] if all_res_above else None),
        "resistance_clusters": sorted(res_clusters, key=lambda c: -c["score"]),
        "support_clusters": sorted(sup_clusters, key=lambda c: -c["score"]),
        "resistance_medium": res_medium,
        "resistance_strong": res_strong,
        "support_medium": sup_medium,
        "support_strong": sup_strong,
        "key_static_levels": sorted(all_sup_below + all_res_above),
    }


def build_target_ladder(current_price: float, atr: float, side: str, level_info: dict) -> dict:
    """بازگرداندن ۳ مقاومت متوسط و ۳ مقاومت قوی + ۳ حمایت متوسط و ۳ حمایت قوی واقعی."""
    res_med = level_info.get("resistance_medium", [])
    res_str = level_info.get("resistance_strong", [])
    sup_med = level_info.get("support_medium", [])
    sup_str = level_info.get("support_strong", [])

    if side == "BUY":
        return {
            "medium": res_med,
            "strong": res_str,
            "resistance_medium": res_med,
            "resistance_strong": res_str,
            "support_medium": sup_med,
            "support_strong": sup_str,
        }
    return {
        "medium": sup_med,
        "strong": sup_str,
        "resistance_medium": res_med,
        "resistance_strong": res_str,
        "support_medium": sup_med,
        "support_strong": sup_str,
    }