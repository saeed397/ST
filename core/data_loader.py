"""
core/data_loader.py
لایه دریافت و آماده‌سازی داده چندمنبعی با Failover خودکار.

منابع معتبر و بدون نیاز به API بایننس (به ترتیب اولویت):
1. Yahoo Finance (yfinance)
2. Gate.io Public Spot API v4 (https://api.gateio.ws/api/v4/spot/candlesticks)
3. KuCoin Public Spot API v1 (https://api.kucoin.com/api/v1/market/candles)
4. OKX Public API v5 (https://openapi.okx.com/api/v5/market/candles)
5. CoinGecko Public OHLC (https://api.coingecko.com/api/v3/coins/{id}/ohlc)

قواعد:
• ممنوعیت مطلق: هرگونه داده یا API بایننس
• هیچ داده فرضی ساخته نمی‌شود. در صورت قطعی همه منابع -> پیام دقیق خطا.
• تعداد کندل‌ها در تایم‌فریم‌های مختلف به گونه‌ای تنظیم شده که سابقه ۲۰۰ تا ۳۰۰+ کندل
  برای بک‌تست اختصاصی همان رمزارز در دسترس باشد.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import requests

try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None

# ---------------------------------------------------------------------------
# نمادها
# ---------------------------------------------------------------------------
# نمایش کاربر -> (نماد یاهو فایننس, شناسه کوین‌گکو)
CRYPTO_UNIVERSE = {
    "BTC": ("BTC-USD", "bitcoin"),
    "ETH": ("ETH-USD", "ethereum"),
    "SOL": ("SOL-USD", "solana"),
    "BNB": ("BNB-USD", "binancecoin"),
    "XRP": ("XRP-USD", "ripple"),
    "ADA": ("ADA-USD", "cardano"),
    "DOGE": ("DOGE-USD", "dogecoin"),
    "AVAX": ("AVAX-USD", "avalanche-2"),
    "LINK": ("LINK-USD", "chainlink"),
    "MATIC": ("MATIC-USD", "matic-network"),
    "DOT": ("DOT-USD", "polkadot"),
    "LTC": ("LTC-USD", "litecoin"),
    "TON": ("TON11419-USD", "the-open-network"),
    "TRX": ("TRX-USD", "tron"),
    "ATOM": ("ATOM-USD", "cosmos"),
}

# ترتیب تایم‌فریم‌ها (برای پیدا کردن «یک مرحله بالاتر» جهت تأیید)
TIMEFRAME_ORDER = ["15m", "1h", "4h", "1D", "1W"]

# ماتریس مقیاس‌بندی تعداد کندل، پنجره پیوت و دوره ATR (۲۰۰ تا ۳۰۰+ کندل بک‌تست)
TIMEFRAME_MATRIX = {
    "15m": dict(
        yf_interval="15m",
        resample=None,
        period="60d",
        min_candles=220,
        target_candles=500,
        pivot_window=(10, 22),
        atr_period=24,
        gate_interval="15m",
        kucoin_type="15min",
        okx_bar="15m",
        seconds=900,
    ),
    "1h": dict(
        yf_interval="60m",
        resample=None,
        period="730d",
        min_candles=200,
        target_candles=350,
        pivot_window=(7, 15),
        atr_period=14,
        gate_interval="1h",
        kucoin_type="1hour",
        okx_bar="1H",
        seconds=3600,
    ),
    "4h": dict(
        yf_interval="60m",
        resample="4h",
        period="730d",
        min_candles=200,
        target_candles=300,
        pivot_window=(5, 11),
        atr_period=14,
        gate_interval="4h",
        kucoin_type="4hour",
        okx_bar="4H",
        seconds=14400,
    ),
    "1D": dict(
        yf_interval="1d",
        resample=None,
        period="2y",
        min_candles=180,
        target_candles=300,
        pivot_window=(3, 7),
        atr_period=14,
        gate_interval="1d",
        kucoin_type="1day",
        okx_bar="1D",
        seconds=86400,
    ),
    "1W": dict(
        yf_interval="1wk",
        resample=None,
        period="10y",
        min_candles=80,
        target_candles=250,
        pivot_window=(2, 5),
        atr_period=8,
        gate_interval="7d",
        kucoin_type="1week",
        okx_bar="1W",
        seconds=604800,
    ),
}

_REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; CryptoQuantAnalyzer/1.0)",
    "Accept": "application/json",
}


def higher_timeframe(tf: str) -> str | None:
    """یک تایم‌فریم بالاتر جهت تأیید ساختاری برمی‌گرداند."""
    if tf not in TIMEFRAME_ORDER:
        return None
    idx = TIMEFRAME_ORDER.index(tf)
    if idx + 1 < len(TIMEFRAME_ORDER):
        return TIMEFRAME_ORDER[idx + 1]
    return None


def resolve_pivot_window(timeframe: str, sensitivity: str | None) -> int:
    """تبدیل انتخاب حساسیت پیوت کاربر به پنجره دقیق پیوت در تایم‌فریم جاری."""
    lo, hi = TIMEFRAME_MATRIX[timeframe]["pivot_window"]
    mid = int(round((lo + hi) / 2.0))
    if not sensitivity:
        return mid
    if sensitivity.startswith("کم"):
        return hi
    if sensitivity.startswith("زیاد"):
        return lo
    return mid


@dataclass
class MarketData:
    ok: bool
    symbol: str
    timeframe: str
    df: pd.DataFrame = field(default_factory=pd.DataFrame)
    data_source: str = "NONE"
    candles_analyzed: int = 0
    data_sufficient: bool = False
    reason: str = ""
    sources_attempted: list[str] = field(default_factory=list)


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df.columns = [str(c).title() for c in df.columns]
    required = ["Open", "High", "Low", "Close"]
    if not all(c in df.columns for c in required):
        return pd.DataFrame()
    if "Volume" not in df.columns:
        df["Volume"] = np.nan
    df = df[required + ["Volume"]].copy()
    for col in required + ["Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=required)
    df = df[(df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)]
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _symbol_candidates(display_symbol: str) -> list[str]:
    """برای نمادهایی مثل MATIC که به POL مهاجرت کرده‌اند، جایگزین معتبر امتحان می‌شود."""
    if display_symbol == "MATIC":
        return ["MATIC", "POL"]
    return [display_symbol]


def _fetch_yahoo(yf_symbol: str, interval: str, period: str, resample: str | None) -> pd.DataFrame:
    if yf is None:
        return pd.DataFrame()
    try:
        raw = yf.download(
            yf_symbol,
            interval=interval,
            period=period,
            progress=False,
            auto_adjust=False,
            threads=False,
        )
        df = _clean_ohlcv(raw)
        if df.empty:
            return pd.DataFrame()
        if resample:
            df = (
                df.resample(resample)
                .agg(
                    {
                        "Open": "first",
                        "High": "max",
                        "Low": "min",
                        "Close": "last",
                        "Volume": "sum",
                    }
                )
                .dropna(subset=["Open", "High", "Low", "Close"])
            )
        return df
    except Exception:
        return pd.DataFrame()


def _fetch_gateio(display_symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """
    Gate.io Public API v4:
    GET https://api.gateio.ws/api/v4/spot/candlesticks
    خروجی هر کندل: [ts_s, quote_vol, close, high, low, open, base_vol]
    """
    req_limit = min(max(int(limit), 100), 1000)
    for sym in _symbol_candidates(display_symbol):
        pair = f"{sym}_USDT"
        try:
            resp = requests.get(
                "https://api.gateio.ws/api/v4/spot/candlesticks",
                params={"currency_pair": pair, "interval": interval, "limit": req_limit},
                headers=_REQUEST_HEADERS,
                timeout=12,
            )
            if resp.status_code != 200:
                continue
            raw = resp.json()
            if not isinstance(raw, list) or not raw:
                continue
            rows = []
            for item in raw:
                if len(item) < 6:
                    continue
                ts = int(float(item[0]))
                close_p = float(item[2])
                high_p = float(item[3])
                low_p = float(item[4])
                open_p = float(item[5])
                vol = float(item[6]) if len(item) > 6 else float(item[1])
                rows.append((ts, open_p, high_p, low_p, close_p, vol))
            if not rows:
                continue
            df = pd.DataFrame(rows, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
            df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True)
            df = df.set_index("ts")
            cleaned = _clean_ohlcv(df)
            if not cleaned.empty:
                return cleaned
        except Exception:
            continue
    return pd.DataFrame()


def _fetch_kucoin(display_symbol: str, kucoin_type: str, target_candles: int, step_sec: int) -> pd.DataFrame:
    """
    KuCoin Public Spot API v1:
    GET https://api.kucoin.com/api/v1/market/candles
    خروجی هر کندل: [time_s, open, close, high, low, volume, turnover]
    """
    now_ts = int(time.time())
    start_ts = now_ts - min(target_candles + 20, 1450) * step_sec
    for sym in _symbol_candidates(display_symbol):
        pair = f"{sym}-USDT"
        try:
            resp = requests.get(
                "https://api.kucoin.com/api/v1/market/candles",
                params={
                    "symbol": pair,
                    "type": kucoin_type,
                    "startAt": start_ts,
                    "endAt": now_ts,
                },
                headers=_REQUEST_HEADERS,
                timeout=12,
            )
            if resp.status_code != 200:
                continue
            payload = resp.json()
            if payload.get("code") != "200000" or not payload.get("data"):
                continue
            rows = []
            for item in payload["data"]:
                if len(item) < 6:
                    continue
                rows.append(
                    (
                        int(float(item[0])),
                        float(item[1]),
                        float(item[3]),
                        float(item[4]),
                        float(item[2]),
                        float(item[5]),
                    )
                )
            if not rows:
                continue
            df = pd.DataFrame(rows, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
            df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True)
            df = df.set_index("ts")
            cleaned = _clean_ohlcv(df)
            if not cleaned.empty:
                return cleaned
        except Exception:
            continue
    return pd.DataFrame()


def _fetch_okx(display_symbol: str, bar: str, target_candles: int) -> pd.DataFrame:
    """
    OKX Public API v5:
    GET https://openapi.okx.com/api/v5/market/candles
    خروجی هر کندل: [ts_ms, open, high, low, close, vol, volCcy, confirm]
    """
    for sym in _symbol_candidates(display_symbol):
        inst_id = f"{sym}-USDT"
        all_rows = []
        after_ts: str | None = None
        pages = 2 if target_candles > 300 else 1
        try:
            for _ in range(pages):
                params: dict[str, str] = {"instId": inst_id, "bar": bar, "limit": "300"}
                if after_ts:
                    params["after"] = after_ts
                resp = requests.get(
                    "https://openapi.okx.com/api/v5/market/candles",
                    params=params,
                    headers=_REQUEST_HEADERS,
                    timeout=12,
                )
                if resp.status_code != 200:
                    break
                payload = resp.json()
                data = payload.get("data") or []
                if payload.get("code") != "0" or not data:
                    break
                for item in data:
                    if len(item) < 6:
                        continue
                    all_rows.append(
                        (
                            int(float(item[0])),
                            float(item[1]),
                            float(item[2]),
                            float(item[3]),
                            float(item[4]),
                            float(item[5]),
                        )
                    )
                after_ts = str(data[-1][0])
                if len(all_rows) >= target_candles:
                    break
            if not all_rows:
                continue
            df = pd.DataFrame(all_rows, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
            df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
            df = df.set_index("ts")
            cleaned = _clean_ohlcv(df)
            if not cleaned.empty:
                return cleaned
        except Exception:
            continue
    return pd.DataFrame()


def _fetch_coingecko(coin_id: str, days: int) -> pd.DataFrame:
    """پشتیبان نهایی: CoinGecko Public OHLC."""
    try:
        url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/ohlc"
        resp = requests.get(
            url,
            params={"vs_currency": "usd", "days": days},
            headers=_REQUEST_HEADERS,
            timeout=15,
        )
        if resp.status_code != 200:
            return pd.DataFrame()
        raw = resp.json()
        if not isinstance(raw, list) or not raw:
            return pd.DataFrame()
        df = pd.DataFrame(raw, columns=["ts", "Open", "High", "Low", "Close"])
        df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        df = df.set_index("ts")
        df["Volume"] = np.nan
        return _clean_ohlcv(df)
    except Exception:
        return pd.DataFrame()


def load_market_data(display_symbol: str, timeframe: str) -> MarketData:
    """داده OHLCV را با Failover خودکار از میان ۵ منبع معتبر (بدون بایننس) بارگذاری می‌کند."""
    if display_symbol not in CRYPTO_UNIVERSE:
        return MarketData(False, display_symbol, timeframe, reason="رمزارز پشتیبانی نمی‌شود.")
    if timeframe not in TIMEFRAME_MATRIX:
        return MarketData(False, display_symbol, timeframe, reason="تایم‌فریم پشتیبانی نمی‌شود.")

    yf_symbol, coin_id = CRYPTO_UNIVERSE[display_symbol]
    cfg = TIMEFRAME_MATRIX[timeframe]
    min_candles = cfg["min_candles"]
    target = cfg["target_candles"]

    cg_days = 90 if timeframe in ("15m", "1h", "4h") else 365
    providers = [
        ("YAHOO_FINANCE", lambda: _fetch_yahoo(yf_symbol, cfg["yf_interval"], cfg["period"], cfg["resample"])),
        ("GATE_IO", lambda: _fetch_gateio(display_symbol, cfg["gate_interval"], target)),
        ("KUCOIN", lambda: _fetch_kucoin(display_symbol, cfg["kucoin_type"], target, cfg["seconds"])),
        ("OKX", lambda: _fetch_okx(display_symbol, cfg["okx_bar"], target)),
        ("COINGECKO", lambda: _fetch_coingecko(coin_id, cg_days)),
    ]

    best_df = pd.DataFrame()
    best_source = "NONE"
    best_has_vol = False
    attempted: list[str] = []

    for src_name, fetcher in providers:
        attempted.append(src_name)
        candidate = fetcher()
        if candidate.empty:
            continue

        has_vol = bool("Volume" in candidate.columns and candidate["Volume"].notna().sum() >= 10)
        cand_len = len(candidate)

        if cand_len >= min_candles and has_vol:
            best_df = candidate
            best_source = src_name
            best_has_vol = True
            break

        is_better = (
            best_df.empty
            or (has_vol and not best_has_vol and cand_len >= min_candles * 0.7)
            or (has_vol == best_has_vol and cand_len > len(best_df))
        )
        if is_better:
            best_df = candidate
            best_source = src_name
            best_has_vol = has_vol

    if best_df.empty:
        return MarketData(
            ok=False,
            symbol=display_symbol,
            timeframe=timeframe,
            df=pd.DataFrame(),
            data_source="NONE",
            candles_analyzed=0,
            data_sufficient=False,
            reason="اطلاعات معتبر برای این بخش موجود نیست و اصلاح انجام نشد.",
            sources_attempted=attempted,
        )

    if len(best_df) > target:
        best_df = best_df.iloc[-target:]

    candles = len(best_df)
    sufficient = candles >= min_candles

    reason = ""
    if not sufficient:
        reason = (
            f"تعداد کندل دریافتی ({candles}) کمتر از حداقل لازم ({min_candles}) است؛ "
            "نتایج با احتیاط بیشتری تفسیر شوند."
        )

    return MarketData(
        ok=True,
        symbol=display_symbol,
        timeframe=timeframe,
        df=best_df,
        data_source=best_source,
        candles_analyzed=candles,
        data_sufficient=sufficient,
        reason=reason,
        sources_attempted=attempted,
    )