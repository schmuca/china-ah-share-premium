"""
01_fetch_data.py
================
Fetch and cache daily market, FX, sovereign yield, metadata, and historical cash
dividend data (2015-01-01 to 2026-12-15) for 20 dual-listed China A-H share pairs.

Critical methodological rules:
1. Uses yfinance with auto_adjust=False and split-adjusted Close (NEVER Adj Close)
   to prevent asymmetric HKD/CNY dividend back-adjustment from distorting historical
   A-H price ratios.
2. Inner-joins trading dates per pair (A-share, H-share, CNYHKD=X) so mainland and
   Hong Kong public holiday mismatches do not create artificial spread spikes.
3. Fetches current ticker metadata (trailing dividend yield, market cap) AND full
   historical cash dividends (from 2014-01-01 so trailing 12M dividend yield is
   available starting 2015-01-01 without look-ahead bias).
4. Fetches daily US 10Y yield from FRED (DGS10, 60s timeout + 2 retries), with
   user-approved fallback to Eastmoney RPTA_WEB_TREASURYYIELD (EMG00001310) if
   FRED times out, and daily China 10Y CGB yield from ChinaBond benchmark via
   Eastmoney (RPTA_WEB_TREASURYYIELD / EMM00166466). Exact sources are logged
   loudly to stdout and saved in data/raw/data_sources.csv.
5. Reuses cached A-share, H-share, and FX CSVs in data/raw/ if already present.
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
START_DATE = "2015-01-01"
END_DATE = "2026-12-15"
YF_END_DATE = "2026-12-16"  # yfinance `end` is exclusive
DIVIDEND_START_DATE = "2014-01-01"  # 1-year lookback buffer for 2015 TTM yield

FX_TICKER = "CNYHKD=X"
FRED_US10Y_URL = (
    f"https://fred.stlouisfed.org/graph/fredgraph.csv"
    f"?id=DGS10&cosd={START_DATE}&coed={END_DATE}"
)
FRED_TIMEOUT_SEC = 60
FRED_MAX_RETRIES = 2  # initial attempt + 2 retries = 3 total attempts

EASTMONEY_YIELD_URL = "https://datacenter-web.eastmoney.com/api/data/get"
EASTMONEY_TOKEN = "894050c76af8597a853f5b408b759f5d"
EASTMONEY_TIMEOUT_SEC = 60

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/csv, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}

TICKER_INFO_SLEEP_SEC = 0.5

# (Company, slug, Sector Group, A-share ticker, H-share ticker)
UNIVERSE: list[tuple[str, str, str, str, str]] = [
    # Financials (6)
    ("ICBC", "icbc", "Financials", "601398.SS", "1398.HK"),
    ("CCB", "ccb", "Financials", "601939.SS", "0939.HK"),
    ("BOC", "boc", "Financials", "601988.SS", "3988.HK"),
    ("CMB", "cmb", "Financials", "600036.SS", "3968.HK"),
    ("Ping An", "ping_an", "Financials", "601318.SS", "2318.HK"),
    ("CITIC Sec", "citic_sec", "Financials", "600030.SS", "6030.HK"),
    # Energy / Industrials (7)
    ("PetroChina", "petrochina", "Energy/Industrials", "601857.SS", "0857.HK"),
    ("Sinopec", "sinopec", "Energy/Industrials", "600028.SS", "0386.HK"),
    ("Shenhua", "shenhua", "Energy/Industrials", "601088.SS", "1088.HK"),
    ("Zijin", "zijin", "Energy/Industrials", "601899.SS", "2899.HK"),
    ("CRRC", "crrc", "Energy/Industrials", "601766.SS", "1766.HK"),
    ("Conch Cement", "conch_cement", "Energy/Industrials", "600585.SS", "0914.HK"),
    ("Air China", "air_china", "Energy/Industrials", "601111.SS", "0753.HK"),
    # Tech / Auto / Consumer (7)
    ("BYD", "byd", "Tech/Auto/Consumer", "002594.SZ", "1211.HK"),
    ("Great Wall", "great_wall", "Tech/Auto/Consumer", "601633.SS", "2333.HK"),
    ("SMIC", "smic", "Tech/Auto/Consumer", "688981.SS", "0981.HK"),
    ("ZTE", "zte", "Tech/Auto/Consumer", "000063.SZ", "0763.HK"),
    ("WuXi AppTec", "wuxi_apptec", "Tech/Auto/Consumer", "603259.SS", "2359.HK"),
    ("Haier", "haier", "Tech/Auto/Consumer", "600690.SS", "6690.HK"),
    ("Tsingtao", "tsingtao", "Tech/Auto/Consumer", "600600.SS", "0168.HK"),
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
PAIRS_ALIGNED_DIR = DATA_RAW_DIR / "pairs_aligned"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def normalize_date_index(df: pd.DataFrame) -> pd.DataFrame:
    """Convert index to timezone-naive normalized date (YYYY-MM-DD) and filter range."""
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    df.index.name = "Date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.loc[(df.index >= START_DATE) & (df.index <= END_DATE)]
    return df


def extract_field_matrix(
    raw_df: pd.DataFrame, field: str, tickers: list[str]
) -> pd.DataFrame:
    """Extract a single OHLCV field (e.g., Close or Volume) from yf.download output."""
    if raw_df is None or raw_df.empty:
        raise RuntimeError(f"yfinance returned an empty DataFrame for tickers: {tickers}")

    if isinstance(raw_df.columns, pd.MultiIndex):
        level0 = list(raw_df.columns.get_level_values(0).unique())
        if field not in level0:
            raise KeyError(
                f"Expected field '{field}' in yfinance columns, got level-0: {level0}"
            )
        mat = raw_df[field].copy()
    else:
        if field not in raw_df.columns:
            raise KeyError(
                f"Expected field '{field}' in yfinance columns, got: {list(raw_df.columns)}"
            )
        if len(tickers) != 1:
            raise RuntimeError(
                f"Expected MultiIndex columns for {len(tickers)} tickers, got flat columns."
            )
        mat = raw_df[[field]].copy()
        mat.columns = tickers

    missing_cols = [t for t in tickers if t not in mat.columns]
    if missing_cols:
        raise RuntimeError(
            f"Missing tickers in yfinance '{field}' download: {missing_cols}"
        )

    mat = mat[tickers]
    mat = normalize_date_index(mat)

    empty_tickers = [t for t in tickers if mat[t].dropna().empty]
    if empty_tickers:
        raise RuntimeError(
            f"Empty price series (all NaN) for tickers in '{field}': {empty_tickers}"
        )

    return mat


def load_or_fetch_equities(
    tickers: list[str], label: str, close_path: Path, vol_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cached equity CSVs if present; otherwise download via yfinance (auto_adjust=False)."""
    if close_path.exists() and vol_path.exists():
        print(f"[1/6] Loading cached {label} from {close_path.name} & {vol_path.name}...")
        close_df = normalize_date_index(pd.read_csv(close_path, index_col="Date", parse_dates=True))
        vol_df = normalize_date_index(pd.read_csv(vol_path, index_col="Date", parse_dates=True))
        missing_cols = [t for t in tickers if t not in close_df.columns]
        if missing_cols:
            raise RuntimeError(f"Cached {close_path.name} missing tickers: {missing_cols}")
        empty_tickers = [t for t in tickers if close_df[t].dropna().empty]
        if empty_tickers:
            raise RuntimeError(f"Cached {close_path.name} has empty series for: {empty_tickers}")
        print(
            f"      -> {label} (cached): {close_df.shape[0]} trading dates "
            f"({close_df.index.min().strftime('%Y-%m-%d')} to {close_df.index.max().strftime('%Y-%m-%d')})"
        )
        return close_df[tickers], vol_df[tickers]

    print(f"[1/6] Downloading {label} ({len(tickers)} tickers) via yfinance (auto_adjust=False, threads=False)...")
    raw = yf.download(
        tickers=tickers,
        start=START_DATE,
        end=YF_END_DATE,
        auto_adjust=False,
        actions=False,
        progress=False,
        threads=False,
    )
    close_df = extract_field_matrix(raw, "Close", tickers)
    vol_df = extract_field_matrix(raw, "Volume", tickers)
    close_df.to_csv(close_path)
    vol_df.to_csv(vol_path)
    print(
        f"      -> {label}: {close_df.shape[0]} trading dates "
        f"({close_df.index.min().strftime('%Y-%m-%d')} to {close_df.index.max().strftime('%Y-%m-%d')})"
    )
    return close_df, vol_df


def load_or_fetch_fx_cnyhkd(fx_path: Path) -> pd.DataFrame:
    """Load cached CNYHKD=X CSV if present; otherwise download via yfinance."""
    if fx_path.exists():
        print(f"[2/6] Loading cached FX {FX_TICKER} from {fx_path.name}...")
        fx_df = normalize_date_index(pd.read_csv(fx_path, index_col="Date", parse_dates=True))
        if "Close" not in fx_df.columns or fx_df["Close"].dropna().empty:
            raise RuntimeError(f"Cached {fx_path.name} missing valid 'Close' data.")
        print(
            f"      -> {FX_TICKER} (cached): {fx_df['Close'].notna().sum()} valid days "
            f"({fx_df.index.min().strftime('%Y-%m-%d')} to {fx_df.index.max().strftime('%Y-%m-%d')})"
        )
        return fx_df

    print(f"[2/6] Downloading FX {FX_TICKER} via yfinance (auto_adjust=False, threads=False)...")
    raw = yf.download(
        tickers=[FX_TICKER],
        start=START_DATE,
        end=YF_END_DATE,
        auto_adjust=False,
        actions=False,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned empty data for FX ticker {FX_TICKER}")

    if isinstance(raw.columns, pd.MultiIndex):
        fx_df = raw.xs(FX_TICKER, axis=1, level=1).copy()
    else:
        fx_df = raw.copy()

    fx_df = normalize_date_index(fx_df)
    if "Close" not in fx_df.columns or fx_df["Close"].dropna().empty:
        raise RuntimeError(f"FX ticker {FX_TICKER} missing valid 'Close' data.")

    fx_df.to_csv(fx_path)
    print(
        f"      -> {FX_TICKER}: {fx_df['Close'].notna().sum()} valid days "
        f"({fx_df.index.min().strftime('%Y-%m-%d')} to {fx_df.index.max().strftime('%Y-%m-%d')})"
    )
    return fx_df


def try_fetch_fred_us_10y() -> tuple[pd.DataFrame | None, str | None]:
    """
    Attempt to download daily US 10Y Treasury Yield (DGS10) from FRED CSV endpoint
    with a 60s timeout, browser User-Agent header, and 2 retries.
    Returns (df, None) on success or (None, error_message) on timeout/network failure.
    """
    total_attempts = 1 + FRED_MAX_RETRIES
    print(
        f"[3/6] Downloading US 10Y Yield (FRED DGS10, timeout={FRED_TIMEOUT_SEC}s, "
        f"up to {total_attempts} attempts)..."
    )
    last_err: str = ""
    for attempt in range(1, total_attempts + 1):
        try:
            print(f"      FRED attempt {attempt}/{total_attempts}...")
            resp = requests.get(
                FRED_US10Y_URL, headers=BROWSER_HEADERS, timeout=FRED_TIMEOUT_SEC
            )
            resp.raise_for_status()

            raw_csv_path = DATA_RAW_DIR / "us_10y_fred_dgs10.csv"
            raw_csv_path.write_text(resp.text, encoding="utf-8")

            df = pd.read_csv(io.StringIO(resp.text))
            if df.shape[1] < 2:
                raise RuntimeError(
                    f"Unexpected FRED CSV format for DGS10: columns={list(df.columns)}"
                )

            date_col, val_col = df.columns[0], df.columns[1]
            df["Date"] = pd.to_datetime(df[date_col]).dt.normalize()
            df["US_10Y_Yield"] = pd.to_numeric(df[val_col], errors="coerce")
            df = df[["Date", "US_10Y_Yield"]].sort_values("Date").reset_index(drop=True)
            df = df[(df["Date"] >= START_DATE) & (df["Date"] <= END_DATE)]

            valid = df["US_10Y_Yield"].dropna()
            if valid.empty:
                raise RuntimeError("FRED DGS10 returned zero valid numeric yield observations.")

            print(
                f"      -> SUCCESS [FRED DGS10]: {len(valid)} valid obs, "
                f"{df['US_10Y_Yield'].isna().sum()} missing/holiday obs "
                f"({df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')})"
            )
            return df, None
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            print(f"      FRED attempt {attempt}/{total_attempts} failed ({last_err})")
            if attempt < total_attempts:
                time.sleep(2.0)

    return None, last_err


def fetch_eastmoney_sovereign_yields() -> pd.DataFrame:
    """
    Download daily China 10Y CGB yield (ChinaBond benchmark, field EMM00166466)
    and US 10Y Treasury yield (field EMG00001310) from Eastmoney datacenter
    RPTA_WEB_TREASURYYIELD with pagination.
    """
    print(
        "[4/6] Downloading China 10Y CGB Yield (Source: ChinaBond benchmark via "
        "Eastmoney RPTA_WEB_TREASURYYIELD, field EMM00166466)..."
    )
    all_rows: list[dict] = []
    page = 1
    total_pages: int | None = None
    reached_start = False

    while True:
        params = {
            "type": "RPTA_WEB_TREASURYYIELD",
            "sty": "ALL",
            "st": "SOLAR_DATE",
            "sr": "-1",
            "p": str(page),
            "ps": "500",
            "token": EASTMONEY_TOKEN,
        }
        resp = requests.get(
            EASTMONEY_YIELD_URL,
            params=params,
            headers=BROWSER_HEADERS,
            timeout=EASTMONEY_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        payload = resp.json()

        if not payload.get("success") or not payload.get("result"):
            raise RuntimeError(
                f"Eastmoney API returned unsuccessful payload on page {page}: "
                f"{str(payload)[:300]}"
            )

        result = payload["result"]
        if total_pages is None:
            total_pages = int(result.get("pages", 1))

        rows = result.get("data") or []
        if not rows:
            raise RuntimeError(f"Eastmoney API returned empty data array on page {page}.")

        all_rows.extend(rows)
        page_dates = [str(r.get("SOLAR_DATE", ""))[:10] for r in rows if r.get("SOLAR_DATE")]
        if not page_dates:
            raise RuntimeError(f"Eastmoney rows missing SOLAR_DATE on page {page}.")

        min_page_date = min(page_dates)
        max_page_date = max(page_dates)
        print(
            f"      page {page}/{total_pages}: {len(rows)} rows "
            f"({min_page_date} to {max_page_date})"
        )

        if min_page_date <= START_DATE:
            reached_start = True
            break
        if page >= total_pages:
            break

        page += 1
        time.sleep(0.2)

    df = pd.DataFrame(all_rows)
    required_cols = ["SOLAR_DATE", "EMM00166466"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"Eastmoney response missing required columns {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    df["Date"] = pd.to_datetime(df["SOLAR_DATE"]).dt.normalize()
    df["CN_10Y_Yield"] = pd.to_numeric(df["EMM00166466"], errors="coerce")

    keep_map = {
        "EMM00588704": "CN_2Y_Yield",
        "EMM00166462": "CN_5Y_Yield",
        "EMM00166469": "CN_30Y_Yield",
        "EMG00001310": "US_10Y_Yield_EM",
    }
    cols_out = ["Date", "CN_10Y_Yield"]
    for src_col, dst_col in keep_map.items():
        if src_col in df.columns:
            df[dst_col] = pd.to_numeric(df[src_col], errors="coerce")
            cols_out.append(dst_col)

    df = (
        df[cols_out]
        .drop_duplicates(subset=["Date"], keep="first")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    df = df[(df["Date"] >= START_DATE) & (df["Date"] <= END_DATE)].reset_index(drop=True)

    valid = df.dropna(subset=["CN_10Y_Yield"])
    if valid.empty:
        raise RuntimeError("Eastmoney CN 10Y yield series has zero valid values in range.")

    if not reached_start:
        print(
            f"      WARNING: Pagination ended at {df['Date'].min().strftime('%Y-%m-%d')} "
            f"before reaching {START_DATE}."
        )

    latest_row = valid.iloc[-1]
    print(
        f"      -> ChinaBond / Eastmoney CN 10Y: {len(valid)} valid obs "
        f"({valid['Date'].min().strftime('%Y-%m-%d')} to {latest_row['Date'].strftime('%Y-%m-%d')}), "
        f"latest = {latest_row['CN_10Y_Yield']:.4f}%"
    )

    df.to_csv(DATA_RAW_DIR / "cn_10y_chinabond_eastmoney_emm00166466.csv", index=False)
    return df


def fetch_metadata_and_dividends(
    universe_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pull current ticker metadata (.info) and historical cash dividends (.dividends)
    for all 40 tickers with a 0.5-second sleep between calls.
    """
    print(
        f"[5/6] Fetching metadata & historical dividends for 40 tickers "
        f"(sleep={TICKER_INFO_SLEEP_SEC}s between calls)..."
    )
    meta_records: list[dict] = []
    div_records: list[dict] = []

    ticker_list: list[tuple[str, str, str, str]] = []
    for _, row in universe_df.iterrows():
        ticker_list.append((row["Company"], row["Sector_Group"], "A", row["A_Ticker"]))
        ticker_list.append((row["Company"], row["Sector_Group"], "H", row["H_Ticker"]))

    total = len(ticker_list)
    for idx, (company, sector_group, share_class, symbol) in enumerate(ticker_list, start=1):
        tk = yf.Ticker(symbol)
        info = tk.info or {}
        if not info:
            raise RuntimeError(f"yf.Ticker('{symbol}').info returned empty dict.")

        currency = info.get("currency")
        meta_records.append(
            {
                "Company": company,
                "Sector_Group": sector_group,
                "Share_Class": share_class,
                "Ticker": symbol,
                "Short_Name": info.get("shortName"),
                "Long_Name": info.get("longName"),
                "Exchange": info.get("exchange"),
                "Currency": currency,
                "Market_Cap": info.get("marketCap"),
                "Shares_Outstanding": info.get("sharesOutstanding"),
                "Trailing_Annual_Div_Yield": info.get("trailingAnnualDividendYield"),
                "Trailing_Annual_Div_Rate": info.get("trailingAnnualDividendRate"),
                "Dividend_Yield_Yahoo": info.get("dividendYield"),
                "Dividend_Rate_Yahoo": info.get("dividendRate"),
                "Trailing_PE": info.get("trailingPE"),
                "Price_To_Book": info.get("priceToBook"),
                "Quote_Price": info.get("currentPrice") or info.get("regularMarketPrice"),
            }
        )

        divs = tk.dividends
        if divs is not None and len(divs) > 0:
            div_idx = pd.to_datetime(divs.index)
            if getattr(div_idx, "tz", None) is not None:
                div_idx = div_idx.tz_localize(None)
            div_ser = pd.Series(divs.values, index=div_idx.normalize())
            div_ser = div_ser.loc[
                (div_ser.index >= DIVIDEND_START_DATE) & (div_ser.index <= END_DATE)
            ]
            for dt, amt in div_ser.items():
                div_records.append(
                    {
                        "Date": dt.strftime("%Y-%m-%d"),
                        "Ticker": symbol,
                        "Company": company,
                        "Share_Class": share_class,
                        "Sector_Group": sector_group,
                        "Currency": currency,
                        "Dividend": float(amt),
                    }
                )

        if idx % 10 == 0 or idx == total:
            print(f"      progress: {idx}/{total} tickers processed")

        if idx < total:
            time.sleep(TICKER_INFO_SLEEP_SEC)

    meta_df = pd.DataFrame(meta_records)
    div_df = pd.DataFrame(div_records)
    if not div_df.empty:
        div_df = div_df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    meta_df.to_csv(DATA_RAW_DIR / "ticker_metadata.csv", index=False)
    div_df.to_csv(DATA_RAW_DIR / "dividends_history.csv", index=False)
    print(
        f"      -> Saved ticker_metadata.csv ({len(meta_df)} rows) and "
        f"dividends_history.csv ({len(div_df)} dividend events since {DIVIDEND_START_DATE})"
    )
    return meta_df, div_df


def align_pairs_and_report(
    universe_df: pd.DataFrame,
    a_close: pd.DataFrame,
    h_close: pd.DataFrame,
    a_vol: pd.DataFrame,
    h_vol: pd.DataFrame,
    fx_df: pd.DataFrame,
    us10y_df: pd.DataFrame,
    us10y_source_label: str,
    us10y_filename: str,
    cn10y_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    div_df: pd.DataFrame,
) -> None:
    """Inner-join trading dates per pair, save aligned CSVs, and print full QA report."""
    print("[6/6] Inner-joining A-H pairs with CNYHKD=X and computing data-quality report...")
    PAIRS_ALIGNED_DIR.mkdir(parents=True, exist_ok=True)

    fx_close = fx_df["Close"].dropna()
    summary_rows: list[dict] = []
    anomalies: list[str] = []

    for _, row in universe_df.iterrows():
        company = row["Company"]
        slug = row["Slug"]
        sector = row["Sector_Group"]
        a_tkr = row["A_Ticker"]
        h_tkr = row["H_Ticker"]

        a_ser = a_close[a_tkr].dropna()
        h_ser = h_close[h_tkr].dropna()
        a_v = a_vol[a_tkr]
        h_v = h_vol[h_tkr]

        if (a_ser <= 0).any():
            anomalies.append(
                f"NON-POSITIVE PRICE: {company} ({a_tkr}) has {(a_ser <= 0).sum()} Close <= 0"
            )
        if (h_ser <= 0).any():
            anomalies.append(
                f"NON-POSITIVE PRICE: {company} ({h_tkr}) has {(h_ser <= 0).sum()} Close <= 0"
            )

        ah_idx = a_ser.index.intersection(h_ser.index)
        if ah_idx.empty:
            raise RuntimeError(f"Zero overlapping trading dates for {company} ({a_tkr} / {h_tkr})")

        span_start, span_end = ah_idx.min(), ah_idx.max()
        a_in_span = a_ser.index[(a_ser.index >= span_start) & (a_ser.index <= span_end)]
        h_in_span = h_ser.index[(h_ser.index >= span_start) & (h_ser.index <= span_end)]
        dropped_holiday = len(a_in_span.symmetric_difference(h_in_span))

        aligned_idx = ah_idx.intersection(fx_close.index)
        missing_fx = len(ah_idx.difference(fx_close.index))

        pair_df = pd.DataFrame(
            {
                "Close_A": a_ser.loc[aligned_idx],
                "Close_H": h_ser.loc[aligned_idx],
                "Volume_A": a_v.reindex(aligned_idx),
                "Volume_H": h_v.reindex(aligned_idx),
                "CNYHKD": fx_close.loc[aligned_idx],
            },
            index=aligned_idx,
        )
        pair_df.index.name = "Date"
        pair_df["AH_Premium_Pct"] = (
            (pair_df["Close_A"] * pair_df["CNYHKD"]) / pair_df["Close_H"] - 1.0
        ) * 100.0

        pair_df.to_csv(PAIRS_ALIGNED_DIR / f"{slug}.csv")

        prem = pair_df["AH_Premium_Pct"]
        summary_rows.append(
            {
                "Company": company,
                "Sector": sector,
                "Start": aligned_idx.min().strftime("%Y-%m-%d"),
                "End": aligned_idx.max().strftime("%Y-%m-%d"),
                "Raw_A": len(a_ser),
                "Raw_H": len(h_ser),
                "Aligned": len(aligned_idx),
                "HolidayDrop": dropped_holiday,
                "MissFX": missing_fx,
                "Min%": round(float(prem.min()), 2),
                "Med%": round(float(prem.median()), 2),
                "Mean%": round(float(prem.mean()), 2),
                "Max%": round(float(prem.max()), 2),
            }
        )

        extreme_low = prem[prem < -50.0]
        extreme_high = prem[prem > 300.0]
        if not extreme_low.empty:
            anomalies.append(
                f"EXTREME LOW PREMIUM (< -50%): {company} has {len(extreme_low)} days "
                f"(min={extreme_low.min():.2f}% on {extreme_low.idxmin().strftime('%Y-%m-%d')})"
            )
        if not extreme_high.empty:
            anomalies.append(
                f"EXTREME HIGH PREMIUM (> 300%): {company} has {len(extreme_high)} days "
                f"(max={extreme_high.max():.2f}% on {extreme_high.idxmax().strftime('%Y-%m-%d')})"
            )

        prem_diff = prem.diff().abs()
        big_jumps = prem_diff[prem_diff > 15.0]
        for dt, jump in big_jumps.items():
            pos = prem.index.get_loc(dt)
            prev_dt = prem.index[pos - 1].strftime("%Y-%m-%d")
            prev_val = prem.iloc[pos - 1]
            curr_val = prem.iloc[pos]
            anomalies.append(
                f"LARGE DAILY PREMIUM JUMP (>15pp): {company} on {dt.strftime('%Y-%m-%d')} "
                f"(from {prev_val:.2f}% on {prev_dt} to {curr_val:.2f}%, |Δ|={jump:.2f}pp)"
            )

    summary_df = pd.DataFrame(summary_rows)

    fx_outliers = fx_close[(fx_close < 0.95) | (fx_close > 1.40)]
    if not fx_outliers.empty:
        for dt, val in fx_outliers.items():
            anomalies.append(
                f"FX OUTLIER ({FX_TICKER} outside [0.95, 1.40]): {dt.strftime('%Y-%m-%d')} = {val:.4f}"
            )

    missing_mcap = meta_df[meta_df["Market_Cap"].isna()]["Ticker"].tolist()
    missing_trail_dy = meta_df[meta_df["Trailing_Annual_Div_Yield"].isna()]["Ticker"].tolist()
    missing_yf_dy = meta_df[meta_df["Dividend_Yield_Yahoo"].isna()]["Ticker"].tolist()
    if missing_mcap:
        anomalies.append(f"MISSING METADATA (Market_Cap): {missing_mcap}")
    if missing_trail_dy:
        anomalies.append(f"MISSING METADATA (Trailing_Annual_Div_Yield): {missing_trail_dy}")
    if missing_yf_dy:
        anomalies.append(f"MISSING METADATA (Dividend_Yield_Yahoo): {missing_yf_dy}")

    tickers_with_divs = set(div_df["Ticker"].unique()) if not div_df.empty else set()
    all_tickers = set(meta_df["Ticker"].unique())
    no_div_tickers = sorted(all_tickers - tickers_with_divs)
    if no_div_tickers:
        anomalies.append(
            f"ZERO HISTORICAL DIVIDENDS ({DIVIDEND_START_DATE}..{END_DATE}): {no_div_tickers}"
        )

    cn_valid = cn10y_df.dropna(subset=["CN_10Y_Yield"])
    cn_latest_dt = cn_valid["Date"].iloc[-1]
    cn_latest_val = float(cn_valid["CN_10Y_Yield"].iloc[-1])
    if not (1.40 <= cn_latest_val <= 1.65):
        anomalies.append(
            f"CN 10Y LATEST YIELD CHECK: Latest value {cn_latest_val:.4f}% on "
            f"{cn_latest_dt.strftime('%Y-%m-%d')} outside expected ~1.51%-1.52% range."
        )

    # Save auditable data-source citation log
    sources_df = pd.DataFrame(
        [
            {
                "Dataset": "A-shares & H-shares Daily Close/Volume",
                "Source": "Yahoo Finance (yfinance, auto_adjust=False, split-adjusted Close)",
                "Files": "a_shares_close.csv, h_shares_close.csv, a_shares_volume.csv, h_shares_volume.csv",
            },
            {
                "Dataset": "CNY/HKD FX Rate",
                "Source": "Yahoo Finance (yfinance, CNYHKD=X, auto_adjust=False)",
                "Files": "fx_cnyhkd.csv",
            },
            {
                "Dataset": "US 10Y Treasury Yield",
                "Source": us10y_source_label,
                "Files": us10y_filename,
            },
            {
                "Dataset": "China 10Y Government Bond Yield",
                "Source": "ChinaBond benchmark via Eastmoney RPTA_WEB_TREASURYYIELD (EMM00166466)",
                "Files": "cn_10y_chinabond_eastmoney_emm00166466.csv",
            },
            {
                "Dataset": "Ticker Metadata & Historical Cash Dividends",
                "Source": "Yahoo Finance (yf.Ticker().info & yf.Ticker().dividends since 2014-01-01)",
                "Files": "ticker_metadata.csv, dividends_history.csv",
            },
        ]
    )
    sources_df.to_csv(DATA_RAW_DIR / "data_sources.csv", index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)
    pd.set_option("display.max_rows", 100)

    print("\n" + "=" * 120)
    print("DATA SOURCES RECORDED (ALSO SAVED TO data/raw/data_sources.csv)")
    print("=" * 120)
    print(sources_df.to_string(index=False))

    print("\n" + "=" * 120)
    print("DATA QUALITY SUMMARY — 20 DUAL-LISTED A-H PAIRS (INNER-JOINED, SPLIT-ADJUSTED CLOSE, auto_adjust=False)")
    print("=" * 120)
    print(summary_df.to_string(index=False))

    print("\n" + "=" * 120)
    print("FX & SOVEREIGN 10Y YIELD SERIES SUMMARY")
    print("=" * 120)
    us_valid = us10y_df.dropna(subset=["US_10Y_Yield"])
    macro_rows = [
        {
            "Series": "CNYHKD=X (Yahoo Finance)",
            "Start": fx_close.index.min().strftime("%Y-%m-%d"),
            "End": fx_close.index.max().strftime("%Y-%m-%d"),
            "Valid_Obs": int(len(fx_close)),
            "Missing_Obs": int(fx_df["Close"].isna().sum()),
            "Min": round(float(fx_close.min()), 4),
            "Median": round(float(fx_close.median()), 4),
            "Max": round(float(fx_close.max()), 4),
            "Latest": round(float(fx_close.iloc[-1]), 4),
        },
        {
            "Series": f"US 10Y ({us10y_source_label})",
            "Start": us_valid["Date"].min().strftime("%Y-%m-%d"),
            "End": us_valid["Date"].max().strftime("%Y-%m-%d"),
            "Valid_Obs": int(len(us_valid)),
            "Missing_Obs": int(us10y_df["US_10Y_Yield"].isna().sum()),
            "Min": round(float(us_valid["US_10Y_Yield"].min()), 4),
            "Median": round(float(us_valid["US_10Y_Yield"].median()), 4),
            "Max": round(float(us_valid["US_10Y_Yield"].max()), 4),
            "Latest": round(float(us_valid["US_10Y_Yield"].iloc[-1]), 4),
        },
        {
            "Series": "CN 10Y (ChinaBond/Eastmoney EMM00166466)",
            "Start": cn_valid["Date"].min().strftime("%Y-%m-%d"),
            "End": cn_valid["Date"].max().strftime("%Y-%m-%d"),
            "Valid_Obs": int(len(cn_valid)),
            "Missing_Obs": int(cn10y_df["CN_10Y_Yield"].isna().sum()),
            "Min": round(float(cn_valid["CN_10Y_Yield"].min()), 4),
            "Median": round(float(cn_valid["CN_10Y_Yield"].median()), 4),
            "Max": round(float(cn_valid["CN_10Y_Yield"].max()), 4),
            "Latest": round(cn_latest_val, 4),
        },
    ]
    print(pd.DataFrame(macro_rows).to_string(index=False))

    print("\nLatest 5 CN 10Y Yield Observations (ChinaBond / Eastmoney):")
    print(
        cn_valid[["Date", "CN_10Y_Yield"]]
        .tail(5)
        .assign(Date=lambda d: d["Date"].dt.strftime("%Y-%m-%d"))
        .to_string(index=False)
    )

    print("\nLatest 5 US 10Y Yield Observations (" + us10y_source_label + "):")
    print(
        us_valid[["Date", "US_10Y_Yield"]]
        .tail(5)
        .assign(Date=lambda d: d["Date"].dt.strftime("%Y-%m-%d"))
        .to_string(index=False)
    )

    print("\n" + "=" * 120)
    print("METADATA & HISTORICAL DIVIDENDS SUMMARY (40 TICKERS)")
    print("=" * 120)
    print(f"Tickers with valid Market_Cap                : {meta_df['Market_Cap'].notna().sum()} / {len(meta_df)}")
    print(f"Tickers with valid Trailing_Annual_Div_Yield : {meta_df['Trailing_Annual_Div_Yield'].notna().sum()} / {len(meta_df)}")
    print(f"Tickers with valid Dividend_Yield_Yahoo      : {meta_df['Dividend_Yield_Yahoo'].notna().sum()} / {len(meta_df)}")
    print(f"Tickers with >=1 dividend event (since 2014) : {len(tickers_with_divs)} / {len(meta_df)}")
    print(f"Total historical dividend events saved       : {len(div_df)}")

    print("\n" + "=" * 120)
    print(f"ANOMALY & FLAG REPORT ({len(anomalies)} items)")
    print("=" * 120)
    if not anomalies:
        print("None detected.")
    else:
        for i, msg in enumerate(anomalies, start=1):
            print(f"  {i:2d}. {msg}")

    print("\nAll raw datasets saved to:", DATA_RAW_DIR)


def main() -> None:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    universe_df = pd.DataFrame(
        UNIVERSE,
        columns=["Company", "Slug", "Sector_Group", "A_Ticker", "H_Ticker"],
    )
    universe_df.to_csv(DATA_RAW_DIR / "universe.csv", index=False)

    a_tickers = universe_df["A_Ticker"].tolist()
    h_tickers = universe_df["H_Ticker"].tolist()

    a_close, a_vol = load_or_fetch_equities(
        a_tickers,
        "A-shares",
        DATA_RAW_DIR / "a_shares_close.csv",
        DATA_RAW_DIR / "a_shares_volume.csv",
    )
    h_close, h_vol = load_or_fetch_equities(
        h_tickers,
        "H-shares",
        DATA_RAW_DIR / "h_shares_close.csv",
        DATA_RAW_DIR / "h_shares_volume.csv",
    )

    fx_df = load_or_fetch_fx_cnyhkd(DATA_RAW_DIR / "fx_cnyhkd.csv")

    fred_us10y_df, fred_err = try_fetch_fred_us_10y()
    cn10y_df = fetch_eastmoney_sovereign_yields()

    if fred_us10y_df is not None:
        us10y_df = fred_us10y_df
        us10y_source_label = "FRED DGS10"
        us10y_filename = "us_10y_fred_dgs10.csv"
    else:
        print("\n" + "!" * 120)
        print(
            f"[APPROVED FALLBACK TRIGGERED] FRED DGS10 failed after retries ({fred_err}).\n"
            "Using Eastmoney RPTA_WEB_TREASURYYIELD column EMG00001310 (US 10Y Treasury Yield)."
        )
        print("!" * 120 + "\n")
        if "US_10Y_Yield_EM" not in cn10y_df.columns or cn10y_df["US_10Y_Yield_EM"].dropna().empty:
            raise RuntimeError(
                "Approved fallback EMG00001310 (US_10Y_Yield_EM) is missing or empty in Eastmoney data!"
            )
        us10y_df = cn10y_df[["Date", "US_10Y_Yield_EM"]].rename(
            columns={"US_10Y_Yield_EM": "US_10Y_Yield"}
        )
        us10y_source_label = "Eastmoney RPTA_WEB_TREASURYYIELD (EMG00001310)"
        us10y_filename = "us_10y_eastmoney_emg00001310.csv"
        us10y_df.to_csv(DATA_RAW_DIR / us10y_filename, index=False)

    meta_df, div_df = fetch_metadata_and_dividends(universe_df)

    align_pairs_and_report(
        universe_df=universe_df,
        a_close=a_close,
        h_close=h_close,
        a_vol=a_vol,
        h_vol=h_vol,
        fx_df=fx_df,
        us10y_df=us10y_df,
        us10y_source_label=us10y_source_label,
        us10y_filename=us10y_filename,
        cn10y_df=cn10y_df,
        meta_df=meta_df,
        div_df=div_df,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[FATAL ERROR] 01_fetch_data.py failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
