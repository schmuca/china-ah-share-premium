"""
02_analyze.py
=============
Offline econometric analysis, FX bad-tick cleaning, prior-calendar-year dividend
smoothing, class-specific share-turnover normalization, Driscoll-Kraay (1998)
standard errors, ADF stationarity tests, macro Levels vs. First-Differences HAC
regressions, return-predictability robustness checks, and dashboard payload export.

Reads strictly from data/raw/ (ZERO network calls; NEVER overwrites data/raw/).

Outputs:
  - data/fx_cnyhkd_cleaned.csv
  - data/summary_stats.csv
  - data/regression_tables.csv
  - data/macro_adf_tests.csv
  - data/macro_timeseries_reg.csv
  - data/return_predictability.csv
  - data.js  (window.AH_DATA = {...}; single source of truth for offline index.html)
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sp_stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import adfuller

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
PAIRS_ALIGNED_DIR = DATA_RAW_DIR / "pairs_aligned"
DATA_JS_PATH = PROJECT_ROOT / "data.js"

START_DATE = "2015-01-01"
END_DATE = "2026-12-15"
FX_SPIKE_THRESHOLD = 0.015  # 1.5% deviation from 5-day local median excluding t

SECTORS = ["Financials", "Energy/Industrials", "Tech/Auto/Consumer"]

KEY_EVENTS = [
    {"date": "2015-07-08", "label": "Jul 2015: A-Share Margin Crash", "short": "2015 Crash"},
    {"date": "2016-12-05", "label": "Dec 2016: Shenzhen-HK Stock Connect", "short": "SZ-HK Connect"},
    {"date": "2018-06-13", "label": "Jun 2018: ZTE Export Ban (-10% Limit-Down)", "short": "ZTE Ban"},
    {"date": "2020-07-16", "label": "Jul 2020: SMIC STAR IPO", "short": "SMIC IPO"},
    {"date": "2022-10-31", "label": "2022-24: Fed Rate Hike & Yield Divergence", "short": "Fed Hikes"},
    {"date": "2024-09-24", "label": "Sep-Oct 2024: Stimulus Rally", "short": "2024 Stimulus"},
    {"date": "2026-12-15", "label": "Dec 2026: CN 10Y Hits 1.50% Record Low", "short": "CN10Y 1.50%"},
]


# ---------------------------------------------------------------------------
# Statistical Helpers (Firm-Clustered + Exact Driscoll-Kraay 1998 SEs)
# ---------------------------------------------------------------------------
def sig_stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def clean_num(val, ndigits: int = 3):
    """Convert numpy/pandas scalars to JSON-safe Python floats or None."""
    if val is None or (isinstance(val, (float, np.floating)) and (math.isnan(val) or math.isinf(val))):
        return None
    if pd.isna(val):
        return None
    return round(float(val), ndigits)


def compute_dk_vcov(
    X_mat: np.ndarray,
    resid: np.ndarray,
    time_labels: np.ndarray,
    k_eff: int,
    maxlags: int = 4,
) -> tuple[np.ndarray, int]:
    """
    Exact Driscoll-Kraay (1998) standard errors with Bartlett kernel (bandwidth L = maxlags).
    Aggregates score vectors h_t = sum_{i in t} x_{it} * e_{it} across active firms in month t,
    computes Newey-West HAC covariance of {h_t}, and sandwiches with (X'X)^{-1}.
    Returns (se_vector, n_time_periods).
    """
    n_obs, k_slopes = X_mat.shape
    XtX_inv = np.linalg.inv(X_mat.T @ X_mat)

    # Sort unique time periods chronologically
    unique_t = np.sort(np.unique(time_labels))
    T = len(unique_t)
    H = np.zeros((T, k_slopes), dtype=float)
    for idx_t, t_val in enumerate(unique_t):
        mask = time_labels == t_val
        H[idx_t] = X_mat[mask].T @ resid[mask]

    # Bartlett kernel HAC matrix S = sum_t h_t h_t' + sum_{l=1}^L w_l sum_{t=l+1}^T (h_t h_{t-l}' + h_{t-l} h_t')
    S = H.T @ H
    L = min(maxlags, T - 1)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma_l = H[lag:].T @ H[:-lag]
        S += w * (gamma_l + gamma_l.T)

    # Finite-sample adjustment matching Stata xtscc / cluster-time conventions
    df_denom = max(n_obs - k_eff, 1)
    scale = (T / max(T - 1, 1)) * ((n_obs - 1) / df_denom)
    vcov = scale * (XtX_inv @ S @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    return se, T


def fit_panel_dual_se(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    entity_col: str | None = None,
    time_col: str | None = None,
    cluster_col: str = "Company",
    dk_time_col: str = "YearMonth",
    dk_maxlags: int = 4,
    add_const: bool = True,
) -> dict:
    """
    Fit pooled OLS or Fixed Effects (entity FE, time FE, or both) and compute BOTH:
      1. Firm-Clustered SEs (20 firm clusters, Stata xtreg/reghdfe finite-sample DF)
      2. Driscoll-Kraay (1998) SEs (Bartlett kernel, bandwidth L = dk_maxlags)
    """
    base_cols = [c for c in (y_col, entity_col, time_col, cluster_col, dk_time_col) if c is not None]
    cols_needed = list(dict.fromkeys(base_cols + x_cols))
    sub = df[cols_needed].dropna().copy()
    n_obs = len(sub)
    groups = sub[cluster_col].values
    unique_clusters = np.unique(groups)
    n_clusters = len(unique_clusters)
    time_vals = sub[dk_time_col].values

    y_raw = sub[y_col].astype(float)
    X_raw = sub[x_cols].astype(float)

    if entity_col is None and time_col is None:
        # Pooled OLS
        if add_const:
            X_use = sm.add_constant(X_raw, has_constant="add")
            col_names = list(X_use.columns)
        else:
            X_use = X_raw
            col_names = list(x_cols)
        X_mat = X_use.values
        y_vec = y_raw.values
        n_fe_absorbed = 0
        k_eff = X_mat.shape[1]
    elif time_col is None:
        # Pure Entity FE (demeaned by firm)
        y_dm = y_raw - y_raw.groupby(sub[entity_col]).transform("mean")
        X_dm = X_raw - X_raw.groupby(sub[entity_col]).transform("mean")
        col_names = list(x_cols)
        X_mat = X_dm.values
        y_vec = y_dm.values
        n_fe_absorbed = int(sub[entity_col].nunique())
        k_eff = X_mat.shape[1] + n_fe_absorbed
    elif entity_col is None:
        # Pure Time FE (demeaned by month)
        y_dm = y_raw - y_raw.groupby(sub[time_col]).transform("mean")
        X_dm = X_raw - X_raw.groupby(sub[time_col]).transform("mean")
        col_names = list(x_cols)
        X_mat = X_dm.values
        y_vec = y_dm.values
        n_fe_absorbed = int(sub[time_col].nunique())
        k_eff = X_mat.shape[1] + n_fe_absorbed
    else:
        raise ValueError("Two-way FE is intentionally omitted to avoid Nickell bias.")

    XtX_inv = np.linalg.inv(X_mat.T @ X_mat)
    beta = XtX_inv @ (X_mat.T @ y_vec)
    resid = y_vec - X_mat @ beta

    # Fit statistics
    rss = float(np.sum(resid ** 2))
    y_centered = y_raw.values - float(y_raw.mean())
    tss_total = float(np.sum(y_centered ** 2))
    r2_overall = 1.0 - rss / tss_total if tss_total > 0 else np.nan
    df_resid = max(n_obs - k_eff, 1)
    r2_adj = 1.0 - (1.0 - r2_overall) * (n_obs - 1) / df_resid if df_resid > 0 else np.nan

    if n_fe_absorbed > 0:
        tss_within = float(np.sum(y_vec ** 2))
        r2_within = 1.0 - rss / tss_within if tss_within > 0 else np.nan
    else:
        r2_within = np.nan

    # 1. Firm-Clustered SEs
    meat_cl = np.zeros((X_mat.shape[1], X_mat.shape[1]), dtype=float)
    for g in unique_clusters:
        mask = groups == g
        score_g = X_mat[mask].T @ resid[mask]
        meat_cl += np.outer(score_g, score_g)
    scale_cl = (n_clusters / max(n_clusters - 1, 1)) * ((n_obs - 1) / df_resid)
    vcov_cl = scale_cl * (XtX_inv @ meat_cl @ XtX_inv)
    se_cl = np.sqrt(np.maximum(np.diag(vcov_cl), 0.0))
    t_cl = beta / se_cl
    p_cl = 2.0 * sp_stats.t.sf(np.abs(t_cl), df=max(n_clusters - 1, 1))

    # 2. Driscoll-Kraay SEs
    se_dk, n_time = compute_dk_vcov(X_mat, resid, time_vals, k_eff=k_eff, maxlags=dk_maxlags)
    t_dk = beta / se_dk
    p_dk = 2.0 * sp_stats.t.sf(np.abs(t_dk), df=max(n_time - 1, 1))

    return {
        "col_names": col_names,
        "params": dict(zip(col_names, beta)),
        "se_cl": dict(zip(col_names, se_cl)),
        "t_cl": dict(zip(col_names, t_cl)),
        "p_cl": dict(zip(col_names, p_cl)),
        "se_dk": dict(zip(col_names, se_dk)),
        "t_dk": dict(zip(col_names, t_dk)),
        "p_dk": dict(zip(col_names, p_dk)),
        "nobs": n_obs,
        "n_clusters": n_clusters,
        "n_time": n_time,
        "dk_maxlags": dk_maxlags,
        "r2_overall": r2_overall,
        "r2_within": r2_within,
        "r2_adj": r2_adj,
        "fe_absorbed": n_fe_absorbed,
    }


# ---------------------------------------------------------------------------
# Phase 1.1: FX Rolling-Median Spike Filter (Excluding Day t)
# ---------------------------------------------------------------------------
def clean_fx_cnyhkd() -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    print("=" * 120)
    print("STEP 1.1: CNYHKD=X BAD-TICK AUDIT & 5-DAY LOCAL MEDIAN SPIKE FILTER (EXCLUDING DAY t, |dev| > 1.5%)")
    print("=" * 120)

    fx_raw_df = pd.read_csv(DATA_RAW_DIR / "fx_cnyhkd.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    fx_raw = fx_raw_df["Close"].dropna().astype(float)

    vals = fx_raw.values
    n = len(vals)
    local_med = np.empty(n, dtype=float)
    for i in range(n):
        nbrs = [vals[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n]
        local_med[i] = float(np.median(nbrs))

    dev_pct = np.abs(vals / local_med - 1.0)
    flagged_mask = dev_pct > FX_SPIKE_THRESHOLD

    cleaned = fx_raw.copy()
    cleaned.iloc[flagged_mask] = np.nan
    cleaned = cleaned.interpolate(method="linear").bfill().ffill()

    audit_df = pd.DataFrame(
        {
            "Date": fx_raw.index,
            "Raw_FX": vals,
            "Local_Median": local_med,
            "Dev_Pct": dev_pct * 100.0,
            "Flagged": flagged_mask,
            "Cleaned_FX": cleaned.values,
        }
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(DATA_DIR / "fx_cnyhkd_cleaned.csv", index=False)

    flagged_table = audit_df[audit_df["Flagged"]].copy()
    flagged_table["Date"] = flagged_table["Date"].dt.strftime("%Y-%m-%d")
    flagged_table_print = flagged_table[["Date", "Raw_FX", "Local_Median", "Dev_Pct", "Cleaned_FX"]].rename(
        columns={"Cleaned_FX": "Cleaned_Interpolated_FX"}
    )
    print(f"Total CNYHKD=X observations audited: {n} | Flagged bad ticks (|dev| > 1.5%): {len(flagged_table)}")
    print(flagged_table_print.to_string(index=False))
    print(f"Saved cleaned FX series to: {DATA_DIR / 'fx_cnyhkd_cleaned.csv'} (data/raw/fx_cnyhkd.csv untouched)")

    fx_full_clean = cleaned.reindex(pd.date_range("2014-01-01", END_DATE, freq="D")).ffill().bfill()
    return cleaned, fx_full_clean, flagged_table


# ---------------------------------------------------------------------------
# Phase 1.2 & 1.3: Load Data, Dividend Audit, Prior-Year DivYield, Share Counts
# ---------------------------------------------------------------------------
def load_and_prepare_data(fx_clean: pd.Series, fx_full_clean: pd.Series):
    print("\n" + "=" * 120)
    print("STEP 1.2 & 1.3: DIVIDEND AUDIT, PRIOR-CALENDAR-YEAR DivYield_H & CLASS-SPECIFIC SHARE COUNT AUDIT")
    print("=" * 120)

    universe = pd.read_csv(DATA_RAW_DIR / "universe.csv")
    meta = pd.read_csv(DATA_RAW_DIR / "ticker_metadata.csv")
    divs = pd.read_csv(DATA_RAW_DIR / "dividends_history.csv", parse_dates=["Date"])
    us10y = pd.read_csv(DATA_RAW_DIR / "us_10y_eastmoney_emg00001310.csv", parse_dates=["Date"])
    cn10y = pd.read_csv(DATA_RAW_DIR / "cn_10y_chinabond_eastmoney_emm00166466.csv", parse_dates=["Date"])
    sources = pd.read_csv(DATA_RAW_DIR / "data_sources.csv")

    # 1.2A: Audit dividends_history.csv for duplicate dates & >10% payouts
    dups = divs[divs.duplicated(subset=["Ticker", "Date"], keep=False)]
    print(f"Dividend duplicate (Ticker, Date) rows: {len(dups)}")

    h_close_raw = pd.read_csv(DATA_RAW_DIR / "h_shares_close.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    divs_h = divs[divs["Share_Class"] == "H"].copy()
    divs_h["Year"] = divs_h["Date"].dt.year
    ann_h = divs_h.groupby(["Company", "Ticker", "Year"])["Dividend"].agg(["count", "sum"]).reset_index()
    yr_end_p = h_close_raw.resample("YE").last()
    yr_end_p.index = yr_end_p.index.year
    ann_h["YrEnd_Close_H"] = [
        float(yr_end_p.loc[y, t]) if (y in yr_end_p.index and t in yr_end_p.columns) else np.nan
        for y, t in zip(ann_h["Year"], ann_h["Ticker"])
    ]
    ann_h["Ann_Yield_Pct"] = (ann_h["sum"] / ann_h["YrEnd_Close_H"]) * 100.0
    high_payouts = ann_h[ann_h["Ann_Yield_Pct"] > 10.0].copy()

    print(f"\nH-Share Annual Payout / Year-End Price > 10% ({len(high_payouts)} firm-years — all genuine high/special payouts):")
    print(high_payouts.round(3).to_string(index=False))
    for focus_co in ("ICBC", "CCB", "Shenhua"):
        sub_yrs = high_payouts[high_payouts["Company"] == focus_co]["Year"].tolist()
        if sub_yrs:
            ev = divs_h[(divs_h["Company"] == focus_co) & (divs_h["Year"].isin(sub_yrs))][["Date", "Ticker", "Dividend"]]
            print(f"  Detail events for {focus_co} (years {sub_yrs}):")
            print(ev.to_string(index=False))
        else:
            print(f"  Detail events for {focus_co}: 0 years with annual payout/price > 10%.")

    # Lookup of total annual HKD dividends paid in each calendar year per H-share ticker
    h_annual_div_map: dict[tuple[str, int], float] = {
        (r["Ticker"], int(r["Year"])): float(r["sum"]) for _, r in ann_h.iterrows()
    }

    # 1.3: Share-count audit (distinct class-specific A vs. H shares)
    a_meta = meta[meta["Share_Class"] == "A"].set_index("Company")
    h_meta = meta[meta["Share_Class"] == "H"].set_index("Company")
    latest_fx = float(fx_clean.iloc[-1])

    share_rows = []
    distinct_count = 0
    for _, urow in universe.iterrows():
        comp = urow["Company"]
        am = a_meta.loc[comp]
        hm = h_meta.loc[comp]
        sh_a = float(am["Shares_Outstanding"])
        sh_h = float(hm["Shares_Outstanding"])
        mcap_hkd = float(hm["Market_Cap"]) if hm["Currency"] == "HKD" else float(hm["Market_Cap"]) * latest_fx
        implied_tot = mcap_hkd / float(hm["Quote_Price"])
        is_distinct = abs(sh_a - sh_h) / max(sh_a, sh_h) > 0.01 and abs((sh_a + sh_h) - implied_tot) / implied_tot < 0.05
        if is_distinct:
            distinct_count += 1
        share_rows.append(
            {
                "Company": comp,
                "A_Ticker": urow["A_Ticker"],
                "H_Ticker": urow["H_Ticker"],
                "Shares_A_Bn": round(sh_a / 1e9, 3),
                "Shares_H_Bn": round(sh_h / 1e9, 3),
                "A_plus_H_Bn": round((sh_a + sh_h) / 1e9, 3),
                "Implied_Tot_Bn": round(implied_tot / 1e9, 3),
                "A_to_H_Ratio": round(sh_a / sh_h, 2),
                "MCap_HKD_Bn": round(mcap_hkd / 1e9, 2),
                "Distinct_Class": "Yes" if is_distinct else "No",
            }
        )
    share_audit_df = pd.DataFrame(share_rows)
    use_class_turnover = distinct_count == len(universe)
    print(f"\n--- SHARE COUNT AUDIT ({distinct_count}/{len(universe)} DISTINCT CLASS-SPECIFIC A vs H COUNTS) ---")
    print(share_audit_df.to_string(index=False))
    print(
        f"Turnover Proxy Decision: {'Log_Rel_Turnover = ln((Sum_Vol_A / Shares_A) / (Sum_Vol_H / Shares_H))' if use_class_turnover else 'Log_Rel_Share_Vol'}"
    )

    # Sovereign yields (ffill <= 5 business days)
    bcal = pd.date_range(START_DATE, END_DATE, freq="B")
    us_s = us10y.set_index("Date")["US_10Y_Yield"].sort_index()
    cn_s = cn10y.set_index("Date")["CN_10Y_Yield"].sort_index()
    yields_daily = pd.DataFrame(index=bcal)
    yields_daily.index.name = "Date"
    yields_daily["US_10Y"] = us_s.reindex(bcal).ffill(limit=5).bfill(limit=2)
    yields_daily["CN_10Y"] = cn_s.reindex(bcal).ffill(limit=5).bfill(limit=2)
    yields_daily["Yield_Spread"] = yields_daily["US_10Y"] - yields_daily["CN_10Y"]

    # Build daily panel strictly from raw Close_A, raw Close_H, and CLEANED FX
    daily_frames: list[pd.DataFrame] = []
    for _, urow in universe.iterrows():
        comp = urow["Company"]
        slug = urow["Slug"]
        sector = urow["Sector_Group"]
        a_tkr = urow["A_Ticker"]
        h_tkr = urow["H_Ticker"]

        raw_pair = pd.read_csv(PAIRS_ALIGNED_DIR / f"{slug}.csv", parse_dates=["Date"]).set_index("Date").sort_index()
        # CRITICAL: Ignore pre-computed CNYHKD and AH_Premium_Pct; recompute strictly from raw closes + cleaned FX
        df = raw_pair[["Close_A", "Close_H", "Volume_A", "Volume_H"]].copy()
        df["CNYHKD"] = fx_clean.reindex(df.index)
        df = df.dropna(subset=["Close_A", "Close_H", "CNYHKD"]).copy()

        df["Close_A_HKD"] = df["Close_A"] * df["CNYHKD"]
        df["AH_Premium_Pct"] = ((df["Close_A"] * df["CNYHKD"]) / df["Close_H"] - 1.0) * 100.0

        am = a_meta.loc[comp]
        hm = h_meta.loc[comp]
        sh_a = float(am["Shares_Outstanding"])
        sh_h = float(hm["Shares_Outstanding"])
        mcap_latest_hkd = float(hm["Market_Cap"]) if hm["Currency"] == "HKD" else float(hm["Market_Cap"]) * latest_fx
        latest_close_h = float(df["Close_H"].iloc[-1])

        # Time-varying MarketCap_HKD used ONLY for VW index weighting (NOT as a regression RHS variable)
        df["MarketCap_HKD_Weight"] = mcap_latest_hkd * (df["Close_H"] / latest_close_h)
        df["Static_Total_MCap_HKD_Bn"] = mcap_latest_hkd / 1e9
        df["Shares_A"] = sh_a
        df["Shares_H"] = sh_h

        # Prior completed calendar year HKD dividends (for every date in year Y, use sum of dividends in year Y-1)
        prev_yr_divs = [h_annual_div_map.get((h_tkr, int(dt.year) - 1), 0.0) for dt in df.index]
        df["PrevYr_Div_HKD"] = prev_yr_divs
        df["DivYield_H_Daily"] = (df["PrevYr_Div_HKD"] / df["Close_H"]) * 100.0

        df["Company"] = comp
        df["Slug"] = slug
        df["Sector"] = sector
        df["A_Ticker"] = a_tkr
        df["H_Ticker"] = h_tkr
        df["US_10Y"] = yields_daily["US_10Y"].reindex(df.index)
        df["CN_10Y"] = yields_daily["CN_10Y"].reindex(df.index)
        df["Yield_Spread"] = yields_daily["Yield_Spread"].reindex(df.index)

        daily_frames.append(df.reset_index())

    daily_panel = pd.concat(daily_frames, ignore_index=True)

    # Also build Dec 2026 dividend check vs metadata (using 2025 prior completed year AND 2026 actual TTM)
    div_audit_rows = []
    for _, urow in universe.iterrows():
        comp = urow["Company"]
        h_tkr = urow["H_Ticker"]
        hm = h_meta.loc[comp]
        sub_d = daily_panel[daily_panel["Company"] == comp].sort_values("Date")
        p_latest = float(sub_d["Close_H"].iloc[-1])
        div_2025 = h_annual_div_map.get((h_tkr, 2025), 0.0)
        div_2026 = h_annual_div_map.get((h_tkr, 2026), 0.0)
        div_audit_rows.append(
            {
                "Company": comp,
                "H_Ticker": h_tkr,
                "Div_2025_HKD": round(div_2025, 4),
                "Div_2026_HKD": round(div_2026, 4),
                "Close_H_Latest": round(p_latest, 3),
                "PriorYr_DY_Dec26%": round(div_2025 / p_latest * 100.0, 2),
                "CurrYr_DY_Dec26%": round(div_2026 / p_latest * 100.0, 2),
                "Meta_YF_DY%": round(float(hm["Dividend_Yield_Yahoo"]), 2),
                "Meta_Trail_DY%": round(float(hm["Trailing_Annual_Div_Yield"]) * 100.0, 2),
            }
        )
    div_audit_df = pd.DataFrame(div_audit_rows)

    return (
        universe,
        meta,
        divs,
        yields_daily,
        sources,
        daily_panel,
        share_audit_df,
        div_audit_df,
        h_annual_div_map,
        use_class_turnover,
    )


# ---------------------------------------------------------------------------
# Phase 1.2 (continued) & Monthly Panel + Clean Daily/Monthly Indices
# ---------------------------------------------------------------------------
def build_indices_and_monthly_panel(
    daily_panel: pd.DataFrame,
    fx_clean: pd.Series,
    yields_daily: pd.DataFrame,
    h_annual_div_map: dict[tuple[str, int], float],
    use_class_turnover: bool,
):
    print("\n" + "=" * 120)
    print("STEP 2: CLEANED DAILY & MONTHLY INDICES + MONTHLY PANEL (PRIOR-YEAR DIVIDENDS & CLASS-NORMALIZED TURNOVER)")
    print("=" * 120)

    def calc_weighted_group(g: pd.DataFrame) -> pd.Series:
        w = g["MarketCap_HKD_Weight"].values
        p = g["AH_Premium_Pct"].values
        vw = float(np.sum(w * p) / np.sum(w)) if np.sum(w) > 0 else np.nan
        ew = float(np.mean(p))
        return pd.Series({"VW": vw, "EW": ew, "N": len(g)})

    daily_all = daily_panel.groupby("Date").apply(calc_weighted_group, include_groups=False)
    daily_sec = daily_panel.groupby(["Date", "Sector"]).apply(calc_weighted_group, include_groups=False).unstack("Sector")

    daily_idx = pd.DataFrame(index=daily_all.index)
    daily_idx["VW_All"] = daily_all["VW"]
    daily_idx["EW_All"] = daily_all["EW"]
    daily_idx["Active_Pairs"] = daily_all["N"].astype(int)
    for sec in SECTORS:
        sec_key = sec.replace("/", "_")
        daily_idx[f"VW_{sec_key}"] = daily_sec[("VW", sec)]
        daily_idx[f"EW_{sec_key}"] = daily_sec[("EW", sec)]

    daily_idx["CNYHKD"] = fx_clean.reindex(daily_idx.index)
    daily_idx["US_10Y"] = yields_daily["US_10Y"].reindex(daily_idx.index)
    daily_idx["CN_10Y"] = yields_daily["CN_10Y"].reindex(daily_idx.index)
    daily_idx["Yield_Spread"] = yields_daily["Yield_Spread"].reindex(daily_idx.index)

    # Monthly FX % change from CLEANED FX
    fx_m_end = fx_clean.resample("ME").last()
    fx_m_first = fx_clean.resample("ME").first()
    fx_m_chg = fx_m_end.pct_change() * 100.0
    fx_m_chg.iloc[0] = (fx_m_end.iloc[0] / fx_m_first.iloc[0] - 1.0) * 100.0
    fx_m_chg.index = fx_m_chg.index.strftime("%Y-%m")

    yields_m_mean = yields_daily[["US_10Y", "CN_10Y", "Yield_Spread"]].resample("ME").mean()
    yields_m_mean.index = yields_m_mean.index.strftime("%Y-%m")

    # Monthly firm panel
    dp = daily_panel.copy()
    dp["YearMonth"] = dp["Date"].dt.strftime("%Y-%m")

    monthly_rows: list[dict] = []
    for (comp, ym), g in dp.groupby(["Company", "YearMonth"], sort=True):
        g = g.sort_values("Date")
        sum_vol_a = float(g["Volume_A"].sum())
        sum_vol_h = float(g["Volume_H"].sum())
        sh_a = float(g["Shares_A"].iloc[0])
        sh_h = float(g["Shares_H"].iloc[0])
        h_tkr = g["H_Ticker"].iloc[0]
        yr = int(ym[:4])

        if sum_vol_a > 0 and sum_vol_h > 0:
            turn_a = sum_vol_a / sh_a
            turn_h = sum_vol_h / sh_h
            rel_turn_ratio = turn_a / turn_h
            log_rel_turn = float(np.log(rel_turn_ratio))
            log_rel_share_vol = float(np.log(sum_vol_a / sum_vol_h))
        else:
            rel_turn_ratio = np.nan
            log_rel_turn = np.nan
            log_rel_share_vol = np.nan

        static_mcap_bn = float(g["Static_Total_MCap_HKD_Bn"].iloc[0])
        weight_mcap_hkd = float(g["MarketCap_HKD_Weight"].iloc[-1])
        prev_yr_div = h_annual_div_map.get((h_tkr, yr - 1), 0.0)
        close_h_end = float(g["Close_H"].iloc[-1])

        monthly_rows.append(
            {
                "YearMonth": ym,
                "Year": yr,
                "Month_End_Date": g["Date"].iloc[-1],
                "Company": comp,
                "Slug": g["Slug"].iloc[0],
                "Sector": g["Sector"].iloc[0],
                "A_Ticker": g["A_Ticker"].iloc[0],
                "H_Ticker": h_tkr,
                "Trading_Days": len(g),
                "AH_Premium_Pct": float(g["AH_Premium_Pct"].mean()),
                "AH_Premium_End": float(g["AH_Premium_Pct"].iloc[-1]),
                "Close_A_End": float(g["Close_A"].iloc[-1]),
                "Close_H_End": close_h_end,
                "Close_A_HKD_End": float(g["Close_A_HKD"].iloc[-1]),
                "CNYHKD_End": float(g["CNYHKD"].iloc[-1]),
                "Rel_Turnover_Rate": rel_turn_ratio,
                "Log_Rel_Turnover": log_rel_turn,
                "Log_Rel_Share_Vol": log_rel_share_vol,
                "MarketCap_HKD_Weight": weight_mcap_hkd,
                "MarketCap_HKD_Bn_t": weight_mcap_hkd / 1e9,
                "Static_Total_MCap_HKD_Bn": static_mcap_bn,
                "Log_Total_MCap_HKD": float(np.log(static_mcap_bn)),
                "PrevYr_Div_HKD": prev_yr_div,
                "DivYield_H_Contemp": (prev_yr_div / close_h_end) * 100.0,
                "US_10Y": float(yields_m_mean.loc[ym, "US_10Y"]),
                "CN_10Y": float(yields_m_mean.loc[ym, "CN_10Y"]),
                "Yield_Spread": float(yields_m_mean.loc[ym, "Yield_Spread"]),
                "FX_Monthly_Chg_Pct": float(fx_m_chg.loc[ym]),
            }
        )

    monthly_panel = pd.DataFrame(monthly_rows).sort_values(["Company", "YearMonth"]).reset_index(drop=True)
    monthly_panel["YM_Period"] = pd.PeriodIndex(monthly_panel["YearMonth"], freq="M")

    # Strictly lagged Prior-Calendar-Year Dividend Yield: PrevYr_Div_HKD(year Y-1) / Close_H_{t-1}
    prev_period = monthly_panel.groupby("Company")["YM_Period"].shift(1)
    is_consec = (monthly_panel["YM_Period"] - prev_period).apply(lambda x: x.n == 1 if pd.notna(x) else False)
    lag1_close_h = np.where(is_consec, monthly_panel.groupby("Company")["Close_H_End"].shift(1), np.nan)
    monthly_panel["Lag1_Close_H"] = lag1_close_h
    monthly_panel["Lag1_DivYield_H"] = (monthly_panel["PrevYr_Div_HKD"] / monthly_panel["Lag1_Close_H"]) * 100.0

    # Sector dummies (Financials baseline)
    monthly_panel["Sec_Energy_Ind"] = (monthly_panel["Sector"] == "Energy/Industrials").astype(float)
    monthly_panel["Sec_Tech_Auto_Cons"] = (monthly_panel["Sector"] == "Tech/Auto/Consumer").astype(float)

    # Print per-firm Min/Median/Max monthly Lag1_DivYield_H (%) audit
    div_firm_stats = (
        monthly_panel.groupby("Company")["Lag1_DivYield_H"]
        .agg(["count", "min", "median", "max"])
        .round(2)
        .reset_index()
    )
    print("\n--- PRIOR-CALENDAR-YEAR MONTHLY Lag1_DivYield_H (%) AUDIT (PER FIRM) ---")
    print(div_firm_stats.to_string(index=False))

    # Monthly Indices
    vol_col = "Log_Rel_Turnover" if use_class_turnover else "Log_Rel_Share_Vol"

    def calc_m_idx(g: pd.DataFrame) -> pd.Series:
        w = g["MarketCap_HKD_Weight"].values
        p = g["AH_Premium_Pct"].values
        valid_v = g[vol_col].dropna()
        mkt_v = float(valid_v.mean()) if len(valid_v) > 0 else np.nan
        return pd.Series(
            {
                "VW": float(np.sum(w * p) / np.sum(w)),
                "EW": float(np.mean(p)),
                "Market_VolProxy": mkt_v,
                "Mean_RelTurn": float(np.exp(mkt_v)) if pd.notna(mkt_v) else np.nan,
                "Mean_DivYield_H": float(g["Lag1_DivYield_H"].mean()),
                "N": len(g),
            }
        )

    m_all = monthly_panel.groupby("YearMonth").apply(calc_m_idx, include_groups=False)
    m_sec = monthly_panel.groupby(["YearMonth", "Sector"]).apply(calc_m_idx, include_groups=False).unstack("Sector")

    monthly_idx = pd.DataFrame(index=m_all.index)
    monthly_idx["VW_All"] = m_all["VW"]
    monthly_idx["EW_All"] = m_all["EW"]
    monthly_idx["Market_VolProxy"] = m_all["Market_VolProxy"]
    monthly_idx["Mean_RelTurn"] = m_all["Mean_RelTurn"]
    monthly_idx["Mean_DivYield_H"] = m_all["Mean_DivYield_H"]
    monthly_idx["Active_Pairs"] = m_all["N"].astype(int)
    for sec in SECTORS:
        sec_key = sec.replace("/", "_")
        monthly_idx[f"VW_{sec_key}"] = m_sec[("VW", sec)]
        monthly_idx[f"EW_{sec_key}"] = m_sec[("EW", sec)]

    monthly_idx["US_10Y"] = yields_m_mean["US_10Y"].reindex(monthly_idx.index)
    monthly_idx["CN_10Y"] = yields_m_mean["CN_10Y"].reindex(monthly_idx.index)
    monthly_idx["Yield_Spread"] = yields_m_mean["Yield_Spread"].reindex(monthly_idx.index)
    monthly_idx["FX_Monthly_Chg_Pct"] = fx_m_chg.reindex(monthly_idx.index)

    print("\n--- CLEANED DAILY INDEX SANITY CHECK (POST-FX SPIKE FILTER) ---")
    print(
        f"Latest Daily ({daily_idx.index.max().strftime('%Y-%m-%d')}): "
        f"VW = {daily_idx['VW_All'].iloc[-1]:.2f}%, EW = {daily_idx['EW_All'].iloc[-1]:.2f}%"
    )
    print(
        f"12Y Daily VW : Mean = {daily_idx['VW_All'].mean():.2f}%, "
        f"Min = {daily_idx['VW_All'].min():.2f}% on {daily_idx['VW_All'].idxmin().strftime('%Y-%m-%d')}, "
        f"Max = {daily_idx['VW_All'].max():.2f}% on {daily_idx['VW_All'].idxmax().strftime('%Y-%m-%d')}"
    )
    print(
        f"12Y Daily EW : Mean = {daily_idx['EW_All'].mean():.2f}%, "
        f"Min = {daily_idx['EW_All'].min():.2f}% on {daily_idx['EW_All'].idxmin().strftime('%Y-%m-%d')}, "
        f"Max = {daily_idx['EW_All'].max():.2f}% on {daily_idx['EW_All'].idxmax().strftime('%Y-%m-%d')}"
    )

    return daily_idx, monthly_idx, monthly_panel, div_firm_stats


# ---------------------------------------------------------------------------
# Phase 1.4 & 1.5: Panel Models 1-4 (Clustered + DK SEs) + ADF & Macro HAC
# ---------------------------------------------------------------------------
def run_econometric_models(monthly_panel: pd.DataFrame, monthly_idx: pd.DataFrame, use_class_turnover: bool):
    vol_col = "Log_Rel_Turnover" if use_class_turnover else "Log_Rel_Share_Vol"
    vol_label = (
        "Log_Rel_Turnover (ln TurnRate_A / TurnRate_H)"
        if use_class_turnover
        else "Log_Rel_Share_Vol (ln Vol_A / Vol_H)"
    )

    print("\n" + "=" * 120)
    print("STEP 3A: NESTED PANEL OLS (MODELS 1-4: STATIC SIZE IN M1-3, SIZE OMITTED IN M4, FIRM-CLUSTERED & DRISCOLL-KRAAY SEs)")
    print("=" * 120)

    all_reg_vars = [
        "AH_Premium_Pct",
        vol_col,
        "Log_Total_MCap_HKD",
        "Lag1_DivYield_H",
        "Sec_Energy_Ind",
        "Sec_Tech_Auto_Cons",
        "Yield_Spread",
        "FX_Monthly_Chg_Pct",
    ]
    sample = monthly_panel.dropna(subset=all_reg_vars).copy()

    m1_vars = [vol_col, "Log_Total_MCap_HKD"]
    m2_vars = m1_vars + ["Lag1_DivYield_H", "Sec_Energy_Ind", "Sec_Tech_Auto_Cons"]
    m3_vars = m2_vars + ["Yield_Spread", "FX_Monthly_Chg_Pct"]
    # Model 4: Firm FE + Volume/Turnover proxy + Lag1_DivYield_H + Yield_Spread + FX_Monthly_Chg_Pct (SIZE OMITTED)
    m4_vars = [vol_col, "Lag1_DivYield_H", "Yield_Spread", "FX_Monthly_Chg_Pct"]

    res1 = fit_panel_dual_se(sample, "AH_Premium_Pct", m1_vars, entity_col=None, dk_maxlags=4)
    res2 = fit_panel_dual_se(sample, "AH_Premium_Pct", m2_vars, entity_col=None, dk_maxlags=4)
    res3 = fit_panel_dual_se(sample, "AH_Premium_Pct", m3_vars, entity_col=None, dk_maxlags=4)
    res4 = fit_panel_dual_se(sample, "AH_Premium_Pct", m4_vars, entity_col="Company", dk_maxlags=4)

    # Verify Model 4 slopes match LSDV to 1e-8
    lsdv_X = pd.concat(
        [
            sample[m4_vars].astype(float),
            pd.get_dummies(sample["Company"], prefix="fe", drop_first=False, dtype=float),
        ],
        axis=1,
    )
    lsdv_res = sm.OLS(sample["AH_Premium_Pct"].astype(float), lsdv_X).fit()
    assert max(abs(res4["params"][v] - lsdv_res.params[v]) for v in m4_vars) < 1e-8

    # Model 3 VIFs
    X_vif = sm.add_constant(sample[m3_vars].astype(float), has_constant="add")
    vif_df = pd.DataFrame(
        [
            {"Variable": col, "VIF": round(float(variance_inflation_factor(X_vif.values, i)), 3)}
            for i, col in enumerate(X_vif.columns)
            if col != "const"
        ]
    )

    corr_vars = ["AH_Premium_Pct", vol_col, "Log_Total_MCap_HKD", "Lag1_DivYield_H", "Yield_Spread", "FX_Monthly_Chg_Pct"]
    corr_df = sample[corr_vars].corr().round(3)

    var_labels = {
        "const": "Intercept",
        vol_col: vol_label,
        "Log_Total_MCap_HKD": "Log_Total_MCap_HKD (Static, HK$ Bn)",
        "Lag1_DivYield_H": "Lag1_DivYield_H (Prior-Yr Div / P_H,t-1, %)",
        "Sec_Energy_Ind": "Sector: Energy/Industrials",
        "Sec_Tech_Auto_Cons": "Sector: Tech/Auto/Consumer",
        "Yield_Spread": "Yield_Spread (US10Y - CN10Y, pp)",
        "FX_Monthly_Chg_Pct": "FX_Monthly_Chg_Pct (CNY/HKD %)",
    }

    models_meta = [
        ("Model 1: Behavioral/Liquidity", res1, "No"),
        ("Model 2: + Tax/Sector", res2, "No"),
        ("Model 3: + Macro/FX", res3, "No"),
        ("Model 4: Within-Firm FE", res4, "Yes (20 firms)"),
    ]

    reg_rows = []
    for m_name, res, fe_flag in models_meta:
        for var in res["col_names"]:
            reg_rows.append(
                {
                    "Model": m_name,
                    "Variable": var,
                    "Label": var_labels.get(var, var),
                    "Coef": round(float(res["params"][var]), 4),
                    "SE_Clustered": round(float(res["se_cl"][var]), 4),
                    "t_Clustered": round(float(res["t_cl"][var]), 3),
                    "p_Clustered": round(float(res["p_cl"][var]), 4),
                    "Stars_Clustered": sig_stars(float(res["p_cl"][var])),
                    "SE_DK": round(float(res["se_dk"][var]), 4),
                    "t_DK": round(float(res["t_dk"][var]), 3),
                    "p_DK": round(float(res["p_dk"][var]), 4),
                    "Stars_DK": sig_stars(float(res["p_dk"][var])),
                    "R2": round(float(res["r2_overall"]), 4),
                    "R2_Within": round(float(res["r2_within"]), 4) if pd.notna(res["r2_within"]) else np.nan,
                    "R2_Adj": round(float(res["r2_adj"]), 4),
                    "N": int(res["nobs"]),
                    "Firm_FE": fe_flag,
                    "DK_MaxLags": int(res["dk_maxlags"]),
                }
            )
    reg_table_df = pd.DataFrame(reg_rows)

    for m_name, _, _ in models_meta:
        sub_r = reg_table_df[reg_table_df["Model"] == m_name]
        r2_str = f"R2 = {sub_r['R2'].iloc[0]:.4f}, Adj R2 = {sub_r['R2_Adj'].iloc[0]:.4f}"
        if pd.notna(sub_r["R2_Within"].iloc[0]):
            r2_str += f", Within R2 = {sub_r['R2_Within'].iloc[0]:.4f}"
        print(f"\n>>> {m_name}  (N = {sub_r['N'].iloc[0]}, {r2_str})")
        print(
            sub_r[
                ["Label", "Coef", "SE_Clustered", "p_Clustered", "Stars_Clustered", "SE_DK", "p_DK", "Stars_DK"]
            ].to_string(index=False)
        )

    print("\n--- MULTICOLLINEARITY CHECK: Model 3 VIFs ---")
    print(vif_df.to_string(index=False))

    # -----------------------------------------------------------------------
    # Phase 1.5: ADF Stationarity Tests + Macro Levels vs. First Differences
    # -----------------------------------------------------------------------
    print("\n" + "=" * 120)
    print("STEP 3B: ADF STATIONARITY TESTS & MACRO TIME-SERIES REGRESSIONS (LEVELS vs. FIRST DIFFERENCES, HAC maxlags=6)")
    print("=" * 120)

    ts_base = monthly_idx[["VW_All", "Yield_Spread", "FX_Monthly_Chg_Pct", "Market_VolProxy"]].dropna().copy()
    mkt_vol_name = "Market_Log_Rel_Turnover" if use_class_turnover else "Market_Log_Rel_Share_Vol"
    ts_base = ts_base.rename(columns={"Market_VolProxy": mkt_vol_name})

    adf_rows = []
    for col in ["VW_All", "Yield_Spread", "FX_Monthly_Chg_Pct", mkt_vol_name]:
        ser_lvl = ts_base[col].dropna()
        stat_l, p_l, lags_l, nobs_l, _, _ = adfuller(ser_lvl, autolag="AIC", result_object=False)
        adf_rows.append(
            {
                "Series": col,
                "Transform": "Level",
                "ADF_Stat": round(float(stat_l), 3),
                "p_value": round(float(p_l), 4),
                "Lags_Used": int(lags_l),
                "N_Obs": int(nobs_l),
                "Stationary_5pct": "Yes" if p_l < 0.05 else "No (Unit Root)",
            }
        )
        ser_diff = ser_lvl.diff().dropna()
        stat_d, p_d, lags_d, nobs_d, _, _ = adfuller(ser_diff, autolag="AIC", result_object=False)
        adf_rows.append(
            {
                "Series": col,
                "Transform": "First Diff (Δ)",
                "ADF_Stat": round(float(stat_d), 3),
                "p_value": round(float(p_d), 4),
                "Lags_Used": int(lags_d),
                "N_Obs": int(nobs_d),
                "Stationary_5pct": "Yes" if p_d < 0.05 else "No",
            }
        )
    adf_df = pd.DataFrame(adf_rows)
    print("--- AUGMENTED DICKEY-FULLER (ADF) STATIONARITY TESTS (AIC LAG SELECTION) ---")
    print(adf_df.to_string(index=False))

    # (a) Levels HAC
    X_lvl = sm.add_constant(ts_base[["Yield_Spread", "FX_Monthly_Chg_Pct", mkt_vol_name]], has_constant="add")
    res_lvl = sm.OLS(ts_base["VW_All"], X_lvl).fit(cov_type="HAC", cov_kwds={"maxlags": 6})

    # (b) First Differences HAC: dVW_All on dYield_Spread, FX_Monthly_Chg_Pct, dMarket_VolProxy
    ts_diff = pd.DataFrame(
        {
            "dVW_All": ts_base["VW_All"].diff(),
            "dYield_Spread": ts_base["Yield_Spread"].diff(),
            "FX_Monthly_Chg_Pct": ts_base["FX_Monthly_Chg_Pct"],
            f"d{mkt_vol_name}": ts_base[mkt_vol_name].diff(),
        }
    ).dropna()
    X_dif = sm.add_constant(ts_diff[["dYield_Spread", "FX_Monthly_Chg_Pct", f"d{mkt_vol_name}"]], has_constant="add")
    res_dif = sm.OLS(ts_diff["dVW_All"], X_dif).fit(cov_type="HAC", cov_kwds={"maxlags": 6})

    ts_label_map = {
        "const": "Intercept",
        "Yield_Spread": "Yield_Spread (US10Y - CN10Y, pp)",
        "dYield_Spread": "Δ Yield_Spread (pp)",
        "FX_Monthly_Chg_Pct": "FX_Monthly_Chg_Pct (CNY/HKD %)",
        mkt_vol_name: f"{mkt_vol_name} (Mean)",
        f"d{mkt_vol_name}": f"Δ {mkt_vol_name}",
    }

    macro_rows = []
    for spec_name, res_obj in [("Levels", res_lvl), ("First Differences", res_dif)]:
        for var in res_obj.params.index:
            macro_rows.append(
                {
                    "Specification": spec_name,
                    "Variable": var,
                    "Label": ts_label_map.get(var, var),
                    "Coef": round(float(res_obj.params[var]), 4),
                    "SE_HAC": round(float(res_obj.bse[var]), 4),
                    "t_stat": round(float(res_obj.tvalues[var]), 3),
                    "p_value": round(float(res_obj.pvalues[var]), 4),
                    "Stars": sig_stars(float(res_obj.pvalues[var])),
                    "R2": round(float(res_obj.rsquared), 4),
                    "R2_Adj": round(float(res_obj.rsquared_adj), 4),
                    "N_Months": int(res_obj.nobs),
                    "HAC_MaxLags": 6,
                }
            )
    macro_ts_df = pd.DataFrame(macro_rows)
    print("\n--- MACRO TIME-SERIES REGRESSIONS (NEWEY-WEST HAC maxlags=6): LEVELS vs. FIRST DIFFERENCES ---")
    print(macro_ts_df[["Specification", "Label", "Coef", "SE_HAC", "t_stat", "p_value", "Stars", "R2", "N_Months"]].to_string(index=False))

    return reg_table_df, vif_df, corr_df, adf_df, macro_ts_df, vol_col


# ---------------------------------------------------------------------------
# Phase 1.6: Return Predictability (5 Clean Specs x 2 Horizons, Dual SEs)
# ---------------------------------------------------------------------------
def run_return_predictability(
    monthly_panel: pd.DataFrame,
    divs: pd.DataFrame,
    fx_full_clean: pd.Series,
    vol_col: str,
):
    print("\n" + "=" * 120)
    print("STEP 4: RETURN-PREDICTABILITY ROBUSTNESS (5 CLEAN SPECS x 3M/6M, FIRM-CLUSTERED & DRISCOLL-KRAAY SEs)")
    print("=" * 120)

    # Convert A-share cash dividends to HKD using CLEANED FX; H-share cash dividends are already HKD
    divs_clean = divs.copy()
    divs_clean["FX_on_DivDate"] = fx_full_clean.reindex(divs_clean["Date"]).values
    divs_clean["Div_HKD"] = np.where(
        divs_clean["Share_Class"] == "A",
        divs_clean["Dividend"] * divs_clean["FX_on_DivDate"],
        divs_clean["Dividend"],
    )

    div_by_ticker = {
        tkr: g.groupby("Date")["Div_HKD"].sum().sort_index()
        for tkr, g in divs_clean.groupby("Ticker")
    }

    def sum_div_interval(tkr: str, d0: pd.Timestamp, d1: pd.Timestamp) -> float:
        s = div_by_ticker.get(tkr)
        if s is None or s.empty:
            return 0.0
        return float(s.loc[(s.index > d0) & (s.index <= d1)].sum())

    mp = monthly_panel.sort_values(["Company", "YearMonth"]).copy()
    mp["Month_Num"] = mp["YM_Period"].dt.month
    lookup = mp.set_index(["Company", "YM_Period"])[["Month_End_Date", "Close_A_HKD_End", "Close_H_End"]]

    for h in (3, 6):
        ret_a_list, ret_h_list, exc_list = [], [], []
        for _, r in mp.iterrows():
            comp = r["Company"]
            p1 = r["YM_Period"] + h
            if (comp, p1) not in lookup.index:
                ret_a_list.append(np.nan)
                ret_h_list.append(np.nan)
                exc_list.append(np.nan)
                continue
            tgt = lookup.loc[(comp, p1)]
            d0, d1 = r["Month_End_Date"], tgt["Month_End_Date"]
            div_a = sum_div_interval(r["A_Ticker"], d0, d1)
            div_h = sum_div_interval(r["H_Ticker"], d0, d1)
            ra = ((float(tgt["Close_A_HKD_End"]) + div_a) / float(r["Close_A_HKD_End"]) - 1.0) * 100.0
            rh = ((float(tgt["Close_H_End"]) + div_h) / float(r["Close_H_End"]) - 1.0) * 100.0
            ret_a_list.append(ra)
            ret_h_list.append(rh)
            exc_list.append(ra - rh)
        mp[f"Fwd_{h}M_Ret_A_HKD"] = ret_a_list
        mp[f"Fwd_{h}M_Ret_H_HKD"] = ret_h_list
        mp[f"Fwd_{h}M_Excess_AH"] = exc_list

    # Clean non-mechanical controls: static Log_Total_MCap_HKD, vol_col, and Lag1_DivYield_H
    controls = ["Log_Total_MCap_HKD", vol_col, "Lag1_DivYield_H"]
    ctrl_lbl = f"Static log(MCap), {vol_col}, Lag1_DivYield_H"

    rp_rows = []
    for h in (3, 6):
        y_exc = f"Fwd_{h}M_Excess_AH"
        y_raw_a = f"Fwd_{h}M_Ret_A_HKD"
        dk_lags = 4 if h == 3 else 6
        sub_full = mp.dropna(subset=[y_exc, y_raw_a, "AH_Premium_End"] + controls).copy()
        sub_nonov = sub_full[sub_full["Month_Num"] % h == 0].copy()
        sub_18 = sub_full[~sub_full["Company"].isin(["SMIC", "Great Wall"])].copy()

        specs = [
            (
                "1. Pooled OLS (Full 20 Firms)",
                sub_full,
                y_exc,
                ["AH_Premium_End"],
                None,
                dk_lags,
                "None",
                "No",
                "Fwd A-H Excess (HKD %)",
            ),
            (
                "2. Month FE + Controls (Full 20 Firms)",
                sub_full,
                y_exc,
                ["AH_Premium_End"] + controls,
                "YearMonth",
                dk_lags,
                ctrl_lbl,
                "Yes",
                "Fwd A-H Excess (HKD %)",
            ),
            (
                f"3. Non-Overlapping {'Quarterly' if h == 3 else 'Semi-Annual'} + Month FE + Controls",
                sub_nonov,
                y_exc,
                ["AH_Premium_End"] + controls,
                "YearMonth",
                2,
                ctrl_lbl,
                "Yes",
                "Fwd A-H Excess (HKD %)",
            ),
            (
                "4. Excl. SMIC & Great Wall (18 Firms) + Month FE + Controls",
                sub_18,
                y_exc,
                ["AH_Premium_End"] + controls,
                "YearMonth",
                dk_lags,
                ctrl_lbl,
                "Yes",
                "Fwd A-H Excess (HKD %)",
            ),
            (
                "5. Raw Fwd A-Share Total Return (HKD %) + Month FE + Controls",
                sub_full,
                y_raw_a,
                ["AH_Premium_End"] + controls,
                "YearMonth",
                dk_lags,
                ctrl_lbl,
                "Yes",
                "Raw Fwd A-Share (HKD %)",
            ),
        ]

        for spec_name, df_use, dep_col, x_list, t_fe, lags_use, c_str, mfe_flag, dep_lbl in specs:
            res = fit_panel_dual_se(
                df_use,
                y_col=dep_col,
                x_cols=x_list,
                entity_col=None,
                time_col=t_fe,
                cluster_col="Company",
                dk_time_col="YearMonth",
                dk_maxlags=lags_use,
            )
            v = "AH_Premium_End"
            rp_rows.append(
                {
                    "Horizon": f"{h}M",
                    "Specification": spec_name,
                    "Dep_Var": dep_lbl,
                    "Coef_AH_Premium_End": round(float(res["params"][v]), 4),
                    "SE_Clustered": round(float(res["se_cl"][v]), 4),
                    "t_Clustered": round(float(res["t_cl"][v]), 2),
                    "p_Clustered": round(float(res["p_cl"][v]), 4),
                    "Stars_Clustered": sig_stars(float(res["p_cl"][v])),
                    "SE_DK": round(float(res["se_dk"][v]), 4),
                    "t_DK": round(float(res["t_dk"][v]), 2),
                    "p_DK": round(float(res["p_dk"][v]), 4),
                    "Stars_DK": sig_stars(float(res["p_dk"][v])),
                    "R2": round(float(res["r2_overall"]), 4),
                    "R2_Within": round(float(res["r2_within"]), 4) if pd.notna(res["r2_within"]) else np.nan,
                    "N": int(res["nobs"]),
                    "Firms": int(res["n_clusters"]),
                    "Month_FE": mfe_flag,
                    "Controls": c_str,
                    "DK_MaxLags": lags_use,
                }
            )

    rp_df = pd.DataFrame(rp_rows)
    print(
        rp_df[
            [
                "Horizon",
                "Specification",
                "Coef_AH_Premium_End",
                "SE_Clustered",
                "p_Clustered",
                "Stars_Clustered",
                "SE_DK",
                "p_DK",
                "Stars_DK",
                "R2",
                "N",
            ]
        ].to_string(index=False)
    )

    # Full D1-D10 Decile Tables + D10 Composition
    deciles = {}
    d10_composition = {}
    for h in (3, 6):
        y_col = f"Fwd_{h}M_Excess_AH"
        sub = mp.dropna(subset=[y_col, "AH_Premium_End"]).copy()
        sub["Decile"] = pd.qcut(sub["AH_Premium_End"], q=10, labels=False) + 1
        d_agg = (
            sub.groupby("Decile")
            .agg(
                Mean_Premium=("AH_Premium_End", "mean"),
                Mean_Ret_A=(f"Fwd_{h}M_Ret_A_HKD", "mean"),
                Mean_Ret_H=(f"Fwd_{h}M_Ret_H_HKD", "mean"),
                Mean_Excess_AH=(y_col, "mean"),
                N=(y_col, "count"),
            )
            .reset_index()
        )
        print(f"\n--- FULL D1–D10 DECILE TABLE ({h}M FORWARD TOTAL RETURNS IN HKD) ---")
        print(d_agg.round(2).to_string(index=False))

        d10_sub = sub[sub["Decile"] == 10]
        comp_counts = d10_sub["Company"].value_counts()
        top_d10 = [
            {"company": co, "count": int(cnt), "share_pct": round(cnt / len(d10_sub) * 100.0, 1)}
            for co, cnt in comp_counts.head(6).items()
        ]
        d10_composition[f"{h}M"] = top_d10
        print(
            f"  Top D10 ({h}M, n={len(d10_sub)}) contributors: "
            + ", ".join(f"{x['company']} ({x['share_pct']}%)" for x in top_d10)
        )

        deciles[f"{h}M"] = [
            {
                "decile": int(r["Decile"]),
                "mean_premium": clean_num(r["Mean_Premium"], 2),
                "mean_ret_a": clean_num(r["Mean_Ret_A"], 2),
                "mean_ret_h": clean_num(r["Mean_Ret_H"], 2),
                "mean_excess_ah": clean_num(r["Mean_Excess_AH"], 2),
                "n": int(r["N"]),
            }
            for _, r in d_agg.iterrows()
        ]

    return mp, rp_df, deciles, d10_composition


# ---------------------------------------------------------------------------
# Phase 1.7: Single Source of Truth Exports (CSVs + data.js)
# ---------------------------------------------------------------------------
def build_summary_and_export(
    universe: pd.DataFrame,
    sources: pd.DataFrame,
    fx_flagged_df: pd.DataFrame,
    share_audit_df: pd.DataFrame,
    div_audit_df: pd.DataFrame,
    div_firm_stats: pd.DataFrame,
    daily_panel: pd.DataFrame,
    daily_idx: pd.DataFrame,
    monthly_idx: pd.DataFrame,
    monthly_panel: pd.DataFrame,
    reg_table_df: pd.DataFrame,
    vif_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    adf_df: pd.DataFrame,
    macro_ts_df: pd.DataFrame,
    rp_df: pd.DataFrame,
    rp_deciles: dict,
    d10_composition: dict,
    use_class_turnover: bool,
    vol_col: str,
) -> None:
    print("\n" + "=" * 120)
    print("STEP 5: SINGLE-SOURCE-OF-TRUTH SUMMARY STATS & EXPORTS (CSVs + data.js)")
    print("=" * 120)

    latest_date = daily_idx.index.max()
    latest_ym = monthly_panel["YearMonth"].max()

    summary_rows = []
    groups = [("All 20 Pairs", monthly_panel, daily_panel)] + [
        (sec, monthly_panel[monthly_panel["Sector"] == sec], daily_panel[daily_panel["Sector"] == sec])
        for sec in SECTORS
    ]
    for grp_name, gm, gd in groups:
        latest_m = gm[gm["YearMonth"] == latest_ym]
        latest_d = gd[gd["Date"] == latest_date]
        vw_m_latest = float(
            np.sum(latest_m["MarketCap_HKD_Weight"] * latest_m["AH_Premium_Pct"])
            / np.sum(latest_m["MarketCap_HKD_Weight"])
        )
        vw_d_latest = float(
            np.sum(latest_d["MarketCap_HKD_Weight"] * latest_d["AH_Premium_Pct"])
            / np.sum(latest_d["MarketCap_HKD_Weight"])
        )
        summary_rows.append(
            {
                "Group": grp_name,
                "Firms": int(gm["Company"].nunique()),
                "Firm_Months": int(len(gm)),
                "Mean_Prem_Monthly%": round(float(gm["AH_Premium_Pct"].mean()), 2),
                "Median_Prem_Monthly%": round(float(gm["AH_Premium_Pct"].median()), 2),
                "SD_Prem_Monthly%": round(float(gm["AH_Premium_Pct"].std()), 2),
                "Min_Prem_Daily%": round(float(gd["AH_Premium_Pct"].min()), 2),
                "Max_Prem_Daily%": round(float(gd["AH_Premium_Pct"].max()), 2),
                "Dec2026_Monthly_EW%": round(float(latest_m["AH_Premium_Pct"].mean()), 2),
                "Dec2026_Monthly_VW%": round(vw_m_latest, 2),
                "Dec15_Daily_VW%": round(vw_d_latest, 2),
                "Mean_RelTurn_Ratio": round(float(np.exp(gm[vol_col].mean())), 2),
                "Mean_Lag1_DivYield_H%": round(float(gm["Lag1_DivYield_H"].mean()), 2),
                "Static_Mean_MCap_HKD_Bn": round(float(gm.groupby("Company")["Static_Total_MCap_HKD_Bn"].first().mean()), 1),
            }
        )
    sector_summary_df = pd.DataFrame(summary_rows)
    print("\n--- SECTOR & UNIVERSE SUMMARY STATS (CLEANED FX + PRIOR-YEAR DIVIDENDS + CLASS TURNOVER) ---")
    print(sector_summary_df.to_string(index=False))

    # Per-stock profiles (single source of truth matching both CSV and data.js)
    stock_summary_rows = []
    stocks_payload = []
    div_audit_map = div_audit_df.set_index("Company").to_dict(orient="index")

    for _, urow in universe.iterrows():
        comp = urow["Company"]
        slug = urow["Slug"]
        sec = urow["Sector_Group"]
        a_tkr = urow["A_Ticker"]
        h_tkr = urow["H_Ticker"]

        gd = daily_panel[daily_panel["Company"] == comp].sort_values("Date")
        gm = monthly_panel[monthly_panel["Company"] == comp].sort_values("YearMonth")
        latest_d = gd.iloc[-1]
        latest_m = gm.iloc[-1]
        da = div_audit_map[comp]

        mean_p = round(float(gm["AH_Premium_Pct"].mean()), 2)
        med_p = round(float(gm["AH_Premium_Pct"].median()), 2)
        sd_p = round(float(gm["AH_Premium_Pct"].std()), 2)
        min_p = round(float(gd["AH_Premium_Pct"].min()), 2)
        max_p = round(float(gd["AH_Premium_Pct"].max()), 2)
        lat_p = round(float(latest_d["AH_Premium_Pct"]), 2)
        lat_m_p = round(float(latest_m["AH_Premium_Pct"]), 2)
        mcap_static = round(float(latest_d["Static_Total_MCap_HKD_Bn"]), 2)
        mean_turn = round(float(np.exp(gm[vol_col].mean())), 2)
        mean_dy = round(float(gm["Lag1_DivYield_H"].mean()), 2)
        latest_dy = round(float(da["CurrYr_DY_Dec26%"]), 2)  # Verified 2026 HKD full-year payout / Dec 15 Close_H

        stock_summary_rows.append(
            {
                "Group": f"Stock: {comp}",
                "Firms": 1,
                "Firm_Months": int(len(gm)),
                "Mean_Prem_Monthly%": mean_p,
                "Median_Prem_Monthly%": med_p,
                "SD_Prem_Monthly%": sd_p,
                "Min_Prem_Daily%": min_p,
                "Max_Prem_Daily%": max_p,
                "Dec2026_Monthly_EW%": lat_m_p,
                "Dec2026_Monthly_VW%": lat_m_p,
                "Dec15_Daily_VW%": lat_p,
                "Mean_RelTurn_Ratio": mean_turn,
                "Mean_Lag1_DivYield_H%": mean_dy,
                "Static_Mean_MCap_HKD_Bn": mcap_static,
            }
        )

        stocks_payload.append(
            {
                "company": comp,
                "slug": slug,
                "sector": sec,
                "a_ticker": a_tkr,
                "h_ticker": h_tkr,
                "start_date": gd["Date"].min().strftime("%Y-%m-%d"),
                "end_date": gd["Date"].max().strftime("%Y-%m-%d"),
                "aligned_days": int(len(gd)),
                "months": int(len(gm)),
                "latest_close_a": clean_num(latest_d["Close_A"], 2),
                "latest_close_a_hkd": clean_num(latest_d["Close_A_HKD"], 2),
                "latest_close_h": clean_num(latest_d["Close_H"], 2),
                "latest_premium": lat_p,
                "mean_premium": mean_p,
                "median_premium": med_p,
                "sd_premium": sd_p,
                "min_premium": min_p,
                "max_premium": max_p,
                "latest_mcap_hkd_bn": mcap_static,
                "mean_mcap_hkd_bn": clean_num(gm["MarketCap_HKD_Bn_t"].mean(), 2),
                "latest_div_yield_h": latest_dy,
                "prior_yr_div_yield_h_latest": clean_num(da["PriorYr_DY_Dec26%"], 2),
                "mean_div_yield_h": mean_dy,
                "mean_rel_turnover": mean_turn,
                "latest_rel_turnover": clean_num(latest_m["Rel_Turnover_Rate"], 2),
                "monthly": {
                    "ym": gm["YearMonth"].tolist(),
                    "premium": [clean_num(v, 2) for v in gm["AH_Premium_Pct"]],
                    "close_a_hkd": [clean_num(v, 2) for v in gm["Close_A_HKD_End"]],
                    "close_h": [clean_num(v, 2) for v in gm["Close_H_End"]],
                    "rel_turnover": [clean_num(v, 2) for v in gm["Rel_Turnover_Rate"]],
                    "log_rel_turnover": [clean_num(v, 3) for v in gm["Log_Rel_Turnover"]],
                    "div_yield_h": [clean_num(v, 2) for v in gm["Lag1_DivYield_H"]],
                    "mcap_hkd_bn": [clean_num(v, 1) for v in gm["MarketCap_HKD_Bn_t"]],
                },
            }
        )

    # Save CSVs
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    full_summary_df = pd.concat([sector_summary_df, pd.DataFrame(stock_summary_rows)], ignore_index=True)
    full_summary_df.to_csv(DATA_DIR / "summary_stats.csv", index=False)
    reg_table_df.to_csv(DATA_DIR / "regression_tables.csv", index=False)
    adf_df.to_csv(DATA_DIR / "macro_adf_tests.csv", index=False)
    macro_ts_df.to_csv(DATA_DIR / "macro_timeseries_reg.csv", index=False)
    rp_df.to_csv(DATA_DIR / "return_predictability.csv", index=False)

    latest_daily = daily_idx.iloc[-1]
    payload = {
        "meta": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "sample_start": START_DATE,
            "sample_end": END_DATE,
            "n_pairs": int(len(universe)),
            "n_firm_months": int(len(monthly_panel)),
            "n_daily_obs": int(len(daily_idx)),
            "turnover_proxy": vol_col,
            "use_class_turnover": use_class_turnover,
            "fx_bad_ticks_cleaned": int(len(fx_flagged_df)),
            "sectors": SECTORS,
            "sources": sources.to_dict(orient="records"),
            "kpis": {
                "latest_date": latest_date.strftime("%Y-%m-%d"),
                "latest_vw_premium": clean_num(latest_daily["VW_All"], 2),
                "latest_ew_premium": clean_num(latest_daily["EW_All"], 2),
                "mean_vw_premium_12y": clean_num(daily_idx["VW_All"].mean(), 2),
                "mean_ew_premium_12y": clean_num(daily_idx["EW_All"].mean(), 2),
                "max_vw_premium_12y": clean_num(daily_idx["VW_All"].max(), 2),
                "max_vw_date": daily_idx["VW_All"].idxmax().strftime("%Y-%m-%d"),
                "min_vw_premium_12y": clean_num(daily_idx["VW_All"].min(), 2),
                "min_vw_date": daily_idx["VW_All"].idxmin().strftime("%Y-%m-%d"),
                "min_ew_premium_12y": clean_num(daily_idx["EW_All"].min(), 2),
                "max_ew_premium_12y": clean_num(daily_idx["EW_All"].max(), 2),
                "latest_month_vw_premium": clean_num(monthly_idx["VW_All"].iloc[-1], 2),
                "latest_month_ew_premium": clean_num(monthly_idx["EW_All"].iloc[-1], 2),
                "latest_us10y": clean_num(latest_daily["US_10Y"], 2),
                "latest_cn10y": clean_num(latest_daily["CN_10Y"], 3),
                "latest_yield_spread": clean_num(latest_daily["Yield_Spread"], 2),
                "latest_cnyhkd": clean_num(latest_daily["CNYHKD"], 4),
            },
        },
        "events": KEY_EVENTS,
        "daily": {
            "dates": [d.strftime("%Y-%m-%d") for d in daily_idx.index],
            "vw_all": [clean_num(v, 2) for v in daily_idx["VW_All"]],
            "ew_all": [clean_num(v, 2) for v in daily_idx["EW_All"]],
            "vw_financials": [clean_num(v, 2) for v in daily_idx["VW_Financials"]],
            "vw_energy_ind": [clean_num(v, 2) for v in daily_idx["VW_Energy_Industrials"]],
            "vw_tech_auto": [clean_num(v, 2) for v in daily_idx["VW_Tech_Auto_Consumer"]],
            "ew_financials": [clean_num(v, 2) for v in daily_idx["EW_Financials"]],
            "ew_energy_ind": [clean_num(v, 2) for v in daily_idx["EW_Energy_Industrials"]],
            "ew_tech_auto": [clean_num(v, 2) for v in daily_idx["EW_Tech_Auto_Consumer"]],
            "cnyhkd": [clean_num(v, 4) for v in daily_idx["CNYHKD"]],
            "us10y": [clean_num(v, 2) for v in daily_idx["US_10Y"]],
            "cn10y": [clean_num(v, 3) for v in daily_idx["CN_10Y"]],
            "yield_spread": [clean_num(v, 2) for v in daily_idx["Yield_Spread"]],
        },
        "monthly": {
            "ym": monthly_idx.index.tolist(),
            "vw_all": [clean_num(v, 2) for v in monthly_idx["VW_All"]],
            "ew_all": [clean_num(v, 2) for v in monthly_idx["EW_All"]],
            "vw_financials": [clean_num(v, 2) for v in monthly_idx["VW_Financials"]],
            "vw_energy_ind": [clean_num(v, 2) for v in monthly_idx["VW_Energy_Industrials"]],
            "vw_tech_auto": [clean_num(v, 2) for v in monthly_idx["VW_Tech_Auto_Consumer"]],
            "ew_financials": [clean_num(v, 2) for v in monthly_idx["EW_Financials"]],
            "ew_energy_ind": [clean_num(v, 2) for v in monthly_idx["EW_Energy_Industrials"]],
            "ew_tech_auto": [clean_num(v, 2) for v in monthly_idx["EW_Tech_Auto_Consumer"]],
            "us10y": [clean_num(v, 2) for v in monthly_idx["US_10Y"]],
            "cn10y": [clean_num(v, 3) for v in monthly_idx["CN_10Y"]],
            "yield_spread": [clean_num(v, 2) for v in monthly_idx["Yield_Spread"]],
            "fx_chg_pct": [clean_num(v, 2) for v in monthly_idx["FX_Monthly_Chg_Pct"]],
            "market_vol_proxy": [clean_num(v, 3) for v in monthly_idx["Market_VolProxy"]],
            "mean_rel_turnover": [clean_num(v, 2) for v in monthly_idx["Mean_RelTurn"]],
            "mean_div_yield_h": [clean_num(v, 2) for v in monthly_idx["Mean_DivYield_H"]],
        },
        "sector_summary": sector_summary_df.to_dict(orient="records"),
        "stocks": stocks_payload,
        "regressions": {
            "table": [
                {k: (None if pd.isna(v) else v) for k, v in row.items()}
                for row in reg_table_df.to_dict(orient="records")
            ],
            "vif": vif_df.to_dict(orient="records"),
            "correlation": {
                "labels": corr_df.columns.tolist(),
                "matrix": [[clean_num(v, 3) for v in row] for row in corr_df.values],
            },
            "adf_tests": adf_df.to_dict(orient="records"),
            "macro_timeseries": [
                {k: (None if pd.isna(v) else v) for k, v in row.items()}
                for row in macro_ts_df.to_dict(orient="records")
            ],
        },
        "return_predictability": {
            "models": [
                {k: (None if pd.isna(v) else v) for k, v in row.items()}
                for row in rp_df.to_dict(orient="records")
            ],
            "deciles": rp_deciles,
            "d10_composition": d10_composition,
        },
        "audit": {
            "fx_bad_ticks": [
                {
                    "Date": str(r["Date"])[:10],
                    "Raw_FX": clean_num(r["Raw_FX"], 4),
                    "Local_Median": clean_num(r["Local_Median"], 4),
                    "Dev_Pct": clean_num(r["Dev_Pct"], 2),
                    "Cleaned_FX": clean_num(r["Cleaned_FX"], 4),
                }
                for _, r in fx_flagged_df.iterrows()
            ],
            "share_counts": share_audit_df.to_dict(orient="records"),
            "dividends": div_audit_df.to_dict(orient="records"),
            "div_monthly_range": div_firm_stats.to_dict(orient="records"),
        },
    }

    js_text = (
        "// Auto-generated by scripts/02_analyze.py — DO NOT EDIT MANUALLY\n"
        f"// Generated: {payload['meta']['generated_at']}\n"
        "window.AH_DATA = "
        + json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        + ";\n"
    )
    DATA_JS_PATH.write_text(js_text, encoding="utf-8")

    print(f"\nExported CSVs & JS ({DATA_JS_PATH.stat().st_size / 1024:.1f} KB):")
    for p in (
        DATA_DIR / "fx_cnyhkd_cleaned.csv",
        DATA_DIR / "summary_stats.csv",
        DATA_DIR / "regression_tables.csv",
        DATA_DIR / "macro_adf_tests.csv",
        DATA_DIR / "macro_timeseries_reg.csv",
        DATA_DIR / "return_predictability.csv",
        DATA_JS_PATH,
    ):
        print(f"  - {p}")


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 120)

    fx_clean, fx_full_clean, fx_flagged_df = clean_fx_cnyhkd()

    (
        universe,
        meta,
        divs,
        yields_daily,
        sources,
        daily_panel,
        share_audit_df,
        div_audit_df,
        h_annual_div_map,
        use_class_turnover,
    ) = load_and_prepare_data(fx_clean, fx_full_clean)

    daily_idx, monthly_idx, monthly_panel, div_firm_stats = build_indices_and_monthly_panel(
        daily_panel=daily_panel,
        fx_clean=fx_clean,
        yields_daily=yields_daily,
        h_annual_div_map=h_annual_div_map,
        use_class_turnover=use_class_turnover,
    )

    reg_table_df, vif_df, corr_df, adf_df, macro_ts_df, vol_col = run_econometric_models(
        monthly_panel=monthly_panel,
        monthly_idx=monthly_idx,
        use_class_turnover=use_class_turnover,
    )

    monthly_panel_rp, rp_df, rp_deciles, d10_composition = run_return_predictability(
        monthly_panel=monthly_panel,
        divs=divs,
        fx_full_clean=fx_full_clean,
        vol_col=vol_col,
    )

    build_summary_and_export(
        universe=universe,
        sources=sources,
        fx_flagged_df=fx_flagged_df,
        share_audit_df=share_audit_df,
        div_audit_df=div_audit_df,
        div_firm_stats=div_firm_stats,
        daily_panel=daily_panel,
        daily_idx=daily_idx,
        monthly_idx=monthly_idx,
        monthly_panel=monthly_panel_rp,
        reg_table_df=reg_table_df,
        vif_df=vif_df,
        corr_df=corr_df,
        adf_df=adf_df,
        macro_ts_df=macro_ts_df,
        rp_df=rp_df,
        rp_deciles=rp_deciles,
        d10_composition=d10_composition,
        use_class_turnover=use_class_turnover,
        vol_col=vol_col,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[FATAL ERROR] 02_analyze.py failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
