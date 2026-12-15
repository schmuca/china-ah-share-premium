"""
02_analyze.py
=============
Offline econometric analysis, index construction, return-predictability tests,
macro time-series HAC regression, and dashboard payload export for the 20-stock
China A-H Share Premium project.

Reads strictly from data/raw/ (ZERO network calls).

Econometric anti-endogeneity safeguards:
  1. Uses pure price-free share-volume ratio `Log_Rel_Share_Vol = log(Sum_Vol_A / Sum_Vol_H)`
     so relative A/H prices do not mechanically enter the liquidity regressor.
  2. Lags `Log_MarketCap_HKD` and `DivYield_H` by 1 month (t-1, within firm) in
     Models 1-4 so contemporaneous H-share price shocks do not mechanically
     correlate with P_H in the denominator of AH_Premium_Pct.
  3. Estimates a market-level monthly time-series regression with Newey-West HAC
     standard errors (maxlags=6).
  4. Tests 3M and 6M return predictability with firm-clustered SEs across pooled,
     Month-FE, Two-Way-FE, and strictly non-overlapping (quarterly / semi-annual)
     robustness samples.

Outputs:
  - data/summary_stats.csv
  - data/regression_tables.csv
  - data/macro_timeseries_reg.csv
  - data/return_predictability.csv
  - data.js  (window.AH_DATA = {...}; for offline index.html dashboard)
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
DIV_AUDIT_THRESHOLD_PP = 1.5

SECTORS = ["Financials", "Energy/Industrials", "Tech/Auto/Consumer"]

KEY_EVENTS = [
    {"date": "2015-06-12", "label": "2015 A-Share Peak & Crash", "short": "2015 Crash"},
    {"date": "2016-12-05", "label": "Shenzhen-HK Stock Connect Launch", "short": "SZ-HK Connect"},
    {"date": "2018-06-13", "label": "US-China Trade War / ZTE Shock", "short": "Trade War"},
    {"date": "2020-07-16", "label": "SMIC STAR IPO & Post-COVID Rally", "short": "SMIC IPO"},
    {"date": "2022-10-31", "label": "Oct 2022 HK Capitulation & Fed Hikes", "short": "2022 HK Trough"},
    {"date": "2024-09-24", "label": "Sep 2024 PBOC/Politburo Stimulus", "short": "2024 Stimulus"},
    {"date": "2026-12-15", "label": "CN 10Y Hits 1.50% Record Low", "short": "CN10Y 1.50%"},
]


# ---------------------------------------------------------------------------
# Statistical Helpers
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


def fit_clustered_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    cluster_col: str = "Company",
    add_const: bool = True,
):
    """Fit pooled OLS with firm-clustered standard errors."""
    sub = df[[y_col, cluster_col] + x_cols].dropna().copy()
    y = sub[y_col].astype(float)
    X = sub[x_cols].astype(float)
    if add_const:
        X = sm.add_constant(X, has_constant="add")
    res = sm.OLS(y, X).fit(
        cov_type="cluster",
        cov_kwds={"groups": sub[cluster_col], "use_correction": True},
    )
    return res, sub


def fit_within_fe_clustered(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    entity_col: str | None = "Company",
    time_col: str | None = None,
    cluster_col: str = "Company",
) -> dict:
    """
    Exact Fixed-Effects (within) OLS estimator with Stata-compatible firm-clustered
    standard errors (equivalent to `xtreg, fe vce(cluster firm)` / `reghdfe`).
    """
    base_cols = [c for c in (y_col, entity_col, cluster_col, time_col) if c is not None]
    cols_needed = list(dict.fromkeys(base_cols + x_cols))
    sub = df[cols_needed].dropna().copy()
    n_obs = len(sub)
    groups = sub[cluster_col].values
    unique_clusters = np.unique(groups)
    n_clusters = len(unique_clusters)

    if time_col is None:
        y_raw = sub[y_col].astype(float)
        X_raw = sub[x_cols].astype(float)
        y_dm = y_raw - y_raw.groupby(sub[entity_col]).transform("mean")
        X_dm = X_raw - X_raw.groupby(sub[entity_col]).transform("mean")
        n_fe_absorbed = sub[entity_col].nunique()
    elif entity_col is None:
        y_raw = sub[y_col].astype(float)
        X_raw = sub[x_cols].astype(float)
        y_dm = y_raw - y_raw.groupby(sub[time_col]).transform("mean")
        X_dm = X_raw - X_raw.groupby(sub[time_col]).transform("mean")
        n_fe_absorbed = sub[time_col].nunique()
    else:
        fe_dummies = pd.concat(
            [
                pd.get_dummies(sub[entity_col], prefix="ent", drop_first=False, dtype=float),
                pd.get_dummies(sub[time_col], prefix="tm", drop_first=True, dtype=float),
            ],
            axis=1,
        )
        Z = fe_dummies.values
        y_raw = sub[y_col].astype(float)
        X_raw = sub[x_cols].astype(float)
        coef_y, _, _, _ = np.linalg.lstsq(Z, y_raw.values, rcond=None)
        y_dm = pd.Series(y_raw.values - Z @ coef_y, index=sub.index)
        X_dm_vals = np.empty_like(X_raw.values)
        for j in range(X_raw.shape[1]):
            coef_x, _, _, _ = np.linalg.lstsq(Z, X_raw.values[:, j], rcond=None)
            X_dm_vals[:, j] = X_raw.values[:, j] - Z @ coef_x
        X_dm = pd.DataFrame(X_dm_vals, index=sub.index, columns=x_cols)
        n_fe_absorbed = fe_dummies.shape[1]

    X_mat = X_dm.values
    y_vec = y_dm.values
    k_slopes = X_mat.shape[1]

    XtX_inv = np.linalg.inv(X_mat.T @ X_mat)
    beta = XtX_inv @ (X_mat.T @ y_vec)
    resid = y_vec - X_mat @ beta

    tss_within = float(np.sum(y_vec ** 2))
    rss = float(np.sum(resid ** 2))
    r2_within = 1.0 - rss / tss_within if tss_within > 0 else np.nan

    y_centered = sub[y_col].astype(float).values - float(sub[y_col].mean())
    tss_total = float(np.sum(y_centered ** 2))
    r2_overall = 1.0 - rss / tss_total if tss_total > 0 else np.nan
    df_resid_lsdv = n_obs - k_slopes - n_fe_absorbed
    r2_adj = 1.0 - (1.0 - r2_overall) * (n_obs - 1) / df_resid_lsdv if df_resid_lsdv > 0 else np.nan

    meat = np.zeros((k_slopes, k_slopes), dtype=float)
    for g in unique_clusters:
        mask = groups == g
        Xg = X_mat[mask]
        eg = resid[mask]
        score_g = Xg.T @ eg
        meat += np.outer(score_g, score_g)

    df_denom = max(n_obs - k_slopes - n_fe_absorbed, 1)
    scale = (n_clusters / (n_clusters - 1)) * ((n_obs - 1) / df_denom)
    vcov = scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.diag(vcov))
    t_stats = beta / se
    p_vals = 2.0 * sp_stats.t.sf(np.abs(t_stats), df=n_clusters - 1)

    return {
        "params": dict(zip(x_cols, beta)),
        "bse": dict(zip(x_cols, se)),
        "tvalues": dict(zip(x_cols, t_stats)),
        "pvalues": dict(zip(x_cols, p_vals)),
        "nobs": n_obs,
        "n_clusters": n_clusters,
        "r2_within": r2_within,
        "r2_overall": r2_overall,
        "r2_adj": r2_adj,
        "fe_absorbed": n_fe_absorbed,
    }


# ---------------------------------------------------------------------------
# Step 1: Load Raw Data & Build Daily Panel + Audits
# ---------------------------------------------------------------------------
def load_and_prepare_data():
    print("=" * 118)
    print("STEP 1: LOADING RAW DATA FROM data/raw/ (ZERO NETWORK CALLS)")
    print("=" * 118)

    universe = pd.read_csv(DATA_RAW_DIR / "universe.csv")
    meta = pd.read_csv(DATA_RAW_DIR / "ticker_metadata.csv")
    divs = pd.read_csv(DATA_RAW_DIR / "dividends_history.csv", parse_dates=["Date"])
    fx = pd.read_csv(DATA_RAW_DIR / "fx_cnyhkd.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    us10y = pd.read_csv(DATA_RAW_DIR / "us_10y_eastmoney_emg00001310.csv", parse_dates=["Date"])
    cn10y = pd.read_csv(DATA_RAW_DIR / "cn_10y_chinabond_eastmoney_emm00166466.csv", parse_dates=["Date"])
    sources = pd.read_csv(DATA_RAW_DIR / "data_sources.csv")

    # 1a. Business-day Sovereign Yield Spread (US 10Y - CN 10Y, ffill <= 5 bdays)
    bcal = pd.date_range(START_DATE, END_DATE, freq="B")
    us_s = us10y.set_index("Date")["US_10Y_Yield"].sort_index()
    cn_s = cn10y.set_index("Date")["CN_10Y_Yield"].sort_index()

    yields_daily = pd.DataFrame(index=bcal)
    yields_daily.index.name = "Date"
    yields_daily["US_10Y"] = us_s.reindex(bcal).ffill(limit=5).bfill(limit=2)
    yields_daily["CN_10Y"] = cn_s.reindex(bcal).ffill(limit=5).bfill(limit=2)
    yields_daily["Yield_Spread"] = yields_daily["US_10Y"] - yields_daily["CN_10Y"]

    print(
        f"Sovereign Yields (ffill<=5 bdays): {yields_daily['Yield_Spread'].notna().sum()} / {len(yields_daily)} bdays valid; "
        f"US 10Y latest={yields_daily['US_10Y'].dropna().iloc[-1]:.2f}%, "
        f"CN 10Y latest={yields_daily['CN_10Y'].dropna().iloc[-1]:.4f}%, "
        f"Spread latest={yields_daily['Yield_Spread'].dropna().iloc[-1]:+.2f}pp"
    )

    fx_close = fx["Close"].dropna().sort_index()
    fx_full = fx_close.reindex(pd.date_range("2014-01-01", END_DATE, freq="D")).ffill().bfill()

    h_meta = meta[meta["Share_Class"] == "H"].set_index("Company")
    a_meta = meta[meta["Share_Class"] == "A"].set_index("Company")
    latest_cnyhkd = float(fx_close.iloc[-1])

    daily_frames: list[pd.DataFrame] = []
    mcap_audit_rows: list[dict] = []
    div_audit_rows: list[dict] = []

    full_cal_2014 = pd.date_range("2014-01-01", END_DATE, freq="D")

    for _, urow in universe.iterrows():
        comp = urow["Company"]
        slug = urow["Slug"]
        sector = urow["Sector_Group"]
        a_tkr = urow["A_Ticker"]
        h_tkr = urow["H_Ticker"]

        df = pd.read_csv(PAIRS_ALIGNED_DIR / f"{slug}.csv", parse_dates=["Date"]).set_index("Date").sort_index()

        # MarketCap_HKD_t
        hm = h_meta.loc[comp]
        am = a_meta.loc[comp]
        mcap_raw = float(hm["Market_Cap"])
        mcap_ccy = str(hm["Currency"])
        if mcap_ccy == "HKD":
            mcap_latest_hkd = mcap_raw
            converted_flag = "No (already HKD)"
        elif mcap_ccy == "CNY":
            mcap_latest_hkd = mcap_raw * latest_cnyhkd
            converted_flag = f"Yes (CNY*{latest_cnyhkd:.4f})"
        else:
            raise RuntimeError(f"Unexpected Market_Cap currency '{mcap_ccy}' for {h_tkr}")

        latest_close_h = float(df["Close_H"].iloc[-1])
        df["MarketCap_HKD"] = mcap_latest_hkd * (df["Close_H"] / latest_close_h)

        implied_shares_b = (mcap_latest_hkd / latest_close_h) / 1e9
        meta_sum_shares_b = (float(am["Shares_Outstanding"]) + float(hm["Shares_Outstanding"])) / 1e9
        mcap_audit_rows.append(
            {
                "Company": comp,
                "H_Ticker": h_tkr,
                "Sector": sector,
                "Meta_Ccy": mcap_ccy,
                "Converted": converted_flag,
                "Latest_Close_H": round(latest_close_h, 3),
                "MarketCap_HKD_Bn": round(mcap_latest_hkd / 1e9, 2),
                "Implied_Sh_Bn": round(implied_shares_b, 2),
                "Meta_AplusH_Sh_Bn": round(meta_sum_shares_b, 2),
            }
        )

        # Rolling trailing 12-month H-share dividend yield (DivYield_H_t, in %)
        h_divs = divs[divs["Ticker"] == h_tkr].groupby("Date")["Dividend"].sum()
        h_div_daily = h_divs.reindex(full_cal_2014, fill_value=0.0)
        ttm_div_h = h_div_daily.rolling("365D").sum()
        df["TTM_Div_H_HKD"] = ttm_div_h.reindex(df.index)
        df["DivYield_H"] = (df["TTM_Div_H_HKD"] / df["Close_H"]) * 100.0

        calc_dy_latest = float(df["DivYield_H"].iloc[-1])
        meta_trail_dy = float(hm["Trailing_Annual_Div_Yield"]) * 100.0
        meta_yf_dy = float(hm["Dividend_Yield_Yahoo"])
        diff_vs_trail = calc_dy_latest - meta_trail_dy
        diff_vs_yf = calc_dy_latest - meta_yf_dy
        div_audit_rows.append(
            {
                "Company": comp,
                "H_Ticker": h_tkr,
                "TTM_Div_HKD": round(float(df["TTM_Div_H_HKD"].iloc[-1]), 4),
                "Close_H": round(latest_close_h, 3),
                "Calc_DivYield_H%": round(calc_dy_latest, 2),
                "Meta_Trail_DY%": round(meta_trail_dy, 2),
                "Diff_vs_Trail_pp": round(diff_vs_trail, 2),
                "Trail_Flag": "FLAG (>1.5pp)" if abs(diff_vs_trail) > DIV_AUDIT_THRESHOLD_PP else "OK",
                "Meta_YF_DY%": round(meta_yf_dy, 2),
                "Diff_vs_YF_pp": round(diff_vs_yf, 2),
                "YF_Flag": "FLAG (>1.5pp)" if abs(diff_vs_yf) > DIV_AUDIT_THRESHOLD_PP else "OK",
            }
        )

        # Pure share-volume ratio & value turnover (value turnover retained for descriptive stats only)
        df["Value_A_HKD"] = df["Close_A"] * df["CNYHKD"] * df["Volume_A"]
        df["Value_H_HKD"] = df["Close_H"] * df["Volume_H"]
        df["Rel_Share_Vol"] = df["Volume_A"].replace(0, np.nan) / df["Volume_H"].replace(0, np.nan)
        df["Relative_Turnover_Val"] = df["Value_A_HKD"].replace(0, np.nan) / df["Value_H_HKD"].replace(0, np.nan)

        df["Company"] = comp
        df["Slug"] = slug
        df["Sector"] = sector
        df["A_Ticker"] = a_tkr
        df["H_Ticker"] = h_tkr
        df["Close_A_HKD"] = df["Close_A"] * df["CNYHKD"]

        df["US_10Y"] = yields_daily["US_10Y"].reindex(df.index)
        df["CN_10Y"] = yields_daily["CN_10Y"].reindex(df.index)
        df["Yield_Spread"] = yields_daily["Yield_Spread"].reindex(df.index)

        daily_frames.append(df.reset_index())

    daily_panel = pd.concat(daily_frames, ignore_index=True)
    mcap_audit_df = pd.DataFrame(mcap_audit_rows)
    div_audit_df = pd.DataFrame(div_audit_rows)

    print(
        f"Audits verified: 20/20 H-share MarketCaps in HKD; "
        f"{(div_audit_df['Trail_Flag'] != 'OK').sum()}/20 flagged vs Yahoo CNY-mismatched trailingAnnualDividendYield, "
        f"{(div_audit_df['YF_Flag'] != 'OK').sum()}/20 flagged vs HKD Dividend_Yield_Yahoo."
    )

    return (
        universe,
        meta,
        divs,
        fx_close,
        fx_full,
        yields_daily,
        sources,
        daily_panel,
        mcap_audit_df,
        div_audit_df,
    )


# ---------------------------------------------------------------------------
# Step 2: Monthly Panel & Daily/Monthly Indices (with Price-Free Volume & t-1 Lags)
# ---------------------------------------------------------------------------
def build_indices_and_monthly_panel(
    daily_panel: pd.DataFrame,
    fx_close: pd.Series,
    yields_daily: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 118)
    print("STEP 2: CONSTRUCTING DAILY & MONTHLY INDICES AND MONTHLY PANEL (WITH PRICE-FREE VOLUME & t-1 LAGS)")
    print("=" * 118)

    def calc_weighted_group(g: pd.DataFrame) -> pd.Series:
        w = g["MarketCap_HKD"].values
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

    daily_idx["CNYHKD"] = fx_close.reindex(daily_idx.index)
    daily_idx["US_10Y"] = yields_daily["US_10Y"].reindex(daily_idx.index)
    daily_idx["CN_10Y"] = yields_daily["CN_10Y"].reindex(daily_idx.index)
    daily_idx["Yield_Spread"] = yields_daily["Yield_Spread"].reindex(daily_idx.index)

    # Monthly FX % Change & Monthly Macro
    fx_m_end = fx_close.resample("ME").last()
    fx_m_first = fx_close.resample("ME").first()
    fx_m_chg = fx_m_end.pct_change() * 100.0
    fx_m_chg.iloc[0] = (fx_m_end.iloc[0] / fx_m_first.iloc[0] - 1.0) * 100.0
    fx_m_chg.index = fx_m_chg.index.strftime("%Y-%m")

    yields_m_mean = yields_daily[["US_10Y", "CN_10Y", "Yield_Spread"]].resample("ME").mean()
    yields_m_mean.index = yields_m_mean.index.strftime("%Y-%m")

    # Monthly Firm Panel
    dp = daily_panel.copy()
    dp["YearMonth"] = dp["Date"].dt.strftime("%Y-%m")

    monthly_rows: list[dict] = []
    for (comp, ym), g in dp.groupby(["Company", "YearMonth"], sort=True):
        g = g.sort_values("Date")
        sum_vol_a = float(g["Volume_A"].sum())
        sum_vol_h = float(g["Volume_H"].sum())
        sum_val_a = float(g["Value_A_HKD"].sum())
        sum_val_h = float(g["Value_H_HKD"].sum())

        # Pure price-free share-volume ratio: log(Sum_Vol_A / Sum_Vol_H)
        log_rel_share_vol = float(np.log(sum_vol_a / sum_vol_h)) if (sum_vol_a > 0 and sum_vol_h > 0) else np.nan
        rel_share_vol = (sum_vol_a / sum_vol_h) if sum_vol_h > 0 else np.nan
        rel_turn_val = (sum_val_a / sum_val_h) if sum_val_h > 0 else np.nan

        mcap_end = float(g["MarketCap_HKD"].iloc[-1])
        log_mcap = float(np.log(mcap_end / 1e9))  # log(MarketCap in HKD Billions)

        monthly_rows.append(
            {
                "YearMonth": ym,
                "Month_End_Date": g["Date"].iloc[-1],
                "Company": comp,
                "Slug": g["Slug"].iloc[0],
                "Sector": g["Sector"].iloc[0],
                "A_Ticker": g["A_Ticker"].iloc[0],
                "H_Ticker": g["H_Ticker"].iloc[0],
                "Trading_Days": len(g),
                "AH_Premium_Pct": float(g["AH_Premium_Pct"].mean()),
                "AH_Premium_End": float(g["AH_Premium_Pct"].iloc[-1]),
                "Close_A_End": float(g["Close_A"].iloc[-1]),
                "Close_H_End": float(g["Close_H"].iloc[-1]),
                "Close_A_HKD_End": float(g["Close_A_HKD"].iloc[-1]),
                "CNYHKD_End": float(g["CNYHKD"].iloc[-1]),
                "Sum_Vol_A": sum_vol_a,
                "Sum_Vol_H": sum_vol_h,
                "Rel_Share_Vol": rel_share_vol,
                "Log_Rel_Share_Vol": log_rel_share_vol,
                "Rel_Turnover_Val": rel_turn_val,
                "MarketCap_HKD": mcap_end,
                "MarketCap_HKD_Bn": mcap_end / 1e9,
                "Log_MarketCap_HKD": log_mcap,
                "DivYield_H": float(g["DivYield_H"].iloc[-1]),
                "US_10Y": float(yields_m_mean.loc[ym, "US_10Y"]),
                "CN_10Y": float(yields_m_mean.loc[ym, "CN_10Y"]),
                "Yield_Spread": float(yields_m_mean.loc[ym, "Yield_Spread"]),
                "FX_Monthly_Chg_Pct": float(fx_m_chg.loc[ym]),
            }
        )

    monthly_panel = pd.DataFrame(monthly_rows).sort_values(["Company", "YearMonth"]).reset_index(drop=True)

    # Strictly within-firm 1-month lags for MarketCap and DivYield_H (anti-endogeneity)
    # Verify consecutive month gap == 1 before assigning lag so any trading halt gap isn't mis-lagged
    monthly_panel["YM_Period"] = pd.PeriodIndex(monthly_panel["YearMonth"], freq="M")
    prev_period = monthly_panel.groupby("Company")["YM_Period"].shift(1)
    is_consec = (monthly_panel["YM_Period"] - prev_period).apply(
        lambda x: x.n == 1 if pd.notna(x) else False
    )
    monthly_panel["Lag1_Log_MarketCap_HKD"] = np.where(
        is_consec, monthly_panel.groupby("Company")["Log_MarketCap_HKD"].shift(1), np.nan
    )
    monthly_panel["Lag1_DivYield_H"] = np.where(
        is_consec, monthly_panel.groupby("Company")["DivYield_H"].shift(1), np.nan
    )

    # Sector dummies (Financials baseline)
    monthly_panel["Sec_Energy_Ind"] = (monthly_panel["Sector"] == "Energy/Industrials").astype(float)
    monthly_panel["Sec_Tech_Auto_Cons"] = (monthly_panel["Sector"] == "Tech/Auto/Consumer").astype(float)

    # Monthly Indices
    def calc_m_idx(g: pd.DataFrame) -> pd.Series:
        w = g["MarketCap_HKD"].values
        p = g["AH_Premium_Pct"].values
        valid_lrv = g["Log_Rel_Share_Vol"].dropna()
        # Scale-invariant market-level log relative share volume (cross-sectional mean of firm log share-vol ratios)
        mkt_log_rel_vol = float(valid_lrv.mean()) if len(valid_lrv) > 0 else np.nan
        return pd.Series(
            {
                "VW": float(np.sum(w * p) / np.sum(w)),
                "EW": float(np.mean(p)),
                "Market_Log_Rel_Share_Vol": mkt_log_rel_vol,
                "Mean_RelShareVol": float(np.exp(mkt_log_rel_vol)) if pd.notna(mkt_log_rel_vol) else np.nan,
                "Mean_DivYield_H": float(g["DivYield_H"].mean()),
                "N": len(g),
            }
        )

    m_all = monthly_panel.groupby("YearMonth").apply(calc_m_idx, include_groups=False)
    m_sec = monthly_panel.groupby(["YearMonth", "Sector"]).apply(calc_m_idx, include_groups=False).unstack("Sector")

    monthly_idx = pd.DataFrame(index=m_all.index)
    monthly_idx["VW_All"] = m_all["VW"]
    monthly_idx["EW_All"] = m_all["EW"]
    monthly_idx["Market_Log_Rel_Share_Vol"] = m_all["Market_Log_Rel_Share_Vol"]
    monthly_idx["Mean_RelShareVol"] = m_all["Mean_RelShareVol"]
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

    print(
        f"Monthly panel: {len(monthly_panel)} firm-months total; "
        f"{monthly_panel['Lag1_Log_MarketCap_HKD'].notna().sum()} with valid t-1 lags "
        f"(drops first listing month per firm = 20 obs)."
    )
    return daily_idx, monthly_idx, monthly_panel


# ---------------------------------------------------------------------------
# Step 3: Econometric Models (4 Nested Panel OLS + VIFs + Macro HAC TS Reg)
# ---------------------------------------------------------------------------
def run_econometric_models(monthly_panel: pd.DataFrame, monthly_idx: pd.DataFrame):
    print("\n" + "=" * 118)
    print("STEP 3A: NESTED PANEL OLS REGRESSIONS (PRICE-FREE Log_Rel_Share_Vol & t-1 LAGGED MarketCap / DivYield_H)")
    print("=" * 118)

    all_reg_vars = [
        "AH_Premium_Pct",
        "Log_Rel_Share_Vol",
        "Lag1_Log_MarketCap_HKD",
        "Lag1_DivYield_H",
        "Sec_Energy_Ind",
        "Sec_Tech_Auto_Cons",
        "Yield_Spread",
        "FX_Monthly_Chg_Pct",
    ]
    sample = monthly_panel.dropna(subset=all_reg_vars).copy()

    m1_vars = ["Log_Rel_Share_Vol", "Lag1_Log_MarketCap_HKD"]
    m2_vars = m1_vars + ["Lag1_DivYield_H", "Sec_Energy_Ind", "Sec_Tech_Auto_Cons"]
    m3_vars = m2_vars + ["Yield_Spread", "FX_Monthly_Chg_Pct"]
    m4_vars = [
        "Log_Rel_Share_Vol",
        "Lag1_Log_MarketCap_HKD",
        "Lag1_DivYield_H",
        "Yield_Spread",
        "FX_Monthly_Chg_Pct",
    ]

    res1, _ = fit_clustered_ols(sample, "AH_Premium_Pct", m1_vars)
    res2, _ = fit_clustered_ols(sample, "AH_Premium_Pct", m2_vars)
    res3, _ = fit_clustered_ols(sample, "AH_Premium_Pct", m3_vars)
    res4 = fit_within_fe_clustered(
        sample,
        y_col="AH_Premium_Pct",
        x_cols=m4_vars,
        entity_col="Company",
        time_col=None,
        cluster_col="Company",
    )

    # Cross-check Model 4 slopes against LSDV
    lsdv_X = pd.concat(
        [
            sample[m4_vars].astype(float),
            pd.get_dummies(sample["Company"], prefix="fe", drop_first=False, dtype=float),
        ],
        axis=1,
    )
    lsdv_res = sm.OLS(sample["AH_Premium_Pct"].astype(float), lsdv_X).fit()
    assert max(abs(res4["params"][v] - lsdv_res.params[v]) for v in m4_vars) < 1e-8

    # VIFs on Model 3 regressors
    X_vif = sm.add_constant(sample[m3_vars].astype(float), has_constant="add")
    vif_rows = [
        {"Variable": col, "VIF": round(float(variance_inflation_factor(X_vif.values, i)), 3)}
        for i, col in enumerate(X_vif.columns)
        if col != "const"
    ]
    vif_df = pd.DataFrame(vif_rows)

    corr_vars = [
        "AH_Premium_Pct",
        "Log_Rel_Share_Vol",
        "Lag1_Log_MarketCap_HKD",
        "Lag1_DivYield_H",
        "Yield_Spread",
        "FX_Monthly_Chg_Pct",
    ]
    corr_df = sample[corr_vars].corr().round(3)

    var_labels = {
        "const": "Intercept",
        "Log_Rel_Share_Vol": "Log_Rel_Share_Vol (log Vol_A / Vol_H)",
        "Lag1_Log_MarketCap_HKD": "Lag1_Log_MarketCap_HKD (t-1, Bn)",
        "Lag1_DivYield_H": "Lag1_DivYield_H (t-1, %)",
        "Sec_Energy_Ind": "Sector: Energy/Industrials",
        "Sec_Tech_Auto_Cons": "Sector: Tech/Auto/Consumer",
        "Yield_Spread": "Yield_Spread (US10Y - CN10Y, pp)",
        "FX_Monthly_Chg_Pct": "FX_Monthly_Chg_Pct (CNY/HKD %)",
    }

    models_meta = [
        ("Model 1: Behavioral/Liquidity", res1, False),
        ("Model 2: + Tax/Sector", res2, False),
        ("Model 3: + Macro/FX", res3, False),
        ("Model 4: Within-Firm FE", res4, True),
    ]

    reg_rows: list[dict] = []
    for model_name, res, is_fe in models_meta:
        if not is_fe:
            for var in res.params.index:
                reg_rows.append(
                    {
                        "Model": model_name,
                        "Variable": var,
                        "Label": var_labels.get(var, var),
                        "Coef": round(float(res.params[var]), 4),
                        "SE_Clustered": round(float(res.bse[var]), 4),
                        "t_stat": round(float(res.tvalues[var]), 3),
                        "p_value": round(float(res.pvalues[var]), 4),
                        "Stars": sig_stars(float(res.pvalues[var])),
                        "R2": round(float(res.rsquared), 4),
                        "R2_Within": np.nan,
                        "R2_Adj": round(float(res.rsquared_adj), 4),
                        "N": int(res.nobs),
                        "Firm_FE": "No",
                    }
                )
        else:
            for var in m4_vars:
                reg_rows.append(
                    {
                        "Model": model_name,
                        "Variable": var,
                        "Label": var_labels.get(var, var),
                        "Coef": round(float(res["params"][var]), 4),
                        "SE_Clustered": round(float(res["bse"][var]), 4),
                        "t_stat": round(float(res["tvalues"][var]), 3),
                        "p_value": round(float(res["pvalues"][var]), 4),
                        "Stars": sig_stars(float(res["pvalues"][var])),
                        "R2": round(float(res["r2_overall"]), 4),
                        "R2_Within": round(float(res["r2_within"]), 4),
                        "R2_Adj": round(float(res["r2_adj"]), 4),
                        "N": int(res["nobs"]),
                        "Firm_FE": "Yes (20 firms)",
                    }
                )

    reg_table_df = pd.DataFrame(reg_rows)

    for model_name, _, _ in models_meta:
        sub_r = reg_table_df[reg_table_df["Model"] == model_name]
        r2_str = f"R2 = {sub_r['R2'].iloc[0]:.4f}, Adj R2 = {sub_r['R2_Adj'].iloc[0]:.4f}"
        if pd.notna(sub_r["R2_Within"].iloc[0]):
            r2_str += f", Within R2 = {sub_r['R2_Within'].iloc[0]:.4f}"
        print(f"\n>>> {model_name}  (N = {sub_r['N'].iloc[0]}, 20 firm clusters, {r2_str})")
        print(
            sub_r[["Label", "Coef", "SE_Clustered", "t_stat", "p_value", "Stars"]].to_string(
                index=False
            )
        )

    print("\n--- MULTICOLLINEARITY CHECK: VIFs (Model 3 Regressors) ---")
    print(vif_df.to_string(index=False))

    print("\n--- PAIRWISE CORRELATION MATRIX (Monthly Panel, Lagged Controls) ---")
    print(corr_df.to_string())

    # -----------------------------------------------------------------------
    # Step 3B: Market-Level Time-Series Regression (Newey-West HAC, maxlags=6)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 118)
    print("STEP 3B: MARKET-LEVEL TIME-SERIES REGRESSION (MONTHLY VW AH PREMIUM INDEX, NEWEY-WEST HAC maxlags=6)")
    print("=" * 118)

    ts_vars = ["Yield_Spread", "FX_Monthly_Chg_Pct", "Market_Log_Rel_Share_Vol"]
    ts_df = monthly_idx[["VW_All"] + ts_vars].dropna().copy()
    y_ts = ts_df["VW_All"].astype(float)
    X_ts = sm.add_constant(ts_df[ts_vars].astype(float), has_constant="add")
    ts_res = sm.OLS(y_ts, X_ts).fit(cov_type="HAC", cov_kwds={"maxlags": 6})

    ts_labels = {
        "const": "Intercept",
        "Yield_Spread": "Yield_Spread (US10Y - CN10Y, pp)",
        "FX_Monthly_Chg_Pct": "FX_Monthly_Chg_Pct (CNY/HKD %)",
        "Market_Log_Rel_Share_Vol": "Market_Log_Rel_Share_Vol (Mean log Vol_A/Vol_H)",
    }

    macro_ts_rows = []
    for var in ts_res.params.index:
        macro_ts_rows.append(
            {
                "Model": "Market TS: VW AH Premium Index (HAC maxlags=6)",
                "Variable": var,
                "Label": ts_labels.get(var, var),
                "Coef": round(float(ts_res.params[var]), 4),
                "SE_HAC": round(float(ts_res.bse[var]), 4),
                "t_stat": round(float(ts_res.tvalues[var]), 3),
                "p_value": round(float(ts_res.pvalues[var]), 4),
                "Stars": sig_stars(float(ts_res.pvalues[var])),
                "R2": round(float(ts_res.rsquared), 4),
                "R2_Adj": round(float(ts_res.rsquared_adj), 4),
                "N_Months": int(ts_res.nobs),
                "HAC_MaxLags": 6,
            }
        )
    macro_ts_df = pd.DataFrame(macro_ts_rows)
    print(
        f">>> Monthly VW AH Premium Index (T = {int(ts_res.nobs)} months, "
        f"R2 = {ts_res.rsquared:.4f}, Adj R2 = {ts_res.rsquared_adj:.4f}, Newey-West HAC maxlags=6)"
    )
    print(
        macro_ts_df[["Label", "Coef", "SE_HAC", "t_stat", "p_value", "Stars"]].to_string(
            index=False
        )
    )

    return reg_table_df, vif_df, corr_df, macro_ts_df


# ---------------------------------------------------------------------------
# Step 4: Return-Predictability Test (Full + Non-Overlapping Robustness)
# ---------------------------------------------------------------------------
def run_return_predictability(
    monthly_panel: pd.DataFrame,
    divs: pd.DataFrame,
    fx_full: pd.Series,
):
    print("\n" + "=" * 118)
    print("STEP 4: RETURN-PREDICTABILITY TEST (3M & 6M FORWARD A-MINUS-H TOTAL EXCESS RETURNS IN HKD)")
    print("=" * 118)

    divs_clean = divs.copy()
    divs_clean["FX_on_DivDate"] = fx_full.reindex(divs_clean["Date"]).values
    divs_clean["Div_HKD"] = np.where(
        divs_clean["Share_Class"] == "A",
        divs_clean["Dividend"] * divs_clean["FX_on_DivDate"],
        divs_clean["Dividend"],
    )

    div_by_ticker: dict[str, pd.Series] = {}
    for tkr, g in divs_clean.groupby("Ticker"):
        div_by_ticker[tkr] = g.groupby("Date")["Div_HKD"].sum().sort_index()

    def sum_div_interval(tkr: str, d0: pd.Timestamp, d1: pd.Timestamp) -> float:
        s = div_by_ticker.get(tkr)
        if s is None or s.empty:
            return 0.0
        return float(s.loc[(s.index > d0) & (s.index <= d1)].sum())

    mp = monthly_panel.sort_values(["Company", "YearMonth"]).copy()
    mp["Month_Num"] = mp["YM_Period"].dt.month

    lookup = mp.set_index(["Company", "YM_Period"])[
        ["Month_End_Date", "Close_A_HKD_End", "Close_H_End"]
    ]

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
            d0 = r["Month_End_Date"]
            d1 = tgt["Month_End_Date"]

            div_a_hkd = sum_div_interval(r["A_Ticker"], d0, d1)
            div_h_hkd = sum_div_interval(r["H_Ticker"], d0, d1)

            ret_a = ((float(tgt["Close_A_HKD_End"]) + div_a_hkd) / float(r["Close_A_HKD_End"]) - 1.0) * 100.0
            ret_h = ((float(tgt["Close_H_End"]) + div_h_hkd) / float(r["Close_H_End"]) - 1.0) * 100.0
            ret_a_list.append(ret_a)
            ret_h_list.append(ret_h)
            exc_list.append(ret_a - ret_h)

        mp[f"Fwd_{h}M_Ret_A_HKD"] = ret_a_list
        mp[f"Fwd_{h}M_Ret_H_HKD"] = ret_h_list
        mp[f"Fwd_{h}M_Excess_AH"] = exc_list

    rp_rows: list[dict] = []
    controls = ["Log_MarketCap_HKD", "Log_Rel_Share_Vol", "DivYield_H"]

    for h in (3, 6):
        y_col = f"Fwd_{h}M_Excess_AH"
        sub = mp.dropna(subset=[y_col, "AH_Premium_End"] + controls).copy()

        # Spec A: Pooled OLS (firm-clustered SEs)
        res_pool, _ = fit_clustered_ols(sub, y_col, ["AH_Premium_End"])
        rp_rows.append(
            {
                "Horizon": f"{h}M",
                "Specification": "Pooled OLS (Firm-Clustered SE)",
                "Coef_AH_Premium_End": round(float(res_pool.params["AH_Premium_End"]), 4),
                "SE_Clustered": round(float(res_pool.bse["AH_Premium_End"]), 4),
                "t_stat": round(float(res_pool.tvalues["AH_Premium_End"]), 3),
                "p_value": round(float(res_pool.pvalues["AH_Premium_End"]), 4),
                "Stars": sig_stars(float(res_pool.pvalues["AH_Premium_End"])),
                "Intercept": round(float(res_pool.params["const"]), 4),
                "R2": round(float(res_pool.rsquared), 4),
                "R2_Within": np.nan,
                "N": int(res_pool.nobs),
                "Controls": "None",
                "Month_FE": "No",
                "Firm_FE": "No",
            }
        )

        # Spec B: Month FE + Firm Controls (Log_Rel_Share_Vol)
        res_mfe = fit_within_fe_clustered(
            sub,
            y_col=y_col,
            x_cols=["AH_Premium_End"] + controls,
            entity_col=None,
            time_col="YearMonth",
            cluster_col="Company",
        )
        rp_rows.append(
            {
                "Horizon": f"{h}M",
                "Specification": "Month FE + Firm Controls",
                "Coef_AH_Premium_End": round(float(res_mfe["params"]["AH_Premium_End"]), 4),
                "SE_Clustered": round(float(res_mfe["bse"]["AH_Premium_End"]), 4),
                "t_stat": round(float(res_mfe["tvalues"]["AH_Premium_End"]), 3),
                "p_value": round(float(res_mfe["pvalues"]["AH_Premium_End"]), 4),
                "Stars": sig_stars(float(res_mfe["pvalues"]["AH_Premium_End"])),
                "Intercept": np.nan,
                "R2": round(float(res_mfe["r2_overall"]), 4),
                "R2_Within": round(float(res_mfe["r2_within"]), 4),
                "N": int(res_mfe["nobs"]),
                "Controls": "log(MCap), Log_Rel_Share_Vol, DivYield_H",
                "Month_FE": "Yes",
                "Firm_FE": "No",
            }
        )

        # Spec C: Two-Way FE (Firm + Month FE) + Controls
        res_twfe = fit_within_fe_clustered(
            sub,
            y_col=y_col,
            x_cols=["AH_Premium_End"] + controls,
            entity_col="Company",
            time_col="YearMonth",
            cluster_col="Company",
        )
        rp_rows.append(
            {
                "Horizon": f"{h}M",
                "Specification": "Two-Way FE (Firm + Month FE) + Controls",
                "Coef_AH_Premium_End": round(float(res_twfe["params"]["AH_Premium_End"]), 4),
                "SE_Clustered": round(float(res_twfe["bse"]["AH_Premium_End"]), 4),
                "t_stat": round(float(res_twfe["tvalues"]["AH_Premium_End"]), 3),
                "p_value": round(float(res_twfe["pvalues"]["AH_Premium_End"]), 4),
                "Stars": sig_stars(float(res_twfe["pvalues"]["AH_Premium_End"])),
                "Intercept": np.nan,
                "R2": round(float(res_twfe["r2_overall"]), 4),
                "R2_Within": round(float(res_twfe["r2_within"]), 4),
                "N": int(res_twfe["nobs"]),
                "Controls": "log(MCap), Log_Rel_Share_Vol, DivYield_H",
                "Month_FE": "Yes",
                "Firm_FE": "Yes",
            }
        )

        # Spec D: Non-Overlapping Robustness (Quarterly for 3M: Mar/Jun/Sep/Dec; Semi-Annual for 6M: Jun/Dec)
        sub_nonov = sub[sub["Month_Num"] % h == 0].copy()
        res_nonov, _ = fit_clustered_ols(sub_nonov, y_col, ["AH_Premium_End"])
        freq_lbl = "Quarterly (Mar/Jun/Sep/Dec)" if h == 3 else "Semi-Annual (Jun/Dec)"
        rp_rows.append(
            {
                "Horizon": f"{h}M",
                "Specification": f"Non-Overlapping Robustness ({freq_lbl})",
                "Coef_AH_Premium_End": round(float(res_nonov.params["AH_Premium_End"]), 4),
                "SE_Clustered": round(float(res_nonov.bse["AH_Premium_End"]), 4),
                "t_stat": round(float(res_nonov.tvalues["AH_Premium_End"]), 3),
                "p_value": round(float(res_nonov.pvalues["AH_Premium_End"]), 4),
                "Stars": sig_stars(float(res_nonov.pvalues["AH_Premium_End"])),
                "Intercept": round(float(res_nonov.params["const"]), 4),
                "R2": round(float(res_nonov.rsquared), 4),
                "R2_Within": np.nan,
                "N": int(res_nonov.nobs),
                "Controls": "None (Non-Overlapping)",
                "Month_FE": "No",
                "Firm_FE": "No",
            }
        )

        # Spec E: Non-Overlapping + Month FE + Firm Controls
        res_nonov_mfe = fit_within_fe_clustered(
            sub_nonov,
            y_col=y_col,
            x_cols=["AH_Premium_End"] + controls,
            entity_col=None,
            time_col="YearMonth",
            cluster_col="Company",
        )
        rp_rows.append(
            {
                "Horizon": f"{h}M",
                "Specification": f"Non-Overlapping + Month FE + Controls ({freq_lbl})",
                "Coef_AH_Premium_End": round(float(res_nonov_mfe["params"]["AH_Premium_End"]), 4),
                "SE_Clustered": round(float(res_nonov_mfe["bse"]["AH_Premium_End"]), 4),
                "t_stat": round(float(res_nonov_mfe["tvalues"]["AH_Premium_End"]), 3),
                "p_value": round(float(res_nonov_mfe["pvalues"]["AH_Premium_End"]), 4),
                "Stars": sig_stars(float(res_nonov_mfe["pvalues"]["AH_Premium_End"])),
                "Intercept": np.nan,
                "R2": round(float(res_nonov_mfe["r2_overall"]), 4),
                "R2_Within": round(float(res_nonov_mfe["r2_within"]), 4),
                "N": int(res_nonov_mfe["nobs"]),
                "Controls": "log(MCap), Log_Rel_Share_Vol, DivYield_H",
                "Month_FE": "Yes",
                "Firm_FE": "No",
            }
        )

    rp_df = pd.DataFrame(rp_rows)
    print(rp_df.to_string(index=False))

    # Deciles for dashboard
    deciles = {}
    for h in (3, 6):
        y_col = f"Fwd_{h}M_Excess_AH"
        sub = mp.dropna(subset=[y_col, "AH_Premium_End"]).copy()
        sub["Decile"] = pd.qcut(sub["AH_Premium_End"], q=10, labels=False) + 1
        d_agg = (
            sub.groupby("Decile")
            .agg(
                Mean_Premium=("AH_Premium_End", "mean"),
                Mean_Excess_AH=(y_col, "mean"),
                Mean_Ret_A=(f"Fwd_{h}M_Ret_A_HKD", "mean"),
                Mean_Ret_H=(f"Fwd_{h}M_Ret_H_HKD", "mean"),
                N=(y_col, "count"),
            )
            .reset_index()
        )
        deciles[f"{h}M"] = [
            {
                "decile": int(r["Decile"]),
                "mean_premium": clean_num(r["Mean_Premium"], 2),
                "mean_excess_ah": clean_num(r["Mean_Excess_AH"], 2),
                "mean_ret_a": clean_num(r["Mean_Ret_A"], 2),
                "mean_ret_h": clean_num(r["Mean_Ret_H"], 2),
                "n": int(r["N"]),
            }
            for _, r in d_agg.iterrows()
        ]

    for h in (3, 6):
        d1 = deciles[f"{h}M"][0]
        d10 = deciles[f"{h}M"][-1]
        print(
            f"  {h}M Decile Check: D1 (Avg Prem={d1['mean_premium']:.1f}%) -> Fwd A-H={d1['mean_excess_ah']:+.2f}% | "
            f"D10 (Avg Prem={d10['mean_premium']:.1f}%) -> Fwd A-H={d10['mean_excess_ah']:+.2f}% "
            f"(D10 - D1 = {d10['mean_excess_ah'] - d1['mean_excess_ah']:+.2f}pp)"
        )

    return mp, rp_df, deciles


# ---------------------------------------------------------------------------
# Step 5: Summary Stats & Exports (CSVs + data.js)
# ---------------------------------------------------------------------------
def build_summary_and_export(
    universe: pd.DataFrame,
    sources: pd.DataFrame,
    daily_panel: pd.DataFrame,
    daily_idx: pd.DataFrame,
    monthly_idx: pd.DataFrame,
    monthly_panel: pd.DataFrame,
    mcap_audit_df: pd.DataFrame,
    div_audit_df: pd.DataFrame,
    reg_table_df: pd.DataFrame,
    vif_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    macro_ts_df: pd.DataFrame,
    rp_df: pd.DataFrame,
    rp_deciles: dict,
) -> None:
    print("\n" + "=" * 118)
    print("STEP 5: SAVING UPDATED CSVs & data.js")
    print("=" * 118)

    summary_rows: list[dict] = []
    groups = [("All 20 Pairs", monthly_panel)] + [
        (sec, monthly_panel[monthly_panel["Sector"] == sec]) for sec in SECTORS
    ]
    for grp_name, g in groups:
        latest_m = g[g["YearMonth"] == g["YearMonth"].max()]
        vw_latest = float(
            np.sum(latest_m["MarketCap_HKD"] * latest_m["AH_Premium_Pct"])
            / np.sum(latest_m["MarketCap_HKD"])
        )
        summary_rows.append(
            {
                "Group": grp_name,
                "Firms": int(g["Company"].nunique()),
                "Firm_Months": int(len(g)),
                "Mean_Prem%": round(float(g["AH_Premium_Pct"].mean()), 2),
                "Median_Prem%": round(float(g["AH_Premium_Pct"].median()), 2),
                "SD_Prem%": round(float(g["AH_Premium_Pct"].std()), 2),
                "Min_Prem%": round(float(g["AH_Premium_Pct"].min()), 2),
                "Max_Prem%": round(float(g["AH_Premium_Pct"].max()), 2),
                "Latest_EW_Prem%": round(float(latest_m["AH_Premium_Pct"].mean()), 2),
                "Latest_VW_Prem%": round(vw_latest, 2),
                "Mean_RelShareVol_Ratio": round(float(np.exp(g["Log_Rel_Share_Vol"].mean())), 2),
                "Mean_DivYield_H%": round(float(g["DivYield_H"].mean()), 2),
                "Mean_MCap_HKD_Bn": round(float(g["MarketCap_HKD_Bn"].mean()), 1),
            }
        )

    sector_summary_df = pd.DataFrame(summary_rows)

    stock_summary_rows: list[dict] = []
    stocks_payload: list[dict] = []

    for _, urow in universe.iterrows():
        comp = urow["Company"]
        slug = urow["Slug"]
        sec = urow["Sector_Group"]
        a_tkr = urow["A_Ticker"]
        h_tkr = urow["H_Ticker"]

        gd = daily_panel[daily_panel["Company"] == comp].sort_values("Date")
        gm = monthly_panel[monthly_panel["Company"] == comp].sort_values("YearMonth")
        latest_d = gd.iloc[-1]

        stock_summary_rows.append(
            {
                "Group": f"Stock: {comp}",
                "Firms": 1,
                "Firm_Months": int(len(gm)),
                "Mean_Prem%": round(float(gm["AH_Premium_Pct"].mean()), 2),
                "Median_Prem%": round(float(gm["AH_Premium_Pct"].median()), 2),
                "SD_Prem%": round(float(gm["AH_Premium_Pct"].std()), 2),
                "Min_Prem%": round(float(gd["AH_Premium_Pct"].min()), 2),
                "Max_Prem%": round(float(gd["AH_Premium_Pct"].max()), 2),
                "Latest_EW_Prem%": round(float(latest_d["AH_Premium_Pct"]), 2),
                "Latest_VW_Prem%": round(float(latest_d["AH_Premium_Pct"]), 2),
                "Mean_RelShareVol_Ratio": round(float(np.exp(gm["Log_Rel_Share_Vol"].mean())), 2),
                "Mean_DivYield_H%": round(float(gm["DivYield_H"].mean()), 2),
                "Mean_MCap_HKD_Bn": round(float(gm["MarketCap_HKD_Bn"].mean()), 1),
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
                "latest_premium": clean_num(latest_d["AH_Premium_Pct"], 2),
                "mean_premium": clean_num(gm["AH_Premium_Pct"].mean(), 2),
                "median_premium": clean_num(gm["AH_Premium_Pct"].median(), 2),
                "sd_premium": clean_num(gm["AH_Premium_Pct"].std(), 2),
                "min_premium": clean_num(gd["AH_Premium_Pct"].min(), 2),
                "max_premium": clean_num(gd["AH_Premium_Pct"].max(), 2),
                "latest_mcap_hkd_bn": clean_num(latest_d["MarketCap_HKD"] / 1e9, 2),
                "mean_mcap_hkd_bn": clean_num(gm["MarketCap_HKD_Bn"].mean(), 2),
                "latest_div_yield_h": clean_num(latest_d["DivYield_H"], 2),
                "mean_div_yield_h": clean_num(gm["DivYield_H"].mean(), 2),
                "mean_rel_share_vol": clean_num(np.exp(gm["Log_Rel_Share_Vol"].mean()), 2),
                "latest_rel_share_vol": clean_num(gm["Rel_Share_Vol"].iloc[-1], 2),
                "monthly": {
                    "ym": gm["YearMonth"].tolist(),
                    "premium": [clean_num(v, 2) for v in gm["AH_Premium_Pct"]],
                    "close_a_hkd": [clean_num(v, 2) for v in gm["Close_A_HKD_End"]],
                    "close_h": [clean_num(v, 2) for v in gm["Close_H_End"]],
                    "rel_share_vol": [clean_num(v, 2) for v in gm["Rel_Share_Vol"]],
                    "log_rel_share_vol": [clean_num(v, 3) for v in gm["Log_Rel_Share_Vol"]],
                    "div_yield_h": [clean_num(v, 2) for v in gm["DivYield_H"]],
                    "mcap_hkd_bn": [clean_num(v, 1) for v in gm["MarketCap_HKD_Bn"]],
                },
            }
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    full_summary_df = pd.concat([sector_summary_df, pd.DataFrame(stock_summary_rows)], ignore_index=True)
    full_summary_df.to_csv(DATA_DIR / "summary_stats.csv", index=False)
    reg_table_df.to_csv(DATA_DIR / "regression_tables.csv", index=False)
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
            "sectors": SECTORS,
            "sources": sources.to_dict(orient="records"),
            "kpis": {
                "latest_date": daily_idx.index.max().strftime("%Y-%m-%d"),
                "latest_vw_premium": clean_num(latest_daily["VW_All"], 2),
                "latest_ew_premium": clean_num(latest_daily["EW_All"], 2),
                "mean_vw_premium_12y": clean_num(daily_idx["VW_All"].mean(), 2),
                "mean_ew_premium_12y": clean_num(daily_idx["EW_All"].mean(), 2),
                "max_vw_premium_12y": clean_num(daily_idx["VW_All"].max(), 2),
                "max_vw_date": daily_idx["VW_All"].idxmax().strftime("%Y-%m-%d"),
                "min_vw_premium_12y": clean_num(daily_idx["VW_All"].min(), 2),
                "min_vw_date": daily_idx["VW_All"].idxmin().strftime("%Y-%m-%d"),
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
            "market_log_rel_share_vol": [clean_num(v, 3) for v in monthly_idx["Market_Log_Rel_Share_Vol"]],
            "mean_rel_share_vol": [clean_num(v, 2) for v in monthly_idx["Mean_RelShareVol"]],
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
        },
        "audit": {
            "market_cap": mcap_audit_df.to_dict(orient="records"),
            "dividends": div_audit_df.to_dict(orient="records"),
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

    size_kb = DATA_JS_PATH.stat().st_size / 1024.0
    print(f"Saved CSVs:")
    print(f"  - {DATA_DIR / 'summary_stats.csv'}")
    print(f"  - {DATA_DIR / 'regression_tables.csv'}")
    print(f"  - {DATA_DIR / 'macro_timeseries_reg.csv'}")
    print(f"  - {DATA_DIR / 'return_predictability.csv'}")
    print(f"Saved JS payload:")
    print(f"  - {DATA_JS_PATH} ({size_kb:.1f} KB)")


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 100)

    (
        universe,
        meta,
        divs,
        fx_close,
        fx_full,
        yields_daily,
        sources,
        daily_panel,
        mcap_audit_df,
        div_audit_df,
    ) = load_and_prepare_data()

    daily_idx, monthly_idx, monthly_panel = build_indices_and_monthly_panel(
        daily_panel=daily_panel,
        fx_close=fx_close,
        yields_daily=yields_daily,
    )

    reg_table_df, vif_df, corr_df, macro_ts_df = run_econometric_models(
        monthly_panel=monthly_panel,
        monthly_idx=monthly_idx,
    )

    monthly_panel_rp, rp_df, rp_deciles = run_return_predictability(
        monthly_panel=monthly_panel,
        divs=divs,
        fx_full=fx_full,
    )

    build_summary_and_export(
        universe=universe,
        sources=sources,
        daily_panel=daily_panel,
        daily_idx=daily_idx,
        monthly_idx=monthly_idx,
        monthly_panel=monthly_panel_rp,
        mcap_audit_df=mcap_audit_df,
        div_audit_df=div_audit_df,
        reg_table_df=reg_table_df,
        vif_df=vif_df,
        corr_df=corr_df,
        macro_ts_df=macro_ts_df,
        rp_df=rp_df,
        rp_deciles=rp_deciles,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[FATAL ERROR] 02_analyze.py failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
