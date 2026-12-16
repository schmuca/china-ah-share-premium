# One Company, Two Prices: Decomposing China's Persistent A–H Share Premium (2015–2026)

**Live Interactive Dashboard:** https://schmuca.github.io/china-ah-share-premium/

An empirical study and 100% offline-capable interactive research dashboard examining why 20 major dual-listed Chinese corporations—representing identical cash-flow and voting claims—persistently trade at large Mainland A-share premia over their Hong Kong H-share twins across 2015–2026.

---

## Key Empirical Findings (2015-01 to 2026-12)

- **Persistent Structural Premium (Cleaned FX):** After isolating and linearly interpolating 8 single-day Yahoo `CNYHKD=X` bad ticks via a 5-day local-median spike filter (removing the spurious 2016-12-06 drop and setting the clean daily VW minimum at **10.09%** on `2017-03-21`), the 20-stock Value-Weighted A–H Premium averages **28.08%** (Equal-Weighted **40.16%**) and stands at **38.98%** on `2026-12-15` (Dec 2026 monthly VW average **41.15%**, EW **54.11%**).
- **Cross-Sector Stratification:** Tech/Auto/Consumer pairs average **57.83%** (SMIC **173.48%**, Great Wall **102.51%**), Energy/Industrials average **43.06%**, and mega-cap Financials average **21.83%** (CMB **4.31%**, Ping An **7.52%**).
- **Panel Decomposition (`N = 2,673` firm-months, Firm-Clustered & Driscoll–Kraay SEs):** Using class-specific share-normalized turnover `Log_Rel_Turnover`, static total market cap in Models 1–3 (eliminating time-series `P_H` denominator feedback), and prior-calendar-year HKD dividends divided by `Close_H_{t-1}`:
  - A strong cross-sectional size gradient appears in Model 1 (**−10.53pp**, *p*_cl = 0.023**, *p*_DK < 0.001***; **−5.25pp** with sector controls, *p*_DK = 0.0009***); Model 3 exhibits low multicollinearity (**max VIF = 2.62**).
  - Adding Firm Fixed Effects (Model 4, size omitted) lifts overall *R*² from **0.163** to **0.679** (*Within R*² = **0.022**), while `Lag1_DivYield_H` turns positive within-firm (**+1.82pp**, *p*_DK = 0.0008***).
  - Relative turnover shows contrasting signs across aggregation levels: negative cross-sectionally (**−8.11pp**), flat within-firm (**+0.31pp**, n.s.), and significantly positive at the aggregate market level.
- **Macro Time-Series & ADF Stationarity (`T = 144` / `143` months, Newey–West HAC `maxlags = 6`):** ADF tests show `VW_All` (*p* = 0.099) and `Yield_Spread` (*p* = 0.965) are non-stationary in levels but I(0) in first differences (*p* < 0.001). Aggregate onshore-to-offshore turnover (`Market_Log_Rel_Turnover`) significantly widens the VW premium in both **Levels** (**+7.29pp**, *p* = 0.017**, *R*² = 22.7%) and **First Differences** (**+4.29pp**, *p* = 0.015**, *R*² = 4.3%). By contrast, the US–China 10Y yield spread's positive levels association (**+1.51pp**, *p* = 0.081*) disappears in first differences (**−0.36pp**, *p* = 0.858), indicating low-frequency co-trending rather than a short-run monthly causal effect.
- **Spread Convergence & Return Predictability (Extending Allen, Qian, Shan & Zhu 2023):** Higher month-end premia significantly forecast subsequent 3M and 6M A-minus-H total-return convergence across Pooled, Month FE, Non-Overlapping Quarterly (`N = 878`) / Semi-Annual (`N = 429`), and **18-firm Excl. SMIC & Great Wall** specifications (6M β = **−0.1325**, *p*_cl < 0.0001***, *p*_DK < 0.0001***). Top-decile stocks (D10, led by SMIC 26.7% and Great Wall 24.8%) trail D1 by **−6.44pp** (3M) and **−12.61pp** (6M), with modest middle-decile non-monotonicity. However, raw forward A-share total returns alone are insignificant (6M β = −0.0131, *p*_DK = 0.60), confirming that predictability reflects relative spread convergence (H-share catch-up) rather than risk-free alpha or standalone A-share declines.
- **Limits to Arbitrage:** Non-fungibility between Mainland CSDC and Hong Kong CCASS clearinghouses, the RMB 500,000 Southbound retail gate, asymmetric 20% H-share dividend withholding taxes (vs. 0% on A-shares held >1 yr), costly A-share short borrowing, and Shleifer–Vishny convergence drawdown risk prevent arbitrageurs from closing the gap. *(Tab 4 simulator parameters are stylized institutional benchmarks.)*

---

## Repository Structure

```text
china-ah-share-premium/
├── index.html                  # Standalone 4-tab interactive Plotly dashboard
├── data.js                     # Pre-computed JSON payload (window.AH_DATA)
├── assets/
│   └── plotly.min.js           # Locally bundled Plotly v2.35.2 (100% offline-ready)
├── data/
│   ├── fx_cnyhkd_cleaned.csv   # 5-day local-median spike-filtered CNY/HKD series
│   ├── summary_stats.csv       # Standardized sector & 20-stock summary statistics
│   ├── regression_tables.csv   # Models 1–4 with Firm-Clustered & Driscoll–Kraay SEs
│   ├── macro_adf_tests.csv     # ADF unit-root tests (Levels & First Differences)
│   ├── macro_timeseries_reg.csv# Monthly VW Index HAC regressions (Levels & Δ)
│   └── return_predictability.csv# 3M & 6M spread convergence & raw A-share tests (10 specs)
└── scripts/
    ├── 01_fetch_data.py        # Reproducible data pipeline (auto_adjust=False, inner join)
    └── 02_analyze.py           # Full audits, Driscoll–Kraay SEs, ADF/HAC & JS export
```

---

## Limitations & Scope

- **Sample Selection & Small Cross-Section:** Our 20 hand-selected liquid blue-chip pairs represent the Stock-Connect-eligible core rather than the full ~150+ dual-listed A+H universe (excluding illiquid small-caps where premia can be steeper); pairing 20-cluster firm-clustered SEs with Driscoll–Kraay (*L* = 4) SEs addresses shared monthly macro shocks.
- **Free-Float & Lagged-Price Constraints:** Free Yahoo Finance feeds lack historical time-varying A- vs. H-share free-float counts, so `Log_Rel_Turnover` uses latest class-specific share totals as a float proxy. Firm size is entered statically in Models 1–3 and omitted in Model 4 (overall *R*² = 0.6788 vs. Within *R*² = 0.0224) to prevent mechanical `P_H` denominator bias, while `Lag1_DivYield_H` retains `Close_H_{t-1}` (+1.82 DK*** vs. firm-clustered *p* = 0.121 n.s.); commercial CSMAR/Wind historical free-float replication is a natural extension.
- **Public-Feed Cleaning & Yield Fallback:** Relying on free public feeds required filtering 8 single-day `CNYHKD=X` vendor bad ticks (including Dec 6, 2016 at 1.0365, lifting the clean daily VW min to 10.09% on `2017-03-21`), prior-calendar-year H-share dividend smoothing, and Eastmoney's US 10Y yield (`EMG00001310`) after FRED `DGS10` HTTP timeouts.
- **Stationarity & Spread-Convergence Interpretation:** Because `VW_All` (ADF *p* = 0.099) and `Yield_Spread` (ADF *p* = 0.965) are I(1) and `ΔYield_Spread` vanishes (−0.36, *p* = 0.858), the level link (+1.51*, *p* = 0.081) reflects low-frequency co-movement—unlike aggregate onshore turnover (+4.29**, *p* = 0.015). Panel C documents relative spread convergence via H-share catch-up (+9.95% vs. A +1.43% in 6M D10; raw A-share *p* > 0.50; modest middle-decile non-monotonicity), not riskless alpha.
- **Stylized Arbitrage Benchmarks:** Tab 4's Southbound dividend tax (20%), A-share short-borrow fees, and convergence horizons are stylized institutional benchmarks rather than live prime-brokerage quotes.

---

## Data Sources & References

- **Data Sources:** Yahoo Finance (`yfinance` split-adjusted `Close`, `Volume`, distinct class-specific `sharesOutstanding`, HKD/CNY cash dividends 2014–2026, and `CNYHKD=X`); ChinaBond 10Y CGB Yield via Eastmoney Datacenter (`EMM00166466`); US 10Y Treasury Yield via Eastmoney Datacenter (`EMG00001310`).
- **Key References:** Allen, Qian & Gu (2017, ARFE); Allen, Qian, Shan & Zhu (2023, JF); Carpenter & Whitelaw (2017, ARFE); Carpenter, Lu & Whitelaw (2021, JFE); Driscoll & Kraay (1998, REStat); Hu, Pan & Wang (2018, NBER WP); Mei, Scheinkman & Xiong (2009); Shleifer & Vishny (1997, JF).
