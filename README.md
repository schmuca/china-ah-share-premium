# One Company, Two Prices: Decomposing China's Persistent A–H Share Premium (2015–2026)

**Live Interactive Dashboard:** https://schmuca.github.io/china-ah-share-premium/

An empirical study and interactive offline-capable research dashboard examining why 20 major dual-listed Chinese corporations—representing identical cash-flow and voting claims—persistently trade at large price premia on Mainland exchanges (Shanghai/Shenzhen A-shares) relative to Hong Kong (H-shares) across 2015–2026.

---

## Key Empirical Findings (2015-01 to 2026-12)

- **Persistent Structural Premium:** Across 2,818 inner-joined daily sessions and 20 dual-listed pairs, the Value-Weighted A–H Premium averages **28.08%** (Equal-Weighted **40.16%**) and stands at **38.98%** as of 15 Dec 2026 (EW **50.71%**).
- **Sharp Cross-Sector Stratification:** Tech/Auto/Consumer pairs average **57.83%** (led by SMIC at **173.48%** and Great Wall at **102.51%**), Energy/Industrials average **43.06%**, and mega-cap Financials average **21.83%** (CMB **4.31%**, Ping An **7.52%**).
- **Panel Decomposition (`N = 2,673` firm-months, firm-clustered SEs):** Using price-free relative share volume (`log(Vol_A / Vol_H)`) and `t−1` lagged size and dividend yields to eliminate mechanical price endogeneity, lagged firm size (`Lag1_Log_MarketCap_HKD`) is the dominant structural driver across every model (**−17.00pp to −19.26pp**, *p* < 0.004). Adding Firm Fixed Effects lifts overall *R*² from **0.288** to **0.709** (*Within R*² = **0.115**); all Model 3 VIFs are ≤ 3.00.
- **Macro Discount-Rate Divergence (Newey-West HAC, `T = 144` months, `maxlags = 6`):** In the aggregate monthly Value-Weighted time-series regression (*R*² = **20.3%**), both aggregate onshore-to-offshore share volume (**+6.28pp**, *p* = 0.038**) and the US–China 10Y sovereign yield spread (**+1.64pp**, *p* = 0.058*, latest **+3.36pp**: US 4.86% vs. CN 1.50%) positively widen the market-wide A–H premium.
- **Forward Return Predictability (Extending Allen, Qian, Shan & Zhu 2023):** Month-end A–H premia robustly forecast subsequent H-share outperformance across all 10 tested specifications (including strictly non-overlapping quarterly and semi-annual horizons, all *p* ≤ 0.0014***). Top-decile premium stocks underperform bottom-decile pairs by **−6.44pp** over 3 months and **−12.61pp** over 6 months (total returns in HKD including dividends).
- **Limits to Arbitrage:** Non-fungibility between Mainland CSDC and Hong Kong CCASS clearinghouses prevents cross-border conversion, while Mainland Southbound retail investors face a RMB 500,000 gate, a 20% H-share dividend withholding tax (vs. 0% on A-shares held >1 year), and short-sale bans; foreign institutions face high A-share borrow fees, FX risk, and convergence drawdown risk.

---

## Repository Structure

```text
china-ah-share-premium/
├── index.html                  # Standalone 4-tab interactive Plotly dashboard
├── data.js                     # Pre-computed JSON payload (window.AH_DATA)
├── assets/
│   └── plotly.min.js           # Locally bundled Plotly v2.35.2 (100% offline-ready)
├── data/
│   ├── summary_stats.csv       # Overall, sector, and 20-stock summary statistics
│   ├── regression_tables.csv   # Nested Panel OLS Models 1–4 (firm-clustered SEs)
│   ├── macro_timeseries_reg.csv# Monthly VW Index Newey-West HAC regression
│   └── return_predictability.csv# 3M & 6M forward excess return regressions (10 specs)
└── scripts/
    ├── 01_fetch_data.py        # Reproducible data pipeline (auto_adjust=False, inner join)
    └── 02_analyze.py           # Econometric modeling, dividend/MCap audits, and exports
```

---

## Methodology & Data Sources

1. **Split-Adjusted Close (`auto_adjust=False`):** Daily equity prices and volumes for 20 dual-listed A–H pairs plus `CNYHKD=X` from Yahoo Finance (`yfinance`), using split-adjusted `Close` (never `Adj Close`) to avoid asymmetric CNY/HKD dividend back-adjustment bias.
2. **Inner-Joined Calendar & Audited HKD Dividends:** Each pair is inner-joined on simultaneous Mainland, Hong Kong, and FX trading dates; time-varying trailing 12-month H-share dividend yields are computed from historical HKD cash dividends (since 2014-01-01) to avoid look-ahead bias and currency mismatches.
3. **Sovereign 10Y Yields:** Daily China 10Y CGB benchmark yield (`EMM00166466`, ChinaBond via Eastmoney Datacenter) and daily US 10Y Treasury yield (`EMG00001310`, Eastmoney Datacenter).

### Key Academic References
- Carpenter & Whitelaw (2017), *"The Development of China's Stock Market and Stakes for the Global Economy,"* Annual Review of Financial Economics.
- Carpenter, Lu & Whitelaw (2021), *"The Real Value of China's Stock Market,"* Journal of Financial Economics.
- Allen, Qian, Shan & Zhu (2023), *"Dissecting the Long-Term Performance of the Chinese Stock Market,"* Review of Finance.
- Shleifer & Vishny (1997), *"The Limits of Arbitrage,"* Journal of Finance.
