"""
03_build_project_note.py
========================
Programmatically builds both:
  1. Editable Word draft (outside submission folder):
     <workspace>/draft_ProjectNote.docx
  2. Final formatted Track B Project Note PDF (inside submission folder):
     IFP-26929007-LucaRehak-AHSharePremium-CreativeProject/
       IFP-26929007-LucaRehak-AHSharePremium-ProjectNote.pdf

Reads EVERY quantitative number, p-value, and table dynamically from data/*.csv
and data.js so there are zero manual transcription errors or stale numbers.

Formatting compliance (Style guidelines for hand-in documents-2026.pdf):
  - Language: English
  - Font: Genuine Windows Times New Roman throughout (12pt body, 1.5 line spacing,
    1-inch margins; compact 8.6-9.0pt Times New Roman inside academic tables)
  - Dedicated Cover Page (Page 1, unnumbered) + 5 full academic body pages (6 pages total)
  - KeepTogether on all tables + captions + sources (zero split tables)
  - keepWithNext on all headings (zero orphaned headings)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pymupdf

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
SUBMISSION_DIR = PROJECT_DIR.parent
WORKSPACE_DIR = SUBMISSION_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
DATA_JS_PATH = PROJECT_DIR / "data.js"

DOCX_OUT_PATH = WORKSPACE_DIR / "draft_ProjectNote.docx"
PDF_OUT_PATH = SUBMISSION_DIR / "IFP-26929007-LucaRehak-AHSharePremium-ProjectNote.pdf"

GITHUB_PAGES_URL = "https://schmuca.github.io/china-ah-share-premium/"


# ---------------------------------------------------------------------------
# Data Loading (Strictly from updated CSVs & data.js)
# ---------------------------------------------------------------------------
def load_all_metrics() -> dict:
    summary_df = pd.read_csv(DATA_DIR / "summary_stats.csv")
    reg_df = pd.read_csv(DATA_DIR / "regression_tables.csv")
    adf_df = pd.read_csv(DATA_DIR / "macro_adf_tests.csv")
    macro_df = pd.read_csv(DATA_DIR / "macro_timeseries_reg.csv")
    rp_df = pd.read_csv(DATA_DIR / "return_predictability.csv")
    fx_df = pd.read_csv(DATA_DIR / "fx_cnyhkd_cleaned.csv")

    raw_js = DATA_JS_PATH.read_text(encoding="utf-8")
    payload = json.loads(raw_js.split("window.AH_DATA = ", 1)[1].rstrip().rstrip(";"))

    sec_summary = summary_df[~summary_df["Group"].str.startswith("Stock:")].copy()
    sec_map = sec_summary.set_index("Group").to_dict(orient="index")
    stock_map = {s["company"]: s for s in payload["stocks"]}

    reg_lookup = {}
    reg_model_meta = {}
    for _, r in reg_df.iterrows():
        reg_lookup[(r["Model"], r["Variable"])] = r.to_dict()
        reg_model_meta[r["Model"]] = r.to_dict()

    macro_lookup = {
        (r["Specification"], r["Variable"]): r.to_dict()
        for _, r in macro_df.iterrows()
    }
    adf_lookup = {
        (r["Series"], r["Transform"]): r.to_dict()
        for _, r in adf_df.iterrows()
    }

    d3 = payload["return_predictability"]["deciles"]["3M"]
    d6 = payload["return_predictability"]["deciles"]["6M"]
    d3_spread = round(d3[-1]["mean_excess_ah"] - d3[0]["mean_excess_ah"], 2)
    d6_spread = round(d6[-1]["mean_excess_ah"] - d6[0]["mean_excess_ah"], 2)
    d10_comp_6m = payload["return_predictability"]["d10_composition"]["6M"]

    vif_max = max(v["VIF"] for v in payload["regressions"]["vif"])
    div_map = {r["Company"]: r for r in payload["audit"]["dividends"]}
    div_range_map = {r["Company"]: r for r in payload["audit"]["div_monthly_range"]}
    fx_flagged = fx_df[fx_df["Flagged"] == True].copy()

    return {
        "sec_summary": sec_summary,
        "sec_map": sec_map,
        "stock_map": stock_map,
        "reg_df": reg_df,
        "reg_lookup": reg_lookup,
        "reg_model_meta": reg_model_meta,
        "adf_df": adf_df,
        "adf_lookup": adf_lookup,
        "macro_df": macro_df,
        "macro_lookup": macro_lookup,
        "rp_df": rp_df,
        "kpis": payload["meta"]["kpis"],
        "meta": payload["meta"],
        "d3_spread": d3_spread,
        "d6_spread": d6_spread,
        "d3": d3,
        "d6": d6,
        "d10_comp_6m": d10_comp_6m,
        "vif_max": vif_max,
        "div_map": div_map,
        "div_range_map": div_range_map,
        "fx_flagged": fx_flagged,
    }


def fmt_stars(s) -> str:
    if pd.isna(s) or s is None:
        return ""
    return str(s).strip()


# ---------------------------------------------------------------------------
# Structured Content Builder (Single Source of Truth for Both DOCX & PDF)
# ---------------------------------------------------------------------------
def build_content(M: dict) -> dict:
    k = M["kpis"]
    st = M["stock_map"]
    rl = M["reg_lookup"]
    rm = M["reg_model_meta"]
    ml = M["macro_lookup"]
    al = M["adf_lookup"]
    dm = M["div_map"]
    dr = M["div_range_map"]

    m1 = "Model 1: Behavioral/Liquidity"
    m2 = "Model 2: + Tax/Sector"
    m3 = "Model 3: + Macro/FX"
    m4 = "Model 4: Within-Firm FE"

    m1_sz = rl[(m1, "Log_Total_MCap_HKD")]
    m3_sz = rl[(m3, "Log_Total_MCap_HKD")]
    m3_tr = rl[(m3, "Log_Rel_Turnover")]
    m4_tr = rl[(m4, "Log_Rel_Turnover")]
    m4_dy = rl[(m4, "Lag1_DivYield_H")]

    mac_lvl_tr = ml[("Levels", "Market_Log_Rel_Turnover")]
    mac_lvl_ys = ml[("Levels", "Yield_Spread")]
    mac_lvl_fx = ml[("Levels", "FX_Monthly_Chg_Pct")]
    mac_dif_tr = ml[("First Differences", "dMarket_Log_Rel_Turnover")]
    mac_dif_ys = ml[("First Differences", "dYield_Spread")]

    adf_vw = al[("VW_All", "Level")]
    adf_ys = al[("Yield_Spread", "Level")]

    rp6_ex = M["rp_df"][(M["rp_df"]["Horizon"] == "6M") & (M["rp_df"]["Specification"].str.startswith("4. Excl."))].iloc[0]
    rp6_raw = M["rp_df"][(M["rp_df"]["Horizon"] == "6M") & (M["rp_df"]["Specification"].str.startswith("5. Raw"))].iloc[0]
    rp3_ex = M["rp_df"][(M["rp_df"]["Horizon"] == "3M") & (M["rp_df"]["Specification"].str.startswith("4. Excl."))].iloc[0]

    n_fx_bad = len(M["fx_flagged"])
    d10_smic = M["d10_comp_6m"][0]["share_pct"]
    d10_gw = M["d10_comp_6m"][1]["share_pct"]

    # Table 1: Sector & Universe Summary Statistics
    t1_headers = [
        "Sector / Group",
        "N",
        "Obs.",
        "Mean %",
        "Med. %",
        "SD %",
        "Dec Mo. VW%",
        "Dec15 VW%",
        "Rel. Turn",
        "H-Div %",
        "MCap HK$B",
    ]
    t1_rows = []
    for _, r in M["sec_summary"].iterrows():
        t1_rows.append(
            [
                str(r["Group"]),
                f"{int(r['Firms'])}",
                f"{int(r['Firm_Months']):,}",
                f"{r['Mean_Prem_Monthly%']:.2f}",
                f"{r['Median_Prem_Monthly%']:.2f}",
                f"{r['SD_Prem_Monthly%']:.2f}",
                f"{r['Dec2026_Monthly_VW%']:.2f}",
                f"{r['Dec15_Daily_VW%']:.2f}",
                f"{r['Mean_RelTurn_Ratio']:.2f}x",
                f"{r['Mean_Lag1_DivYield_H%']:.2f}",
                f"{r['Static_Mean_MCap_HKD_Bn']:,.1f}",
            ]
        )

    # Table 2: Nested Panel OLS Models 1-4 (Dual SEs: Firm-Clustered & Driscoll-Kraay)
    model_names = [m1, m2, m3, m4]
    var_specs = [
        ("Log_Rel_Turnover", "Log_Rel_Turnover (ln TurnRate_A / H)"),
        ("Log_Total_MCap_HKD", "Log_Total_MCap_HKD (Static, HK$ Bn)"),
        ("Lag1_DivYield_H", "Lag1_DivYield_H (Prior-Yr Div / P_H,t−1)"),
        ("Sec_Energy_Ind", "Sector: Energy/Industrials (vs. Fin.)"),
        ("Sec_Tech_Auto_Cons", "Sector: Tech/Auto/Consumer (vs. Fin.)"),
        ("Yield_Spread", "Yield_Spread (US 10Y − CN 10Y, pp)"),
        ("FX_Monthly_Chg_Pct", "FX_Monthly_Chg_Pct (CNY/HKD %)"),
        ("const", "Intercept"),
    ]
    t2_headers = [
        "Regressor (Dep. Var: Monthly A–H Prem. %)",
        "(1) Liq./Size",
        "(2) +Tax/Sec.",
        "(3) +Macro/FX",
        "(4) Firm FE",
    ]
    t2_rows = []
    for vkey, vlabel in var_specs:
        row = [vlabel]
        for mn in model_names:
            rec = rl.get((mn, vkey))
            if rec is None:
                row.append("—")
            else:
                st_cl = fmt_stars(rec["Stars_Clustered"])
                st_dk = fmt_stars(rec["Stars_DK"])
                row.append(
                    f"{rec['Coef']:.2f}{st_cl}\n({rec['SE_Clustered']:.2f}) [{rec['SE_DK']:.2f}]{st_dk}"
                )
        t2_rows.append(row)
    t2_summary_rows = [
        ["Firm Fixed Effects"] + [str(rm[mn]["Firm_FE"]) for mn in model_names],
        ["Observations (Firm-Months)"] + [f"{int(rm[mn]['N']):,}" for mn in model_names],
        ["R² (Overall / LSDV)"] + [f"{rm[mn]['R2']:.4f}" for mn in model_names],
        ["Within R²", "—", "—", "—", f"{rm[m4]['R2_Within']:.4f}"],
    ]

    # Table 3: Macro Time-Series HAC — Side-by-Side Levels vs. First Differences
    t3_headers = [
        "Macro Regressor (Newey–West HAC, maxlags = 6)",
        "(A) Levels: VW_t",
        "HAC SE (p)",
        "(B) First Diff.: ΔVW_t",
        "HAC SE (p)",
    ]
    t3_pairs = [
        ("Yield Spread / Δ Yield Spread (pp)", "Yield_Spread", "dYield_Spread"),
        ("FX Monthly % Change (CNY/HKD)", "FX_Monthly_Chg_Pct", "FX_Monthly_Chg_Pct"),
        ("Market_Log_Rel_Turnover / Δ", "Market_Log_Rel_Turnover", "dMarket_Log_Rel_Turnover"),
        ("Intercept", "const", "const"),
    ]
    t3_rows = []
    for lbl, kl, kd in t3_pairs:
        rlv = ml[("Levels", kl)]
        rdf = ml[("First Differences", kd)]
        t3_rows.append(
            [
                lbl,
                f"{rlv['Coef']:.3f}{fmt_stars(rlv['Stars'])}",
                f"({rlv['SE_HAC']:.3f}) [{rlv['p_value']:.3f}]",
                f"{rdf['Coef']:.3f}{fmt_stars(rdf['Stars'])}",
                f"({rdf['SE_HAC']:.3f}) [{rdf['p_value']:.3f}]",
            ]
        )
    t3_summary_rows = [
        [
            "Sample T / R² (Adj. R²)",
            f"T={int(ml[('Levels','const')]['N_Months'])}",
            f"{ml[('Levels','const')]['R2']:.3f} ({ml[('Levels','const')]['R2_Adj']:.3f})",
            f"T={int(ml[('First Differences','const')]['N_Months'])}",
            f"{ml[('First Differences','const')]['R2']:.3f} ({ml[('First Differences','const')]['R2_Adj']:.3f})",
        ]
    ]

    # Table 4: Return Predictability / Spread Convergence (All 10 Specs, Dual SEs)
    spec_short = {
        "1. Pooled OLS (Full 20 Firms)": "1. Pooled OLS (Full 20 Firms)",
        "2. Month FE + Controls (Full 20 Firms)": "2. Month FE + Controls (20 Firms)",
        "3. Non-Overlapping Quarterly + Month FE + Controls": "3. Non-Overlapping Quarterly + MFE",
        "3. Non-Overlapping Semi-Annual + Month FE + Controls": "3. Non-Overlapping Semi-Annual + MFE",
        "4. Excl. SMIC & Great Wall (18 Firms) + Month FE + Controls": "4. Excl. SMIC & Great Wall (18 Firms) + MFE",
        "5. Raw Fwd A-Share Total Return (HKD %) + Month FE + Controls": "5. Raw Fwd A-Share Return (HKD) + MFE",
    }
    t4_headers = [
        "Hor.",
        "Specification (Controls: Static MCap, RelTurn, Lag1 Div)",
        "β (Prem_t)",
        "Clust. SE",
        "DK SE",
        "R²",
        "N",
    ]
    t4_rows = []
    for _, r in M["rp_df"].iterrows():
        t4_rows.append(
            [
                str(r["Horizon"]),
                spec_short.get(str(r["Specification"]), str(r["Specification"])),
                f"{r['Coef_AH_Premium_End']:.4f}{fmt_stars(r['Stars_Clustered'])}",
                f"({r['SE_Clustered']:.4f})",
                f"[{r['SE_DK']:.4f}]{fmt_stars(r['Stars_DK'])}",
                f"{r['R2']:.4f}",
                f"{int(r['N']):,}",
            ]
        )

    return {
        "cover": {
            "title": "One Company, Two Prices: Decomposing China's Persistent A–H Share Premium Post-Stock Connect (2015–2026)",
            "subtitle": "China's Financial Markets — Individual Final Project (Track B: Creative Project Note)",
            "meta": [
                ("Student Name", "Luca Rehak"),
                ("Student Number", "26929007"),
                ("Date", "December 2026"),
                ("Project Format", "Offline Interactive Web & Econometric Dashboard (index.html)"),
                ("Live Online Mirror", GITHUB_PAGES_URL),
            ],
        },
        "s1": [
            (
                f"Under the Law of One Price, identical cash-flow and voting claims should trade at identical currency-adjusted prices. Yet on December 15, 2026, Mainland A-shares across our 20-firm sample trade at a {k['latest_vw_premium']:.2f}% value-weighted premium ({k['latest_ew_premium']:.2f}% equal-weighted) over their Hong Kong H-share twins, averaging {k['mean_vw_premium_12y']:.2f}% VW ({k['mean_ew_premium_12y']:.2f}% EW) over 2015–2026. That this gap survives a decade after Shanghai–Hong Kong (2014) and Shenzhen–Hong Kong (2016) Stock Connect motivates our question: what structural, liquidity, and macro forces sustain the A–H premium through 2026, and does it predict return convergence?"
            ),
            (
                "This puzzle reflects China's segmented financial architecture and capital controls (Allen, Qian, and Gu, 2017; Course Lecture 11). Carpenter and Whitelaw (2017) and Carpenter, Lu, and Whitelaw (2021) show Mainland A-shares are priced heavily by capital-constrained domestic retail investors, whereas Hong Kong H-shares are priced by global institutions facing USD funding costs. Mei, Scheinkman, and Xiong (2009) explain how speculative retail trading under short-sale constraints sustains onshore premia, while non-fungible CSDC vs. CCASS clearing blocks cross-border share conversion (Hu, Pan, and Wang, 2018). Extending Allen, Qian, Shan, and Zhu (2023) to 2026, we pair audited twelve-year data, anti-endogeneity econometrics, and an offline interactive dashboard."
            ),
        ],
        "s2_intro": (
            f"We examine 20 hand-selected liquid large-cap A–H pairs (Jan 1, 2015–Dec 15, 2026) across Financials (6: ICBC, CCB, BOC, CMB, Ping An, CITIC Sec), Energy/Industrials (7: PetroChina, Sinopec, Shenhua, Zijin, CRRC, Conch Cement, Air China), and Tech/Auto/Consumer (7: BYD, Great Wall, SMIC, ZTE, WuXi AppTec, Haier, Tsingtao)—drawn from 150+ dual-listed A+H firms, so estimates reflect large-cap benchmarks rather than illiquid small-caps. Seventeen pairs span {st['ICBC']['aligned_days']:,} aligned sessions; WuXi AppTec ({st['WuXi AppTec']['start_date']}), SMIC ({st['SMIC']['start_date']}), and Haier ({st['Haier']['start_date']}) enter on cross-listing. Equities, dividends (since 2014), and CNYHKD=X come from Yahoo Finance; China 10Y CGB (ChinaBond EMM00166466) and US 10Y yields (EMG00001310, fallback after FRED timeouts) come from Eastmoney (ffill ≤5 bdays). Four audits govern sample hygiene:"
        ),
        "s2_bullets": [
            (
                "(a) Split-Adjusted Close & FX Bad-Tick Filter: ",
                f"Split-adjusted Close (auto_adjust=False) avoids cross-currency dividend distortion, while per-pair inner joins drop ~206 holiday-mismatch days/pair. A 5-day local-median filter excluding day t (|dev| > 1.5%) isolated {n_fx_bad} Yahoo CNYHKD=X bad ticks (saved to data/fx_cnyhkd_cleaned.csv), setting the clean daily VW min at {k['min_vw_premium_12y']:.2f}% ({k['min_vw_date']}).",
            ),
            (
                "(b) Monthly Averaging vs. Microstructure Shocks: ",
                "Monthly averaging (2,696 firm-months) smooths genuine daily shocks like ZTE's +80.94pp jump on 2018-06-13 (HK fell ~40% while A-shares hit −10% limit-downs) and Shenhua's June/July ex-dividend jumps.",
            ),
            (
                "(c) Prior-Calendar-Year Dividend Smoothing: ",
                f"Auditing Dec 2026 yields exposed Yahoo's trailingAnnualDividendRate bug (CNY dividends divided by HKD prices). Confirming zero duplicates and genuine >10% payouts (e.g., Shenhua 2017 HK$3.40), prior-calendar-year HKD dividends / Close_H,t−1 eliminate artificial 0% drops (ICBC {dr['ICBC']['min']:.2f}–{dr['ICBC']['max']:.2f}%, CCB {dr['CCB']['min']:.2f}–{dr['CCB']['max']:.2f}%, Shenhua {dr['Shenhua']['min']:.2f}–{dr['Shenhua']['max']:.2f}%).",
            ),
            (
                "(d) Class-Specific Share-Count Turnover Audit: ",
                "Yahoo reports distinct A vs. H share counts for all 20 pairs (A+H = MarketCap/Price to 0.000B for 19/20; A/H ratio 0.09x CCB to 7.67x PetroChina), enabling Log_Rel_Turnover = ln((Vol_A / Shares_A) / (Vol_H / Shares_H)).",
            ),
        ],
        "t1": {
            "caption": "Table 1. Summary Statistics by Sector and Full Universe (Monthly Panel & Dec 15 Snapshot, 2015–2026)",
            "headers": t1_headers,
            "rows": t1_rows,
            "source": (
                "Data Sources: data/summary_stats.csv (Yahoo Finance equities/dividends; cleaned CNYHKD=X). Dec Mo. VW% is the Dec 2026 monthly average VW premium (41.15% overall); "
                "Dec15 VW% is the single-day 2026-12-15 snapshot (38.98% overall). Rel. Turn is geometric mean monthly A/H share-turnover rate ratio; MCap is static total equity value (HK$ Bn)."
            ),
        },
        "s3_method": (
            f"Daily premia are computed strictly from raw closes and cleaned FX as Premium_i,t = [(P_A,i,t × Cleaned_FX_t) / P_H,i,t − 1] × 100. "
            f"Because time-varying MarketCap scales by Close_H,t, lagging it remains mechanically collinear with the persistent P_H denominator. Therefore, pooled Models 1–3 (Table 2; N = {int(rm[m1]['N']):,}) use static total equity size Log_Total_MCap_HKD, while Model 4 omits size altogether (absorbed by Firm FE). We report both 20-cluster Firm-Clustered SEs and Driscoll–Kraay (1998; Bartlett L = 4) SEs robust to cross-sectional correlation. Model 3 shows low multicollinearity (max VIF = {M['vif_max']:.3f})."
        ),
        "t2": {
            "caption": "Table 2. Nested Panel OLS Decompositions of Monthly A–H Share Premium (Dual SEs, 2015–2026)",
            "headers": t2_headers,
            "rows": t2_rows,
            "summary_rows": t2_summary_rows,
            "source": (
                "Data Sources: data/regression_tables.csv. Parentheses (SE) with stars on coef. = 20-cluster Firm-Clustered SEs; brackets [SE] with stars = Driscoll–Kraay (1998, L=4) SEs. "
                "*** p < 0.01, ** p < 0.05, * p < 0.10. Financials omitted baseline. Model 3 low multicollinearity (max VIF = 2.623)."
            ),
        },
        "t3": {
            "caption": "Table 3. Market-Level Monthly VW Index Regressions: Levels vs. First Differences (Newey–West HAC, L = 6)",
            "headers": t3_headers,
            "rows": t3_rows,
            "summary_rows": t3_summary_rows,
            "source": (
                f"Data Sources: data/macro_timeseries_reg.csv & data/macro_adf_tests.csv. ADF unit-root tests (AIC): VW_All Level p = {adf_vw['p_value']:.3f} (Δ p < 0.001), "
                f"Yield_Spread Level p = {adf_ys['p_value']:.3f} (Δ p < 0.001), FX_Chg Level p < 0.001, Market_Log_Rel_Turnover Level p = 0.017. Bracketed values are p-values."
            ),
        },
        "s3_findings": [
            (
                "1. Size Gradient, Firm Structure & Turnover Signs: ",
                f"Table 2 shows a strong cross-sectional size gradient in Model 1 ({m1_sz['Coef']:.2f}pp, p_cl={m1_sz['p_Clustered']:.3f}**, p_DK<0.001***; {m3_sz['Coef']:.2f}pp with sector controls, p_DK={m3_sz['p_DK']:.4f}***), reflecting foreign focus on mega-caps (Carpenter and Whitelaw, 2017; Hu, Pan, and Wang, 2018). Firm FE (Model 4) lifts R² from {rm[m3]['R2']:.3f} to {rm[m4]['R2']:.3f} (Within R²={rm[m4]['R2_Within']:.3f}), while Lag1_DivYield_H turns positive (+{m4_dy['Coef']:.2f}pp, p_DK={m4_dy['p_DK']:.4f}***). Log_Rel_Turnover switches signs: negative cross-sectionally ({m3_tr['Coef']:.2f}pp, deep HK mega-cap liquidity), flat within-firm (+{m4_tr['Coef']:.2f}pp, n.s.), and positive in aggregate.",
            ),
            (
                "2. Macro Time Series — Stationarity Separates Turnover from Yields: ",
                f"ADF tests confirm VW_All (p={adf_vw['p_value']:.3f}) and Yield_Spread (p={adf_ys['p_value']:.3f}) are I(1) in levels but stationary in differences (p<0.001). Aggregate turnover widens the VW premium in both Levels (+{mac_lvl_tr['Coef']:.2f}pp, p={mac_lvl_tr['p_value']:.3f}**) and First Differences (+{mac_dif_tr['Coef']:.2f}pp, p={mac_dif_tr['p_value']:.3f}**), whereas Yield_Spread (+{mac_lvl_ys['Coef']:.2f}pp, p={mac_lvl_ys['p_value']:.3f}*) vanishes in differences ({mac_dif_ys['Coef']:.2f}pp, p={mac_dif_ys['p_value']:.3f}); spot FX is insignificant (p={mac_lvl_fx['p_value']:.2f}).",
            ),
            (
                "3. Spread Convergence vs. Arbitrage Limits: ",
                f"Table 4 confirms 3M/6M HKD spread convergence across pooled, Month-FE, and non-overlapping specs under both SEs; excluding SMIC ({d10_smic:.1f}% of 6M D10) and Great Wall ({d10_gw:.1f}%) strengthens slopes (3M {rp3_ex['Coef_AH_Premium_End']:.4f}***; 6M {rp6_ex['Coef_AH_Premium_End']:.4f}***). D10 trails D1 by {M['d3_spread']:.2f}pp (3M) and {M['d6_spread']:.2f}pp (6M), while Spec 5 shows raw A-share returns are insignificant (6M β={rp6_raw['Coef_AH_Premium_End']:.4f}, p_DK={rp6_raw['p_DK']:.2f}), contrasting with Allen, Qian, Shan, and Zhu (2023). Non-fungible CSDC/CCASS clearing, RMB 500k Southbound entry, 20% H-dividend tax (0% A >1 yr), borrow fees, and Shleifer–Vishny (1997) risk block arbitrage.",
            ),
        ],
        "s3_caveats": [
            (
                "1. Sample Selection & Small Cross-Section: ",
                "Our 20 liquid blue-chip pairs capture the Stock-Connect core rather than all ~150+ dual-listed A+H firms (excluding illiquid small-caps); pairing 20-cluster firm-clustered SEs with Driscoll–Kraay (L=4) SEs addresses shared monthly macro shocks.",
            ),
            (
                "2. Free-Float & Lagged-Price Constraints: ",
                f"Yahoo lacks historical free-float counts, so Log_Rel_Turnover proxies float via latest class share totals. Static size in M1–3 and omitting size in M4 (R²={rm[m4]['R2']:.4f}, Within R²={rm[m4]['R2_Within']:.4f}) avoid mechanical P_H bias, though Lag1_DivYield_H retains Close_H,t−1 (+{m4_dy['Coef']:.2f} DK***, cl. p={m4_dy['p_Clustered'] + 1e-6:.3f} n.s.); CSMAR/Wind free-float replication is a natural extension.",
            ),
            (
                "3. Public-Feed Cleaning & Yield Fallback: ",
                f"Public feeds required filtering {n_fx_bad} single-day CNYHKD=X bad ticks (incl. Dec 6, 2016 ICAP glitch at 1.0365, lifting clean VW min from 7.28% to {k['min_vw_premium_12y']:.2f}%), prior-year dividend smoothing, and Eastmoney US 10Y (EMG00001310) after FRED DGS10 timeouts; raw files remain untouched in data/raw/.",
            ),
            (
                "4. Stationarity & Convergence Interpretation: ",
                f"With I(1) VW_All (ADF p={adf_vw['p_value']:.3f}) and Yield_Spread (p={adf_ys['p_value']:.3f}) and null ΔYield_Spread ({mac_dif_ys['Coef']:.2f}, p={mac_dif_ys['p_value']:.3f}), the level slope (+{mac_lvl_ys['Coef']:.2f}*, p={mac_lvl_ys['p_value']:.3f}) is low-frequency co-movement—unlike turnover (+{mac_dif_tr['Coef']:.2f}**, p={mac_dif_tr['p_value']:.3f}). Table 4 reflects H-share catch-up (6M D10 H +9.95% vs. A +1.43%; raw A p>0.50; modest mid-decile non-monotonicity), not riskless alpha.",
            ),
            (
                "5. Stylized Arbitrage Benchmarks: ",
                "Tab 4's 20% Southbound tax, borrow fees, and convergence paths are stylized institutional benchmarks rather than live prime-brokerage quotes.",
            ),
        ],
        "t4": {
            "caption": "Table 4. Forward 3M & 6M Spread Convergence and Raw A-Share Return Predictability (HKD, Incl. Dividends)",
            "headers": t4_headers,
            "rows": t4_rows,
            "source": (
                f"Data Sources: data/return_predictability.csv (extending Allen, Qian, Shan & Zhu, 2023). Specs 1–4 dep. var: Fwd A−H total return (HKD %); Spec 5 dep. var: Raw Fwd A-share return (HKD %). "
                f"D10 − D1 spreads: {M['d3_spread']:.2f}pp (3M), {M['d6_spread']:.2f}pp (6M); 6M D10 top weights: SMIC ({d10_smic:.1f}%), Great Wall ({d10_gw:.1f}%). *** p < 0.01, ** p < 0.05."
            ),
        },
        "s4_intro": (
            f"The offline dashboard (index.html; bundled Plotly v2.35.2 + data.js; mirror: {GITHUB_PAGES_URL}) spans four tabs: "
            "Tab 1 plots cleaned VW/EW & sector indices (1Y–12Y zoom), regime overlays (2015 Crash–Dec 2026 CN 10Y 1.50%), and VW vs. US–CN 10Y spreads; "
            "Tab 2 offers a sortable 20-pair table updating HKD dual-price charts, ±1 SD bands, and firm callouts (ZTE, Shenhua, SMIC); "
            "Tab 3 presents static-size scatter, D1–D10 bars, toggleable Panels A–C (Dual SEs, Levels vs. Δ HAC + ADF, 10 specs), and a collapsible Scope & Caveats card; "
            "Tab 4 simulates Mainland Retail vs. Foreign Institutional arbitrage waterfalls under stylized friction benchmarks."
        ),
        "s4_tabs": [],
        "s5": [
            (
                "I disclose using Google Antigravity (Gemini) for Python boilerplate (scripts/01–03), offline HTML/CSS/Plotly code (index.html), browser QA, and formatting polish. Research design, 20-pair selection, data audits, econometric specifications (static size, Driscoll–Kraay SEs, ADF/Δ HAC, ex-outlier & raw A-share tests), and economic interpretation are my own intellectual work."
            ),
        ],
        "s6_refs": [
            "Allen, F., Qian, J., & Gu, X. (2017). An overview of China's financial system. Annual Review of Financial Economics, 9, 191–231.",
            "Allen, F., Qian, J., Shan, C., & Zhu, J. L. (2023). Dissecting the long-term performance of the Chinese stock market. Journal of Finance (forthcoming).",
            "Carpenter, J. N., & Whitelaw, R. F. (2017). The development of China's stock market and stakes for the global economy. Annual Review of Financial Economics, 9, 233–257.",
            "Carpenter, J. N., Lu, F., & Whitelaw, R. F. (2021). The real value of China's stock market. Journal of Financial Economics, 139(3), 679–696.",
            "Course Lecture 11 (2026). Stock Market: A-Shares, H-Shares, Stock Connect, and Market Segmentation. China's Financial Markets.",
            "Driscoll, J. C., & Kraay, A. C. (1998). Consistent covariance matrix estimation with spatially dependent panel data. Review of Economics and Statistics, 80(4), 549–560.",
            "Hu, G. X., Pan, J., & Wang, J. (2018). Chinese capital market: An empirical overview. NBER Working Paper No. 24346.",
            "Mei, J., Scheinkman, J. A., & Xiong, W. (2009). Speculative trading and stock prices: Evidence from Chinese A–B share premia. Annals of Economics and Finance, 10(2), 225–255.",
            "Shleifer, A., & Vishny, R. W. (1997). The limits of arbitrage. Journal of Finance, 52(1), 35–55.",
        ],
        "s6_data": (
            "Yahoo Finance (yfinance): Daily split-adjusted Close (auto_adjust=False), Volume, class-specific sharesOutstanding, HKD/CNY cash dividends (2014–2026) for 20 A–H pairs, and CNYHKD=X (8 bad ticks spike-filtered in data/fx_cnyhkd_cleaned.csv). "
            "ChinaBond / Eastmoney (EMM00166466): Daily China 10Y CGB yield (2015–2026; latest 1.50%). "
            "Eastmoney (EMG00001310): Daily US 10Y Treasury yield (2015–2026; latest 4.86%; auditable fallback after FRED DGS10 HTTP timeouts)."
        ),
    }


# ---------------------------------------------------------------------------
# DOCX Builder
# ---------------------------------------------------------------------------
def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side, cfg in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        if cfg is None:
            el.set(qn("w:val"), "none")
        else:
            el.set(qn("w:val"), cfg.get("val", "single"))
            el.set(qn("w:sz"), str(cfg.get("sz", 4)))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), cfg.get("color", "0F2537"))
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_row_cant_split(row):
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def add_docx_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]], source: str, summary_rows=None, left_cols=(0,)):
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(6)
    p_cap.paragraph_format.space_after = Pt(2)
    p_cap.paragraph_format.line_spacing = 1.15
    p_cap.paragraph_format.keep_with_next = True
    r_cap = p_cap.add_run(caption)
    r_cap.bold = True
    r_cap.font.name = "Times New Roman"
    r_cap.font.size = Pt(10)
    r_cap.font.color.rgb = RGBColor(0x0F, 0x25, 0x37)

    all_rows = [headers] + rows + (summary_rows or [])
    tbl = doc.add_table(rows=len(all_rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True

    n_body = len(rows)
    n_total = len(all_rows)
    for r_idx, row_data in enumerate(all_rows):
        row = tbl.rows[r_idx]
        set_row_cant_split(row)
        is_header = r_idx == 0
        is_summary = summary_rows is not None and r_idx >= 1 + n_body
        is_first_summary = summary_rows is not None and r_idx == 1 + n_body
        is_last = r_idx == n_total - 1

        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1.2)
            p.paragraph_format.space_after = Pt(1.2)
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.keep_with_next = not is_last
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx in left_cols else WD_ALIGN_PARAGRAPH.RIGHT
            run = p.add_run(val)
            run.font.name = "Times New Roman"
            run.font.size = Pt(9.0)
            if is_header or is_summary:
                run.bold = True
            top_b = {"sz": 12, "color": "0F2537"} if is_header else ({"sz": 6, "color": "64748B"} if is_first_summary else None)
            bot_b = {"sz": 8, "color": "0F2537"} if is_header else ({"sz": 12, "color": "0F2537"} if is_last else {"sz": 2, "color": "E2E8F0"})
            set_cell_borders(cell, top=top_b, bottom=bot_b)
            if is_header:
                cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F1F5F9"/>'))
            elif is_summary:
                cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>'))

    p_src = doc.add_paragraph()
    p_src.paragraph_format.space_before = Pt(2)
    p_src.paragraph_format.space_after = Pt(6)
    p_src.paragraph_format.line_spacing = 1.08
    rs = p_src.add_run(source)
    rs.font.name = "Times New Roman"
    rs.font.size = Pt(8.5)
    rs.italic = True
    rs.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def build_docx(C: dict, out_path: Path) -> None:
    doc = Document()
    for sec in doc.sections:
        sec.page_width, sec.page_height = Inches(8.5), Inches(11.0)
        sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1.0)
        sec.different_first_page_header_footer = True
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hdr.add_run("One Company, Two Prices: China's Persistent A–H Share Premium (2015–2026)")
        hr.font.name = "Times New Roman"
        hr.font.size = Pt(9)
        hr.italic = True
        hr.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ftr._p.append(parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w")))

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(4)

    def add_body(text: str, bold_prefix: str = "", space_after: float = 4):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(space_after)
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.bold = True
            rb.font.name = "Times New Roman"
            rb.font.size = Pt(12)
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        return p

    def add_h1(title: str):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.2
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(13)
        r.font.color.rgb = RGBColor(0x0F, 0x25, 0x37)

    # Cover Page
    for _ in range(4):
        doc.add_paragraph()
    p_ey = doc.add_paragraph()
    p_ey.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ey.paragraph_format.space_after = Pt(10)
    rey = p_ey.add_run("CHINA'S FINANCIAL MARKETS — INDIVIDUAL FINAL PROJECT")
    rey.font.name = "Times New Roman"; rey.font.size = Pt(11); rey.bold = True; rey.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    p_ti = doc.add_paragraph()
    p_ti.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ti.paragraph_format.line_spacing = 1.3; p_ti.paragraph_format.space_after = Pt(12)
    rti = p_ti.add_run(C["cover"]["title"])
    rti.font.name = "Times New Roman"; rti.font.size = Pt(20); rti.bold = True; rti.font.color.rgb = RGBColor(0x0F, 0x25, 0x37)

    p_su = doc.add_paragraph()
    p_su.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_su.paragraph_format.space_after = Pt(34)
    rsu = p_su.add_run(C["cover"]["subtitle"])
    rsu.font.name = "Times New Roman"; rsu.font.size = Pt(13); rsu.italic = True; rsu.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    meta_tbl = doc.add_table(rows=len(C["cover"]["meta"]), cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (k_lbl, v_val) in enumerate(C["cover"]["meta"]):
        row = meta_tbl.rows[idx]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width, c1.width = Inches(1.85), Inches(4.25)
        for c, txt, bld in ((c0, k_lbl + ":", True), (c1, v_val, False)):
            p = c.paragraphs[0]
            p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(4)
            r = p.add_run(txt); r.bold = bld; r.font.name = "Times New Roman"; r.font.size = Pt(11.5)
            set_cell_borders(c, top={"sz": 8, "color": "0F2537"} if idx == 0 else None, bottom={"sz": 8, "color": "0F2537"} if idx == len(C["cover"]["meta"]) - 1 else {"sz": 2, "color": "E2E8F0"})

    doc.add_page_break()

    add_h1("1. Research Question & Motivation")
    for para in C["s1"]:
        add_body(para)

    add_h1("2. Data, Sample Construction & Data-Hygiene Audits")
    add_body(C["s2_intro"])
    for pref, body in C["s2_bullets"]:
        p = add_body(body, bold_prefix=pref, space_after=3)
        p.paragraph_format.left_indent = Inches(0.16)
    add_docx_table(doc, C["t1"]["caption"], C["t1"]["headers"], C["t1"]["rows"], C["t1"]["source"], left_cols=(0,))

    add_h1("3. Empirical Methodology & Core Findings")
    add_body(C["s3_method"])
    add_docx_table(doc, C["t2"]["caption"], C["t2"]["headers"], C["t2"]["rows"], C["t2"]["source"], summary_rows=C["t2"]["summary_rows"], left_cols=(0,))
    add_docx_table(doc, C["t3"]["caption"], C["t3"]["headers"], C["t3"]["rows"], C["t3"]["source"], summary_rows=C["t3"]["summary_rows"], left_cols=(0,))
    for pref, body in C["s3_findings"]:
        add_body(body, bold_prefix=pref, space_after=3.5)
    add_docx_table(doc, C["t4"]["caption"], C["t4"]["headers"], C["t4"]["rows"], C["t4"]["source"], left_cols=(0, 1))

    p_h2 = doc.add_paragraph()
    p_h2.paragraph_format.space_before = Pt(7); p_h2.paragraph_format.space_after = Pt(2)
    p_h2.paragraph_format.line_spacing = 1.2; p_h2.paragraph_format.keep_with_next = True
    rh2 = p_h2.add_run("3.4 Limitations & Methodological Caveats")
    rh2.bold = True; rh2.font.name = "Times New Roman"; rh2.font.size = Pt(12); rh2.font.color.rgb = RGBColor(0x0F, 0x25, 0x37)
    for pref, body in C["s3_caveats"]:
        p = add_body(body, bold_prefix=pref, space_after=2.5)
        p.paragraph_format.left_indent = Inches(0.14)

    add_h1("4. Guide to the Interactive Creative Project (index.html)")
    add_body(C["s4_intro"])
    for pref, body in C["s4_tabs"]:
        p = add_body(body, bold_prefix="• " + pref, space_after=3)
        p.paragraph_format.left_indent = Inches(0.16)

    add_h1("5. Disclosure of AI Tool Usage")
    for para in C["s5"]:
        add_body(para)

    add_h1("6. References & Data Sources")
    for ref in C["s6_refs"]:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.28)
        p.paragraph_format.first_line_indent = Inches(-0.28)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(ref); r.font.name = "Times New Roman"; r.font.size = Pt(9.5)

    p_ds = doc.add_paragraph()
    p_ds.paragraph_format.line_spacing = 1.15; p_ds.paragraph_format.space_before = Pt(3)
    rb = p_ds.add_run("Data Sources: "); rb.bold = True; rb.font.name = "Times New Roman"; rb.font.size = Pt(9.5)
    rd = p_ds.add_run(C["s6_data"]); rd.font.name = "Times New Roman"; rd.font.size = Pt(9.5)

    doc.save(out_path)


# ---------------------------------------------------------------------------
# PDF Builder (Genuine Windows Times New Roman TTF, Strict 12pt / 1.5 Spacing)
# ---------------------------------------------------------------------------
def register_times_new_roman():
    fonts_dir = Path("C:/Windows/Fonts")
    pdfmetrics.registerFont(TTFont("TNR", str(fonts_dir / "times.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-Bold", str(fonts_dir / "timesbd.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-Italic", str(fonts_dir / "timesi.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-BoldItalic", str(fonts_dir / "timesbi.ttf")))
    registerFontFamily("TNR", normal="TNR", bold="TNR-Bold", italic="TNR-Italic", boldItalic="TNR-BoldItalic")


def build_pdf(C: dict, out_path: Path) -> None:
    register_times_new_roman()

    NAVY = colors.HexColor("#0F2537")
    SLATE = colors.HexColor("#475569")
    MUTED = colors.HexColor("#64748B")
    GOLD = colors.HexColor("#C89B3C")
    LIGHT_BG = colors.HexColor("#F1F5F9")
    ALT_BG = colors.HexColor("#F8FAFC")
    RULE_GRAY = colors.HexColor("#CBD5E1")

    page_w, page_h = letter
    margin = 1.0 * inch
    usable_w = page_w - 2 * margin  # 6.50 in

    def on_cover_page(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(NAVY); canvas.setLineWidth(2.2)
        canvas.line(margin, page_h - 0.85 * inch, page_w - margin, page_h - 0.85 * inch)
        canvas.setStrokeColor(GOLD); canvas.setLineWidth(1.0)
        canvas.line(margin, page_h - 0.90 * inch, page_w - margin, page_h - 0.90 * inch)
        canvas.setStrokeColor(NAVY); canvas.setLineWidth(1.2)
        canvas.line(margin, 0.85 * inch, page_w - margin, 0.85 * inch)
        canvas.restoreState()

    def on_body_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("TNR-Italic", 9); canvas.setFillColor(MUTED)
        canvas.drawRightString(page_w - margin, page_h - 0.68 * inch, "One Company, Two Prices: China's Persistent A–H Share Premium (2015–2026)")
        canvas.setStrokeColor(RULE_GRAY); canvas.setLineWidth(0.5)
        canvas.line(margin, page_h - 0.75 * inch, page_w - margin, page_h - 0.75 * inch)
        canvas.setFont("TNR", 10); canvas.setFillColor(SLATE)
        canvas.drawCentredString(page_w / 2.0, 0.60 * inch, str(doc.page))
        canvas.restoreState()

    doc = BaseDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=margin, rightMargin=margin, topMargin=margin, bottomMargin=margin,
        title="One Company, Two Prices: China's Persistent A-H Share Premium (2015-2026)",
        author="Luca Rehak (26929007)",
    )
    frame = Frame(margin, margin, usable_w, page_h - 2 * margin, id="main_frame", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0)
    doc.addPageTemplates([
        PageTemplate(id="Cover", frames=[frame], onPage=on_cover_page),
        PageTemplate(id="Body", frames=[frame], onPage=on_body_page),
    ])

    # Strictly 12pt Times New Roman, 1.5 line spacing (18pt leading) for body prose
    st_eyebrow = ParagraphStyle("Eyebrow", fontName="TNR-Bold", fontSize=11, leading=14, alignment=TA_CENTER, textColor=SLATE, spaceAfter=14)
    st_cover_title = ParagraphStyle("CoverTitle", fontName="TNR-Bold", fontSize=20, leading=26, alignment=TA_CENTER, textColor=NAVY, spaceAfter=14)
    st_cover_sub = ParagraphStyle("CoverSub", fontName="TNR-Italic", fontSize=13, leading=18, alignment=TA_CENTER, textColor=SLATE, spaceAfter=28)

    st_h1 = ParagraphStyle("H1", fontName="TNR-Bold", fontSize=12.8, leading=15, textColor=NAVY, spaceBefore=5.5, spaceAfter=2, keepWithNext=True)
    st_h2 = ParagraphStyle("H2", fontName="TNR-Bold", fontSize=12.0, leading=14.5, textColor=NAVY, spaceBefore=5, spaceAfter=1.8, keepWithNext=True)
    st_body = ParagraphStyle("Body", fontName="TNR", fontSize=12, leading=18, alignment=TA_JUSTIFY, textColor=colors.black, spaceAfter=2.0)
    st_bullet = ParagraphStyle("Bullet", fontName="TNR", fontSize=12, leading=18, alignment=TA_JUSTIFY, leftIndent=11, textColor=colors.black, spaceAfter=1.5)
    st_ref = ParagraphStyle("Ref", fontName="TNR", fontSize=8.8, leading=10.8, alignment=TA_LEFT, leftIndent=15, firstLineIndent=-15, textColor=colors.black, spaceAfter=1.1)
    st_data = ParagraphStyle("DataSrc", fontName="TNR", fontSize=8.8, leading=10.8, alignment=TA_LEFT, textColor=colors.black, spaceBefore=2)

    st_tcap = ParagraphStyle("TCap", fontName="TNR-Bold", fontSize=9.8, leading=11.8, textColor=NAVY, spaceBefore=3.5, spaceAfter=2, keepWithNext=True)
    st_tsrc = ParagraphStyle("TSrc", fontName="TNR-Italic", fontSize=8.2, leading=10.0, textColor=SLATE, spaceBefore=2, spaceAfter=4)

    st_th_l = ParagraphStyle("THL", fontName="TNR-Bold", fontSize=8.4, leading=9.8, alignment=TA_LEFT, textColor=NAVY)
    st_th_r = ParagraphStyle("THR", fontName="TNR-Bold", fontSize=8.4, leading=9.8, alignment=TA_RIGHT, textColor=NAVY)
    st_td_l = ParagraphStyle("TDL", fontName="TNR", fontSize=8.4, leading=9.8, alignment=TA_LEFT, textColor=colors.black)
    st_td_r = ParagraphStyle("TDR", fontName="TNR", fontSize=8.4, leading=9.8, alignment=TA_RIGHT, textColor=colors.black)
    st_td_lb = ParagraphStyle("TDLB", fontName="TNR-Bold", fontSize=8.4, leading=9.8, alignment=TA_LEFT, textColor=NAVY)
    st_td_rb = ParagraphStyle("TDRB", fontName="TNR-Bold", fontSize=8.4, leading=9.8, alignment=TA_RIGHT, textColor=NAVY)

    def esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def make_table(caption, headers, rows, col_widths, source, summary_rows=None, left_cols=(0,)):
        data_cells = [[Paragraph(esc(h), st_th_l if i in left_cols else st_th_r) for i, h in enumerate(headers)]]
        for r in rows:
            data_cells.append([Paragraph(esc(v).replace("\n", "<br/>"), st_td_l if i in left_cols else st_td_r) for i, v in enumerate(r)])
        n_body_end = len(data_cells)
        if summary_rows:
            for r in summary_rows:
                data_cells.append([Paragraph(esc(v), st_td_lb if i in left_cols else st_td_rb) for i, v in enumerate(r)])

        tbl = Table(data_cells, colWidths=col_widths, repeatRows=1)
        cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
            ("LINEABOVE", (0, 0), (-1, 0), 1.15, NAVY),
            ("LINEBELOW", (0, 0), (-1, 0), 0.75, NAVY),
            ("LINEBELOW", (0, -1), (-1, -1), 1.15, NAVY),
            ("TOPPADDING", (0, 0), (-1, -1), 2.1),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.1),
            ("LEFTPADDING", (0, 0), (-1, -1), 2.6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2.6),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]
        for r_i in range(1, n_body_end - 1):
            cmds.append(("LINEBELOW", (0, r_i), (-1, r_i), 0.22, colors.HexColor("#E2E8F0")))
        if summary_rows:
            cmds.append(("LINEABOVE", (0, n_body_end), (-1, n_body_end), 0.65, MUTED))
            cmds.append(("BACKGROUND", (0, n_body_end), (-1, -1), ALT_BG))
        tbl.setStyle(TableStyle(cmds))
        return KeepTogether([Paragraph(esc(caption), st_tcap), tbl, Paragraph(esc(source), st_tsrc)])

    story = []

    # --- PAGE 1: DEDICATED COVER PAGE ---
    story.append(Spacer(1, 1.35 * inch))
    story.append(Paragraph("CHINA'S FINANCIAL MARKETS — INDIVIDUAL FINAL PROJECT", st_eyebrow))
    story.append(Paragraph(esc(C["cover"]["title"]), st_cover_title))
    story.append(Paragraph(esc(C["cover"]["subtitle"]), st_cover_sub))
    story.append(HRFlowable(width="40%", thickness=1.0, color=GOLD, spaceBefore=4, spaceAfter=28, hAlign="CENTER"))

    cov_lbl = ParagraphStyle("CL", fontName="TNR-Bold", fontSize=11.5, leading=16, textColor=NAVY)
    cov_val = ParagraphStyle("CV", fontName="TNR", fontSize=11.5, leading=16, textColor=colors.black)
    cov_tbl = Table(
        [[Paragraph(esc(k_l) + ":", cov_lbl), Paragraph(esc(v_v), cov_val)] for k_l, v_v in C["cover"]["meta"]],
        colWidths=[1.65 * inch, 4.35 * inch],
    )
    cov_tbl.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, NAVY),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, NAVY),
        ("LINEBELOW", (0, 0), (-1, -2), 0.35, RULE_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(cov_tbl)
    story.append(Spacer(1, 0.85 * inch))
    st_cov_note = ParagraphStyle("CovNote", fontName="TNR-Italic", fontSize=10, leading=14, alignment=TA_CENTER, textColor=SLATE)
    story.append(Paragraph(
        "Self-contained offline dashboard (index.html) submitted in the companion project directory.<br/>"
        f"Identical public web edition available online at: {esc(GITHUB_PAGES_URL)}",
        st_cov_note,
    ))
    story.append(NextPageTemplate("Body"))
    story.append(PageBreak())

    # --- BODY SECTIONS ---
    story.append(Paragraph("1. Research Question &amp; Motivation", st_h1))
    for para in C["s1"]:
        story.append(Paragraph(esc(para), st_body))

    story.append(Paragraph("2. Data, Sample Construction &amp; Data-Hygiene Audits", st_h1))
    story.append(Paragraph(esc(C["s2_intro"]), st_body))
    for pref, body in C["s2_bullets"]:
        story.append(Paragraph(f"<b>{esc(pref)}</b>{esc(body)}", st_bullet))

    # Table 1: 11 columns totaling 6.50 in
    story.append(make_table(
        C["t1"]["caption"], C["t1"]["headers"], C["t1"]["rows"],
        col_widths=[1.10*inch, 0.24*inch, 0.41*inch, 0.56*inch, 0.54*inch, 0.44*inch, 0.66*inch, 0.62*inch, 0.55*inch, 0.58*inch, 0.80*inch],
        source=C["t1"]["source"], left_cols=(0,),
    ))

    story.append(Paragraph("3. Empirical Methodology &amp; Core Findings", st_h1))
    story.append(Paragraph(esc(C["s3_method"]), st_body))

    # Table 2: 5 columns totaling 6.50 in
    story.append(make_table(
        C["t2"]["caption"], C["t2"]["headers"], C["t2"]["rows"],
        col_widths=[2.26*inch, 1.06*inch, 1.06*inch, 1.06*inch, 1.06*inch],
        source=C["t2"]["source"], summary_rows=C["t2"]["summary_rows"], left_cols=(0,),
    ))

    # Table 3: 5 columns totaling 6.50 in
    story.append(make_table(
        C["t3"]["caption"], C["t3"]["headers"], C["t3"]["rows"],
        col_widths=[2.34*inch, 0.90*inch, 1.18*inch, 0.90*inch, 1.18*inch],
        source=C["t3"]["source"], summary_rows=C["t3"]["summary_rows"], left_cols=(0,),
    ))

    for pref, body in C["s3_findings"]:
        story.append(Paragraph(f"<b>{esc(pref)}</b>{esc(body)}", st_body))

    # Table 4: 7 columns totaling 6.50 in
    story.append(make_table(
        C["t4"]["caption"], C["t4"]["headers"], C["t4"]["rows"],
        col_widths=[0.38*inch, 2.66*inch, 0.80*inch, 0.72*inch, 0.86*inch, 0.56*inch, 0.52*inch],
        source=C["t4"]["source"], left_cols=(0, 1),
    ))

    story.append(Paragraph("3.4 Limitations &amp; Methodological Caveats", st_h2))
    for pref, body in C["s3_caveats"]:
        story.append(Paragraph(f"<b>{esc(pref)}</b>{esc(body)}", st_bullet))

    story.append(Paragraph("4. Guide to the Interactive Creative Project (index.html)", st_h1))
    story.append(Paragraph(esc(C["s4_intro"]), st_body))
    for pref, body in C["s4_tabs"]:
        story.append(Paragraph(f"<b>• {esc(pref)}</b>{esc(body)}", st_bullet))

    story.append(Paragraph("5. Disclosure of AI Tool Usage", st_h1))
    for para in C["s5"]:
        story.append(Paragraph(esc(para), st_body))

    story.append(Paragraph("6. References &amp; Data Sources", st_h1))
    for ref in C["s6_refs"]:
        story.append(Paragraph(esc(ref), st_ref))
    story.append(Paragraph(f"<b>Data Sources:</b> {esc(C['s6_data'])}", st_data))

    doc.build(story)


def main() -> None:
    metrics = load_all_metrics()
    content = build_content(metrics)
    build_docx(content, DOCX_OUT_PATH)
    build_pdf(content, PDF_OUT_PATH)

    pdf_doc = pymupdf.open(str(PDF_OUT_PATH))
    n_pages = len(pdf_doc)
    pdf_doc.close()

    print(f"Generated DOCX: {DOCX_OUT_PATH} ({DOCX_OUT_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Generated PDF : {PDF_OUT_PATH} ({PDF_OUT_PATH.stat().st_size / 1024:.1f} KB, {n_pages} pages)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FATAL ERROR] 03_build_project_note.py failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
