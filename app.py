from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from html import escape
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from course_signals import (
    SCREENING_RATIO_COLUMNS, SIGNALS, apply_filing_ratio_inputs, apply_verified_ratio_inputs, calculate_signals,
    rank_signals, recalculate_course_ratios, signal_inputs,
)
from advanced_research import (
    EXTRA_METRICS, PRESETS, insider_purchase_yield, load_earnings_snapshot, load_reported_eps, price_signals,
    THREE_YEAR_SNAPSHOT, load_three_year_earnings_snapshot, quote_earnings_yield, saved_tickers, update_watchlist,
)

st.set_page_config(
    page_title="Alsaidan Research", page_icon="◈", layout="wide", initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent
DATA_ROOT = next(
    (folder for folder in [ROOT / "US Expansion", ROOT / "TSX Expansion"]
     if all((folder / name).is_file() for name in ("universe.csv", "period_dates.csv"))),
    ROOT,
)
DATA_PATH = DATA_ROOT / "universe.csv"
PERIOD_DATES_PATH = DATA_ROOT / "period_dates.csv"
RATIO_INPUTS_PATH = ROOT / "ratio_recovered_inputs.csv"
FILING_INPUTS_PATH = ROOT / "filing_ratio_inputs.csv"
FX_RATES_PATH = ROOT / "ratio_fx_reference.csv"

st.markdown("""
<style>
:root {
    color-scheme: light;
    --northline-bg: #f8f7f4;
    --northline-surface: #fffefa;
    --northline-ink: #292622;
    --northline-muted: #615b52;
    --northline-border: #ded8ce;
    --northline-accent: #a9472b;
    --northline-buy: #17603e;
    --northline-sell: #a52d35;
}
.stApp { background: var(--northline-bg); color: var(--northline-ink); }
[data-testid="stMainBlockContainer"] { max-width: 97rem; padding-top: 4rem; }
.research-header {
    background: #f1ede6;
    border: 1px solid var(--northline-border);
    border-top: 3px solid var(--northline-accent);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 20px;
}
.research-header h1 {
    font-family: Georgia, "Times New Roman", serif;
    font-size: clamp(2.2rem, 4vw, 3.5rem);
    font-weight: 500;
    letter-spacing: -.035em;
    margin: 0;
    padding: 0;
}
.research-header p { margin: .5rem 0 0; color: var(--northline-muted); }
.overview-intro {
    background: #f7e9df;
    border: 1px solid #ead2c3;
    border-radius: 16px;
    margin: 16px 0 12px;
    padding: clamp(16px, 2.5vw, 28px);
}
.overview-intro h2 {
    color: #43281d;
    font-family: Georgia, "Times New Roman", serif;
    font-size: clamp(1.8rem, 3.5vw, 2.75rem);
    font-weight: 500;
    margin: 0;
    padding: 0;
}
.overview-intro p { color: #654638; margin: .65rem 0 0; max-width: 44rem; }
.market-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px 20px;
    background: var(--northline-surface);
    border: 1px solid var(--northline-border);
    border-radius: 12px;
    padding: 12px 16px;
}
.market-strip-item { display: flex; flex-wrap: wrap; gap: 2px 10px; align-items: baseline; }
.market-strip-item span { color: var(--northline-muted); }
.market-strip-item .market-up { color: var(--northline-buy); }
.market-strip-item .market-down { color: var(--northline-sell); }
.market-strip-item time { color: var(--northline-muted); font-size: .8rem; }
.calculation-card {
    background: #f7e9df;
    border: 1px solid #ead2c3;
    border-left: 4px solid var(--northline-accent);
    border-radius: 10px;
    padding: 16px 20px;
}
.calculation-card strong { display: block; color: var(--northline-accent); font-size: 1.65rem; }
.calculation-card p { margin: 4px 0 0; }
.calculation-card .calculation-inputs { color: #49423b; font-variant-numeric: tabular-nums; }
.method-step {
    background: var(--northline-surface);
    border: 1px solid var(--northline-border);
    border-top: 3px solid var(--northline-accent);
    border-radius: 12px;
    padding: 16px;
    min-height: 132px;
}
.method-step h3 { margin: 0; padding: 0; font-size: 1rem; }
.method-step p { margin: 8px 0 0; color: #49423b; }
@media (max-width: 640px) { .market-strip { grid-template-columns: 1fr; } }
[data-testid="stSidebar"] { background: #efede8; border-right: 1px solid var(--northline-border); }
[data-testid="stMetric"], .card {
    background: var(--northline-surface);
    border: 1px solid var(--northline-border);
    border-radius: 12px;
}
[data-testid="stMetric"] { padding: 14px 16px; }
.card { padding: 18px 20px; margin: 8px 0 16px; }
.buy-card { border-left: 4px solid var(--northline-buy); }
.sell-card { border-left: 4px solid var(--northline-sell); }
.buy-title { color: var(--northline-buy) !important; }
.sell-title { color: var(--northline-sell) !important; }
.small-note { color: var(--northline-muted); }
[data-testid="stCaptionContainer"] { opacity: 1; }
[data-testid="stCaptionContainer"] p { color: #49423b; }
.small-note { font-size: .9rem; }
.market-data-timestamp { color: #49423b; font-size: .875rem; font-weight: 500; }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color: var(--northline-accent); }
[data-testid="stDataFrame"], [data-testid="stTable"], [data-testid="stExpander"] {
    border: 1px solid var(--northline-border);
    border-radius: 10px;
}
[data-testid="stExpander"] { background: var(--northline-surface); }
</style>
""", unsafe_allow_html=True)

@st.cache_data

def load_data(path, period_dates_file_stamp=None, corrections_file_stamps=None):
    d = pd.read_csv(path)
    d["ticker"] = d["ticker"].astype(str).str.upper().str.strip()
    # Fill missing listing currencies from the actual exchange, not index membership.
    exchange_currency = {"TOR": "CAD", "NYQ": "USD", "NMS": "USD", "NGM": "USD",
                         "NCM": "USD", "ASE": "USD", "PCX": "USD", "BTS": "USD", "BZX": "USD"}
    exchange_names = d["exchange_name"].fillna("").astype(str).str.strip().str.lower()
    inferred = d["exchange_code"].fillna("").astype(str).str.strip().str.upper().map(exchange_currency)
    inferred = inferred.fillna(exchange_names.map({"tsx": "CAD", "toronto stock exchange": "CAD",
        "nyse": "USD", "new york stock exchange": "USD", "nyse american": "USD",
        "nyse arca": "USD", "cboe bzx": "USD", "nasdaq": "USD", "nasdaqgs": "USD",
        "nasdaqgm": "USD", "nasdaqcm": "USD"}))
    d["currency"] = d["currency"].astype("string").str.strip().str.upper().replace({"": pd.NA, "UNKNOWN": pd.NA, "N/A": pd.NA, "NONE": pd.NA})
    d["currency"] = d["currency"].fillna(inferred)
    dates_path = Path(path).with_name("period_dates.csv")
    if dates_path.exists():
        dates = pd.read_csv(dates_path, usecols=["ticker", "y0_period_end", "y1_period_end", "y2_period_end"])
        dates["ticker"] = dates["ticker"].astype(str).str.upper().str.strip()
        d = d.merge(dates, on="ticker", how="left", validate="one_to_one")
    if RATIO_INPUTS_PATH.is_file() and "y0_period_end" in d:
        recovered = pd.read_csv(RATIO_INPUTS_PATH).set_index("ticker")
        if not recovered.index.is_unique:
            raise ValueError("Duplicate ticker in supplemental financial statement inputs")
        d = apply_verified_ratio_inputs(d, recovered)
    if FILING_INPUTS_PATH.is_file():
        d = apply_filing_ratio_inputs(d, pd.read_csv(FILING_INPUTS_PATH))
    rates = pd.read_csv(FX_RATES_PATH, dtype={"capture_date": str}).set_index(
        ["capture_date", "currency"],
    ) if FX_RATES_PATH.is_file() else None
    d = recalculate_course_ratios(d, rates)
    d = d.drop(columns=[column for column in d.columns if column.startswith("F_")])
    # Keep the saved full-sample composites in sync with the course inputs.
    buy_cols, sell_cols = ["GPA", "Book_to_Market", "cfo"], ["STA", "SNOA", "Altman_Z"]
    if all(c in d for c in buy_cols):
        valid = d[buy_cols].notna().all(axis=1)
        d["BUY_score"] = np.nan
        if valid.any():
            d.loc[valid, "BUY_score"] = pd.concat([d.loc[valid, c].rank(pct=True, method="average") for c in buy_cols], axis=1).mean(axis=1)
    if all(c in d for c in sell_cols):
        valid = d[sell_cols].notna().all(axis=1)
        d["SELL_score"] = np.nan
        if valid.any():
            risk = pd.concat([d.loc[valid, "STA"].rank(pct=True, method="average"), d.loc[valid, "SNOA"].rank(pct=True, method="average"), 1.0-d.loc[valid, "Altman_Z"].rank(pct=True, method="average")], axis=1)
            d.loc[valid, "SELL_score"] = risk.mean(axis=1)
    return d


if not DATA_PATH.exists():
    st.error("universe.csv is missing. Put it in the same folder as app.py.")
    st.stop()

date_file_stamp = PERIOD_DATES_PATH.stat().st_mtime_ns if PERIOD_DATES_PATH.exists() else None
corrections_stamps = tuple(
    p.stat().st_mtime_ns if p.is_file() else None for p in (RATIO_INPUTS_PATH, FILING_INPUTS_PATH, FX_RATES_PATH)
)
df = load_data(str(DATA_PATH), date_file_stamp, corrections_stamps)
# Exclude WDC from the complete sample, plus financial-services businesses that
# Yahoo classified outside its Financial Services sector label.
SOURCE_UNIVERSE_COUNT = len(df)
EXCLUSION_REASONS = {
    "WDC": "60 Second Pitch company",
    "FISV": "payments and financial-services technology",
    "FIS": "banking, payments, and financial-services technology",
    "GPN": "payment processing and financial technology",
    "BR": "financial-market infrastructure and investor services",
    "CHYM": "digital banking and consumer financial services",
    "XYZ": "payments and consumer financial services",
    "FICO": "credit scoring and financial decision services",
    "NLY": "mortgage REIT and lending business",
    "AGNC": "mortgage REIT and lending business",
}
EXCLUDED_PRESENT = sorted(set(df["ticker"]) & set(EXCLUSION_REASONS))
FINANCIAL_EXCLUDED_PRESENT = [t for t in EXCLUDED_PRESENT if t != "WDC"]
df = df[~df["ticker"].isin(EXCLUSION_REASONS)].copy()
missing_ratio_count = df[list(SCREENING_RATIO_COLUMNS)].isna().sum(axis=1)
RATIO_GAP_EXCLUSION_COUNT = int(missing_ratio_count.gt(0).sum())
df = df.loc[missing_ratio_count.eq(0)].copy()
earnings_snapshot = load_earnings_snapshot()
three_year_stamp = THREE_YEAR_SNAPSHOT.stat().st_mtime_ns if THREE_YEAR_SNAPSHOT.is_file() else None
three_year_earnings = st.cache_data(load_three_year_earnings_snapshot)(three_year_stamp)
annual_eps_history, trailing_eps_snapshot = load_reported_eps()
latest_reported_eps = annual_eps_history.sort_values("fiscal_end").drop_duplicates("ticker", keep="last").set_index("ticker")
reported_eps_counts = annual_eps_history.groupby("ticker")["fiscal_end"].nunique()
sec_map_path = ROOT / "sec_issuer_ids.json"
sec_ids = json.loads(sec_map_path.read_text()) if sec_map_path.is_file() else {}
earnings_overrides = st.session_state.get("earnings_overrides", {})
if earnings_overrides:
    updated = pd.DataFrame.from_dict(earnings_overrides, orient="index")
    earnings_snapshot = pd.concat([earnings_snapshot.loc[~earnings_snapshot.index.isin(updated.index)], updated])
for column, field in [("five_year_average_eps", "average_eps"), ("earnings_yield_close", "price")]:
    df[column] = df["ticker"].map(earnings_snapshot[field])
df["earnings_yield_currency"] = df["ticker"].map(earnings_snapshot["currency"])
recommendation_universe = df
universe_signals = calculate_signals(recommendation_universe)
recommendation_universe["liabilities_to_assets"] = universe_signals["liabilities"]

# Additional measures reuse the verified annual statement inputs.
def positive_denominator_ratio(numerator, denominator):
    n = pd.to_numeric(numerator, errors="coerce")
    d = pd.to_numeric(denominator, errors="coerce")
    return n.div(d.where(d.gt(0))).replace([np.inf, -np.inf], np.nan)

u = recommendation_universe
universe_signals["net_margin"] = positive_denominator_ratio(u["net_income_y0"], u["revenue_y0"])
universe_signals["asset_turnover"] = positive_denominator_ratio(u["revenue_y0"], u["total_assets_y0"])
universe_signals["current_ratio"] = positive_denominator_ratio(u["current_assets_y0"], u["current_liabilities_y0"])
for key in ("roa", "net_margin", "asset_turnover", "current_ratio"):
    u[key] = universe_signals[key]

BUY_CORE = ["GPA", "Book_to_Market", "cfo"]
SELL_CORE = ["STA", "SNOA", "Altman_Z"]
BUY_EXTRA = {"roa": .05, "net_margin": .05, "asset_turnover": .05}
SELL_EXTRA = {"current_ratio": .15}

def composite_components(frame, core, directions, extras, extra_high):
    available = frame[core].notna().all(axis=1)
    peers = frame.loc[available]
    ranks = peers[core].rank(pct=True, method="average")
    for key, high in zip(core, directions):
        if not high:
            ranks[key] = 1 - ranks[key]
    baseline = ranks.mean(axis=1)
    for key in extras:
        rank = peers[key].rank(pct=True, method="average")
        if not extra_high:
            rank = 1 - rank
        ranks[key] = rank.fillna(baseline)
    return ranks

def model_score(frame, core, directions, extras, extra_high):
    components = composite_components(frame, core, directions, extras, extra_high)
    weights = pd.Series({**{key: (1-sum(extras.values()))/len(core) for key in core}, **extras})
    return components.mul(weights).sum(axis=1).reindex(frame.index)

u["BUY_score"] = model_score(u, BUY_CORE, [True, True, True], BUY_EXTRA, True)
u["SELL_score"] = model_score(u, SELL_CORE, [True, True, False], SELL_EXTRA, False)
sector_yields = universe_signals["normalized_earnings_yield"].groupby(recommendation_universe["sector"])
sector_ney_medians = sector_yields.median().where(sector_yields.count().ge(5))

captured = pd.to_datetime(
    recommendation_universe["captured_at_utc"], format="ISO8601", errors="coerce", utc=True,
).dropna()
as_of = captured.max().strftime("%b %d, %Y %H:%M UTC") if not captured.empty else "Not recorded"
capture_label = "Latest universe capture" if DATA_ROOT != ROOT else "Universe capture"

st.markdown(
    "<header class='research-header'><h1>Alsaidan Research</h1>"
    "<p>Equity screening and company research</p>"
    f"<p>Yahoo Finance fundamentals · {capture_label} {escape(as_of)} · {len(df):,} of "
    f"{SOURCE_UNIVERSE_COUNT:,} listings retained</p></header>",
    unsafe_allow_html=True,
)

# Migrate previously selected tabs after moving Compare to main navigation.
if st.session_state.get("main_view") == "Research Workspace":
    st.session_state["main_view"] = "Compare"
if st.session_state.get("screener_view") == "Compare":
    if st.session_state.get("main_view") == "Screener":
        st.session_state["main_view"] = "Compare"
    st.session_state["screener_view"] = "Strategy Lab"
overview_tab, screener_tab, company_tab, compare_tab, market_tab, sources_tab = st.tabs(
    ["Overview", "Screener", "Company Analysis", "Compare", "Market Update", "Methodology"],
    key="main_view", on_change="rerun",
)

company_names = recommendation_universe.set_index("ticker")["company_name"].fillna("").to_dict()

RATIO_CONTEXT = {
    "gpa": "Higher indicates more gross profit per dollar of assets.",
    "sta": "Lower indicates earnings are backed more closely by operating cash flow.",
    "roa": "Higher indicates more net income per dollar of beginning assets.",
    "cfo": "Higher indicates more operating cash generated per dollar of beginning assets.",
    "margin": "Shows gross profit retained per dollar of sales. Compare within the same industry.",
    "liabilities": "Shows how much of the asset base is financed by liabilities. A higher ratio can mean less room to absorb losses.",
    "asset_growth": "Shows how fast the balance sheet expanded or shrank. Interpret alongside profitability.",
}
RATIO_DETAILS = {
    key: (signal.label, signal.formula + ". " + RATIO_CONTEXT.get(key, ""), signal.higher_is_better)
    for key, signal in SIGNALS.items()
}
RATIO_DETAILS.update(EXTRA_METRICS)
RATIO_DETAILS.update({
    "net_margin": ("Net profit margin", "Net income ÷ revenue. Compare within industries.", True),
    "asset_turnover": ("Asset turnover", "Revenue ÷ closing assets. Compare within industries.", True),
    "current_ratio": ("Current ratio", "Current assets ÷ current liabilities. Low values may indicate liquidity risk.", True),
})
RATIO_DETAILS.update({
    "SNOA": ("Scaled net operating assets", "(Operating assets − operating liabilities) ÷ assets. Higher means more capital is tied up in net operating assets.", False),
    "Altman_Z": ("Altman Z", "Weighted combination of five profitability, liquidity, solvency and turnover inputs. Higher indicates lower modeled distress risk.", True),
})


def ratio_help(key, median=None):
    label, description, _ = RATIO_DETAILS[key]
    if median is not None and pd.notna(median):
        benchmark = f"{median:.2f}" if key in ("Altman_Z", "current_ratio", "asset_turnover") else f"{median:.2%}"
        return f"{label}. {description} Sector median: {benchmark}."
    return f"{label}. {description}"


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_company_ney(ticker, currency, latest_expected):
    return quote_earnings_yield(ticker, sec_ids.get(ticker), currency, latest_expected)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_price_signals(tickers):
    return price_signals(tickers)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_insider_purchases(ticker, market_cap):
    return insider_purchase_yield(ticker, market_cap)


def open_company_lookup():
    ticker = st.session_state.get("overview_company_lookup")
    if ticker:
        open_company(ticker)
        st.session_state["overview_company_lookup"] = None


def open_company(ticker):
    st.session_state["lookup_ticker"] = ticker
    st.session_state["company_analysis_ticker"] = ticker
    st.session_state["main_view"] = "Company Analysis"


def refresh_ney(tickers):
    listings = recommendation_universe.set_index("ticker")
    overrides = st.session_state.setdefault("earnings_overrides", {})
    for ticker in tickers:
        result = fetch_company_ney(ticker, listings.at[ticker, "currency"], listings.at[ticker, "y0_period_end"])
        known = ticker in earnings_snapshot.index and earnings_snapshot.at[ticker, "status"] == "Available"
        if result["status"] == "Available" or not known:
            overrides[ticker] = result
        else:
            st.session_state["ney_refresh_notice"] = "Some live data was unavailable. The last verified values remain visible."
    st.rerun()


def company_option(ticker):
    return f"{ticker} · {company_names[ticker]}"


def render_watchlist(key):
    saved = [ticker for ticker in saved_tickers() if ticker in company_names]
    available = sorted(set(company_names) - set(saved))
    add_col, save_col = st.columns([4, 1], vertical_alignment="bottom")
    new_ticker = add_col.selectbox(
        "Add to watchlist", available, index=None, format_func=company_option, key=f"{key}_add",
    )
    if save_col.button("Save", disabled=new_ticker is None, key=f"{key}_save", width="stretch"):
        update_watchlist(new_ticker, True)
        st.rerun()
    if saved:
        pick_col, open_col, remove_col = st.columns([4, 1, 1], vertical_alignment="bottom")
        ticker = pick_col.selectbox("Saved companies", saved, format_func=company_option, key=f"{key}_pick")
        open_col.button("Open", key=f"{key}_open", on_click=open_company, args=(ticker,), width="stretch")
        if remove_col.button("Remove", key=f"{key}_remove", width="stretch"):
            update_watchlist(ticker, False)
            st.rerun()


def comparison_ratios(rows):
    return universe_signals.loc[rows.index].assign(
        book_to_market=rows["Book_to_Market"], SNOA=rows["SNOA"], Altman_Z=rows["Altman_Z"],
    )


def comparison_rows(metrics):
    display = {}
    shades = {}
    for metric, (label, _, direction) in RATIO_DETAILS.items():
        if metric not in metrics:
            continue
        values = metrics[metric]
        row = {}
        style = {}
        comparable = values.dropna()
        winner = None
        if direction is not None and len(comparable) >= 2 and comparable.nunique() > 1:
            winner = comparable.max() if direction else comparable.min()
        for ticker, number in values.items():
            row[ticker] = (
                "—" if pd.isna(number) else f"{number:.2f}" if metric in ("Altman_Z", "current_ratio", "asset_turnover") else f"{number:.2%}"
            )
            style[ticker] = "background-color: #e0f0e6; color: #17603e; font-weight: 700;" if winner is not None and number == winner else ""
        display[label] = row
        shades[label] = style
    return display, shades


def render_comparison(key, eligible_tickers=None):
    st.subheader("Compare companies")
    tickers = st.multiselect(
        "Choose two or three companies", sorted(company_names if eligible_tickers is None else eligible_tickers), max_selections=3,
        key=f"{key}_tickers", format_func=company_option,
    )
    if len(tickers) < 2:
        return
    rows = recommendation_universe.loc[recommendation_universe["ticker"].isin(tickers)]
    selected = rows.set_index("ticker").loc[tickers]
    metrics = comparison_ratios(rows).set_axis(rows["ticker"]).reindex(tickers)
    display, shades = comparison_rows(metrics)
    three_year_values = three_year_earnings["normalized_earnings_yield"].reindex(tickers)
    display["Three-year normalized earnings yield"] = {
        ticker: f"{value:.2%}" if pd.notna(value) else "—"
        for ticker, value in three_year_values.items()
    }
    eps = selected["five_year_average_eps"]
    price_currencies = earnings_snapshot["currency"].reindex(tickers)
    display["Five-year average diluted EPS"] = {
        ticker: f"{value:,.2f} {price_currencies.at[ticker]}" if pd.notna(value) else "—"
        for ticker, value in eps.items()
    }
    display["Latest reported annual diluted EPS"] = {
        ticker: f"{latest_reported_eps.at[ticker, 'eps']:,.2f} {latest_reported_eps.at[ticker, 'currency']}"
        if ticker in latest_reported_eps.index else "—"
        for ticker in tickers
    }
    display["Reported trailing EPS (TTM)"] = {
        ticker: f"{trailing_eps_snapshot.at[ticker, 'trailing_eps']:,.2f} {trailing_eps_snapshot.at[ticker, 'currency']}"
        if ticker in trailing_eps_snapshot.index else "—"
        for ticker in tickers
    }
    table = pd.DataFrame.from_dict(display, orient="index")
    style_grid = pd.DataFrame.from_dict(shades, orient="index").reindex(index=table.index, columns=table.columns).fillna("")
    st.caption("Green marks the stronger available reading when the ratio has a ranking direction.")
    st.dataframe(table.style.apply(lambda _: style_grid, axis=None), width="stretch")
    explained = st.selectbox("Explain a comparison ratio", [key for key in RATIO_DETAILS if key in metrics],
                             format_func=lambda metric: RATIO_DETAILS[metric][0], key=f"{key}_explain")
    st.caption(ratio_help(explained))
    unavailable = [ticker for ticker in tickers if pd.isna(metrics.at[ticker, "normalized_earnings_yield"])]
    if unavailable:
        st.caption(
            "Five-year NEY coverage · " + " · ".join(
                f"{ticker}: {earnings_snapshot.at[ticker, 'status'] if ticker in earnings_snapshot.index else 'Unchecked'}"
                for ticker in unavailable
            )
        )
    if st.button("Refresh five-year EPS for selected stocks", key=f"{key}_ney"):
        with st.spinner("Checking reported EPS and share prices…"):
            refresh_ney(tickers)
    st.download_button("Download comparison CSV", table.to_csv(index_label="Metric"),
                       "alsaidan-comparison.csv", "text/csv", key=f"{key}_csv")


MARKET_INDEXES = {"^GSPC": "S&P 500", "^IXIC": "Nasdaq Composite", "^GSPTSE": "TSX Composite"}


@st.cache_data(ttl=60, scope="session", show_spinner=False)
def market_index_closes(tickers, cutoff):
    import yfinance as yf

    try:
        history = yf.download(
            list(tickers), period="1mo", interval="1d", auto_adjust=False,
            progress=False, timeout=8,
        )
    except Exception:
        return {}
    if history.empty or "Close" not in history:
        return {}
    closes = history["Close"].sort_index()
    closes = closes.loc[closes.index.date <= cutoff]
    moves = {}
    for ticker in tickers:
        if ticker not in closes:
            continue
        prices = closes[ticker].dropna()
        if len(prices) >= 2 and prices.iloc[-2] > 0 and np.isfinite(prices.iloc[-2:]).all():
            moves[ticker] = (float(prices.iloc[-1] / prices.iloc[-2] - 1), prices.index[-1].date())
    return moves

SECTOR_ETFS = {
    "Materials": "XLB", "Communication Services": "XLC", "Energy": "XLE",
    "Financials": "XLF", "Industrials": "XLI", "Information Technology": "XLK",
    "Consumer Staples": "XLP", "Real Estate": "XLRE", "Utilities": "XLU",
    "Health Care": "XLV", "Consumer Discretionary": "XLY",
}

SECTOR_ETF_LABELS = {
    "Basic Materials": "Materials",
    "Technology": "Information Technology",
    "Consumer Defensive": "Consumer Staples",
    "Healthcare": "Health Care",
    "Consumer Cyclical": "Consumer Discretionary",
    "Financial Services": "Financials",
}
VANGUARD_SECTOR_ETFS = {
    "Materials": "VAW", "Communication Services": "VOX", "Energy": "VDE",
    "Financials": "VFH", "Industrials": "VIS", "Information Technology": "VGT",
    "Consumer Staples": "VDC", "Real Estate": "VNQ", "Utilities": "VPU",
    "Health Care": "VHT", "Consumer Discretionary": "VCR",
}


def sector_fund_name(sector, ticker):
    if ticker == SECTOR_ETFS.get(sector):
        label = {
            "Information Technology": "Technology", "Industrials": "Industrial", "Financials": "Financial",
        }.get(sector, sector)
        return f"{label} Select Sector SPDR ETF"
    return f"Vanguard {sector} ETF"


def open_sector(sector):
    st.session_state["sector_screen"] = sector
    st.session_state["screener_view"] = "Sector Screen"
    st.session_state["main_view"] = "Screener"


def latest_market_close_date():
    now = datetime.now(ZoneInfo("America/New_York"))
    return now.date() if now.hour >= 16 else now.date() - timedelta(days=1)


def sector_etf_prices(tickers, period=None, *, start=None, completed_only=False):
    cutoff = latest_market_close_date() if completed_only else datetime.now(ZoneInfo("America/New_York")).date()
    return download_sector_etf_prices(tickers, period, start, cutoff)


@st.cache_data(ttl=60, scope="session", show_spinner=False)
def download_sector_etf_prices(tickers, period, start, cutoff):
    import yfinance as yf

    if not tickers:
        return pd.DataFrame()
    window = {"start": start, "end": cutoff + timedelta(days=1)} if start else {"period": period}
    try:
        history = yf.download(
            list(tickers), **window, interval="1d", auto_adjust=True, progress=False, timeout=8,
        )
    except Exception:
        return pd.DataFrame()
    if history.empty or "Close" not in history:
        return pd.DataFrame()
    prices = history["Close"].sort_index()
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices.loc[prices.index.date <= cutoff]
    return prices.where(prices.gt(0) & np.isfinite(prices))


def latest_etf_move(closes, ticker):
    if ticker in closes:
        prices = closes[ticker].dropna()
        if len(prices) >= 2:
            return prices.iloc[-1] / prices.iloc[-2] - 1, prices.index[-1]
    return None


@st.cache_data(ttl=60, scope="session", show_spinner=False)
def yahoo_regular_session_quotes(tickers):
    import yfinance as yf

    def fetch(ticker):
        try:
            quote = yf.Ticker(ticker).get_info()
            percent = float(quote["regularMarketChangePercent"])
            quoted_at = pd.to_datetime(quote["regularMarketTime"], unit="s", utc=True)
            if np.isfinite(percent) and pd.notna(quoted_at):
                return ticker, (percent / 100, quoted_at.tz_convert("America/New_York"))
        except Exception:
            pass
        return ticker, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        return {ticker: quote for ticker, quote in pool.map(fetch, tickers) if quote is not None}


def market_quote_time(quoted_at):
    return f"{quoted_at:%b %d, %I:%M %p} ET"


def _yahoo_article(raw):
    """Normalize the Yahoo Search article formats returned by yfinance."""
    if not isinstance(raw, dict):
        return None
    item = raw.get("content") if isinstance(raw.get("content"), dict) else raw
    title = item.get("title") or raw.get("title")
    url = item.get("link") or raw.get("link")
    if not url:
        for key in ("canonicalUrl", "clickThroughUrl"):
            value = item.get(key) or raw.get(key)
            if isinstance(value, dict):
                url = value.get("url")
            elif isinstance(value, str):
                url = value
            if url:
                break
    publisher = item.get("publisher") or raw.get("publisher")
    if isinstance(publisher, dict):
        publisher = publisher.get("displayName")
    published = item.get("providerPublishTime") or raw.get("providerPublishTime")
    if not published:
        published = item.get("pubDate") or raw.get("pubDate")
    try:
        if isinstance(published, (int, float)):
            published = datetime.fromtimestamp(published, tz=timezone.utc)
        elif published:
            published = datetime.fromisoformat(str(published).replace("Z", "+00:00"))
        else:
            published = None
        if published and published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        published_text = published.astimezone(ZoneInfo("America/New_York")).strftime("%b %d, %Y %I:%M %p ET") if published else ""
    except (TypeError, ValueError, OSError):
        published_text = ""
    if not title:
        return None
    return {"title": str(title), "url": str(url) if url else "", "publisher": str(publisher or "Yahoo Finance"), "published": published_text}

@st.cache_data(ttl=60, scope="session", show_spinner=False)
def fetch_market_update():
    """Fetch headlines and YTD sector ETF returns through the latest session price."""
    import yfinance as yf

    articles = []
    sector_articles = []
    try:
        articles = [_yahoo_article(x) for x in (yf.Search("stock market today", max_results=1, news_count=2, include_cb=False, timeout=12).news or [])]
        articles = [x for x in articles if x]
    except Exception:
        articles = []

    today_ny = datetime.now(ZoneInfo("America/New_York")).date()
    year_start = datetime(today_ny.year, 1, 1).date()
    start = (year_start - timedelta(days=18)).isoformat()
    prices = sector_etf_prices(tuple(SECTOR_ETFS.values()), start=start)
    returns = []
    for sector_name, ticker in SECTOR_ETFS.items():
        if ticker not in prices:
            continue
        close = prices[ticker].dropna()
        dates = close.index.date
        before_year = close.loc[dates < year_start]
        current_year = close.loc[dates >= year_start]
        if not before_year.empty and not current_year.empty:
            pct = float((current_year.iloc[-1] / before_year.iloc[-1] - 1) * 100)
            returns.append({
                "sector": sector_name, "ticker": ticker, "return_pct": pct,
                "last_close": current_year.index[-1].date().isoformat(),
            })
    leader = max(returns, key=lambda row: row["return_pct"], default=None)

    if leader:
        try:
            sector_articles = [_yahoo_article(x) for x in (yf.Search(f"{leader['sector']} stocks", max_results=1, news_count=2, include_cb=False, timeout=12).news or [])]
            sector_articles = [x for x in sector_articles if x]
        except Exception:
            sector_articles = []
    if not articles and not leader:
        raise RuntimeError("Yahoo Finance did not return market headlines or sector prices")
    return {
        "fetched_at": datetime.now(ZoneInfo("America/New_York")).strftime("%b %d, %Y %I:%M %p ET"),
        "news": articles[:2], "leader": leader, "sector_news": sector_articles[:2],
    }

# Sidebar controls rerun the app automatically whenever a value changes.
st.sidebar.header("Screen filters")
sector_labels = recommendation_universe["sector"].fillna("Unclassified")
sectors = sorted(sector_labels.unique().tolist())
size_options = ["All sizes", "Large cap (≥ $10B)", "Mid cap ($2B–$10B)", "Small cap (< $2B)"]
exchange_codes = recommendation_universe["exchange_code"].fillna("")
exchange_labels = exchange_codes.map({
    "TOR": "TSX", "NYQ": "NYSE", "NMS": "Nasdaq", "NGM": "Nasdaq", "NCM": "Nasdaq",
    "ASE": "NYSE American", "PCX": "NYSE Arca", "BTS": "Cboe BZX", "BZX": "Cboe BZX",
}).fillna(recommendation_universe["exchange_name"].fillna("Other"))
market = exchange_codes.map({
    "TOR": "Canada", "NYQ": "US", "NMS": "US", "NGM": "US", "NCM": "US",
    "ASE": "US", "PCX": "US", "BTS": "US", "BZX": "US",
}).fillna("Other")
market_options = sorted(market.unique())
sector_counts = sector_labels.value_counts()
exchange_counts = exchange_labels.value_counts()

# Explorer uses the full universe and the current screener threshold settings,
# rather than the selected subgroup, so comparisons share one ranking baseline.
def explorer_groups(labels, counts):
    u = recommendation_universe
    s = st.session_state
    buy_mask = (
        u["BUY_score"].ge(s.get("score_buy", .70))
        & u["cfo"].ge(s.get("min_cfo_to_opening_assets_pct", 0) / 100)
        & u["GPA"].ge(s.get("gpa_min", 0.0))
        & u["Book_to_Market"].ge(s.get("bm_min", 0.0))
    )
    flags = (
        u["STA"].gt(s.get("sta_cut", .10)).astype(int)
        + u["SNOA"].gt(s.get("snoa_cut", .50)).astype(int)
        + u["Altman_Z"].lt(s.get("z_cut", 1.81)).astype(int)
    )
    sell_mask = u["SELL_score"].ge(s.get("score_sell", .70)) & flags.ge(s.get("flags_required", 2))
    buys = buy_mask.groupby(labels).sum().reindex(counts.index, fill_value=0)
    sells = sell_mask.groupby(labels).sum().reindex(counts.index, fill_value=0)
    neither = (~(buy_mask | sell_mask)).groupby(labels).sum().reindex(counts.index, fill_value=0)
    ranks = buys.rank(method="min", ascending=False).astype(int)
    return [
        {"label": label, "count": int(count), "buys": int(buys[label]),
         "sells": int(sells[label]), "neither": int(neither[label]), "buyRank": int(ranks[label]), "rankTotal": len(counts)}
        for label, count in counts.items()
    ]
country_path = ROOT / "issuer_countries.csv"
issuer_countries = (
    pd.read_csv(country_path).set_index("ticker")["country"].to_dict() if country_path.is_file() else {}
)


def open_universe_slice():
    selection = st.session_state.get("universe_explorer", {}).get("selection")
    if not isinstance(selection, dict):
        return
    kind, label = selection.get("kind"), selection.get("label")
    if kind == "exchange" and isinstance(label, str) and label in exchange_counts:
        st.session_state["listing_group"] = label
        st.session_state["selected_sectors"] = sectors
        st.session_state["screener_view"] = "Strategy Lab"
    elif kind == "sector" and isinstance(label, str) and label in sector_counts:
        st.session_state["listing_group"] = "All listings"
        st.session_state["selected_sectors"] = [label]
        open_sector(label)
    else:
        return
    st.session_state["selected_markets"] = market_options
    st.session_state["size_choice"] = size_options[0]
    st.session_state["main_view"] = "Screener"


with overview_tab:
    st.markdown(
        '<section class="overview-intro"><h2>Find stocks worth a closer look</h2>'
        '<p>Look up a company or explore a sector to get started.</p></section>',
        unsafe_allow_html=True,
    )
    st.selectbox(
        "Look up a company", sorted(company_names), index=None,
        placeholder="Search by ticker or company name",
        format_func=lambda ticker: f"{ticker} · {company_names[ticker]}",
        key="overview_company_lookup", on_change=open_company_lookup,
    )
    with st.expander("Watchlist"):
        render_watchlist("home_watchlist")
    featured_sectors = sector_counts.head(7)
    primary_etfs = {
        sector: SECTOR_ETFS.get(SECTOR_ETF_LABELS.get(sector, sector)) for sector in featured_sectors.index
    }
    overview_funds = tuple(ticker for ticker in primary_etfs.values() if ticker)
    with st.spinner("Loading Yahoo Finance quotes…", show_time=False):
        quotes = yahoo_regular_session_quotes((*MARKET_INDEXES, *overview_funds)) if overview_tab.open else {}
        missing_indexes = tuple(ticker for ticker in MARKET_INDEXES if ticker not in quotes)
        market_moves = market_index_closes(missing_indexes, latest_market_close_date()) if overview_tab.open and missing_indexes else {}
    index_items = []
    for ticker, label in MARKET_INDEXES.items():
        change_text = "Unavailable"
        close_date = ""
        color_class = ""
        if ticker in quotes:
            change, quoted_at = quotes[ticker]
            change_text = f"{change:+.2%}"
            close_date = f'<time datetime="{quoted_at.isoformat()}">{market_quote_time(quoted_at)}</time>'
            color_class = "market-up" if change >= 0 else "market-down"
        elif ticker in market_moves:
            change, date = market_moves[ticker]
            change_text = f"{change:+.2%}"
            close_date = f'<time datetime="{date.isoformat()}">Close {date:%b %d}</time>'
            color_class = "market-up" if change >= 0 else "market-down"
        index_items.append(
            f'<div class="market-strip-item"><strong>{escape(label)}</strong>'
            f'<span class="{color_class}">{change_text}</span>{close_date}</div>'
        )
    st.markdown(
        '<div class="market-strip" aria-label="Regular-session market index moves">'
        + "".join(index_items) + "</div>",
        unsafe_allow_html=True,
    )
    if overview_tab.open and not recommendation_universe.empty:
        st.subheader("Universe Explorer")
        assets = ROOT / "universe_explorer"
        render_universe_explorer = st.components.v2.component(
            "universe_explorer",
            css=(assets / "explorer.css").read_text(encoding="utf-8"),
            js=(assets / "explorer.js").read_text(encoding="utf-8"),
        )
        render_universe_explorer(
            key="universe_explorer",
            data={
                "total": len(recommendation_universe),
                "exchanges": explorer_groups(exchange_labels, exchange_counts),
                "sectors": explorer_groups(sector_labels, sector_counts),
            },
            on_selection_change=open_universe_slice,
        )
    st.subheader("Explore a sector")
    quotes = {ticker: quotes[ticker] for ticker in overview_funds if ticker in quotes}
    fallback_funds = tuple(ticker for ticker in overview_funds if ticker not in quotes)
    sector_closes = (
        sector_etf_prices(fallback_funds, "5d", completed_only=True)
        if overview_tab.open and fallback_funds else pd.DataFrame()
    )
    moves = {sector: latest_etf_move(sector_closes, ticker) for sector, ticker in primary_etfs.items()}
    close_dates = {move[1].date() for move in moves.values() if move}
    if quotes:
        earliest, latest = min(t for _, t in quotes.values()), max(t for _, t in quotes.values())
        quote_time = market_quote_time(latest) if earliest == latest else f"{market_quote_time(earliest)} to {market_quote_time(latest)}"
        note = " Closing returns are dated on the buttons." if close_dates else ""
        st.caption(f"Yahoo Finance regular-session changes · {quote_time}.{note}")
    elif not close_dates:
        st.caption("Sector ETF changes and closing prices are unavailable from Yahoo Finance.")
    elif len(close_dates) == 1:
        st.caption(f"U.S. sector ETF moves at the {next(iter(close_dates)):%b %d, %Y} close.")
    else:
        st.caption("U.S. sector ETF moves at the latest available close for each fund.")
    sector_buttons = st.columns(min(4, max(1, len(featured_sectors))))
    for index, (sector, count) in enumerate(featured_sectors.items()):
        ticker = primary_etfs[sector]
        move = moves[sector]
        label = sector
        detail = f"{count:,} companies"
        if ticker in quotes:
            change, quoted_at = quotes[ticker]
            direction = "green" if change >= 0 else "red"
            label += f" · :{direction}[{change:+.2%}]"
            detail += f" · {ticker}, Yahoo Finance quote {market_quote_time(quoted_at)}"
        elif move:
            change, last_close = move
            direction = "green" if change >= 0 else "red"
            label += f" · :{direction}[{change:+.2%}]"
            detail += f" · {ticker}, {last_close:%b %d} close"
            if quotes or len(close_dates) > 1:
                label += f" ({last_close:%b %d} close)"
        elif ticker:
            detail += f" · {ticker} move unavailable"
        sector_buttons[index % len(sector_buttons)].button(
            label, key=f"overview_sector_{sector}", help=detail,
            on_click=open_sector, args=(sector,), width="stretch",
        )

def market_period_moves(prices, tickers, window):
    moves = {}
    for ticker in tickers:
        if ticker not in prices:
            continue
        series = prices[ticker].dropna().sort_index()
        if len(series) < 2:
            continue
        last = series.index[-1]
        if window == "Daily":
            prior = series.iloc[-2:-1]
        elif window == "Weekly":
            prior = series.loc[series.index <= last - pd.Timedelta(days=7)]
        elif window == "Monthly":
            prior = series.loc[series.index <= last - pd.DateOffset(months=1)]
        else:
            prior = series.loc[series.index.year < last.year]
        if not prior.empty:
            moves[ticker] = (float(series.iloc[-1] / prior.iloc[-1] - 1), last.date(), prior.index[-1].date())
    return moves


@st.cache_data(ttl=900, scope="session", show_spinner=False)
def market_stock_moves(tickers, cutoff):
    # Small batches bound concurrency; users choose when to run this scan.
    import yfinance as yf
    series = []
    for offset in range(0, len(tickers), 100):
        batch = tickers[offset:offset+100]
        try:
            history = yf.download(list(batch), period="5d", interval="1d", auto_adjust=False,
                                  progress=False, timeout=8, threads=8)
            if not history.empty and "Close" in history:
                prices = history["Close"]
                if isinstance(prices, pd.Series):
                    prices = prices.to_frame(batch[0])
                series.append(prices)
        except Exception:
            continue
    if not series:
        return pd.DataFrame(columns=["ticker", "return", "session"])
    close = pd.concat(series, axis=1).sort_index()
    close = close.loc[close.index.date <= cutoff]
    close = close.where(close.gt(0) & np.isfinite(close))
    # Use the same two trading sessions for every ranked stock.
    if len(close) < 2:
        return pd.DataFrame(columns=["ticker", "return", "session"])
    changes = (close.iloc[-1] / close.iloc[-2] - 1).dropna()
    return pd.DataFrame({"ticker": changes.index, "return": changes.to_numpy(), "session": close.index[-1].date().isoformat()})


if market_tab.open:
    with market_tab:
        st.title("Market Overview")
        st.caption("Track market indices, sector momentum and opportunities across the research universe.")
        period = st.radio("Performance period", ["Daily", "Weekly", "Monthly", "YTD"], horizontal=True, key="market_overview_period")
        cutoff = latest_market_close_date()
        start = min(cutoff - timedelta(days=45), datetime(cutoff.year, 1, 1).date() - timedelta(days=18))
        tickers = (*MARKET_INDEXES.keys(), *SECTOR_ETFS.values())
        with st.spinner("Loading market performance…"):
            history = sector_etf_prices(tickers, start=start.isoformat(), completed_only=True)
        moves = market_period_moves(history, tickers, period)
        try:
            market_update = fetch_market_update()
            st.session_state["last_market_update"] = market_update
            update_is_fresh = True
        except Exception:
            market_update = st.session_state.get("last_market_update")
            update_is_fresh = False
        # The brief always uses the latest completed daily session, even if
        # the dashboard is displaying a different performance window.
        with st.expander("Daily Brief | Markets, sectors and headlines", expanded=False):
            st.caption("Alsaidan Research summary · Yahoo Finance data and linked coverage")
            daily = market_period_moves(history, tickers, "Daily")
            st.markdown("**Market snapshot**")
            index_moves = [(label, daily[ticker]) for ticker, label in MARKET_INDEXES.items() if ticker in daily]
            if index_moves:
                for label, (change, session, prior) in index_moves:
                    direction = "rose" if change > 0 else "fell" if change < 0 else "was unchanged"
                    st.markdown(f"- {label} {direction} **{abs(change):.2%}** at the {session:%b %d} close versus {prior:%b %d}.")
            else:
                st.info("Index returns are temporarily unavailable.")
            st.markdown("**Sector pulse**")
            sector_moves = [(label, daily[ticker]) for label, ticker in SECTOR_ETFS.items() if ticker in daily]
            if sector_moves:
                latest_session = max(move[1] for _, move in sector_moves)
                comparable = [(label, move) for label, move in sector_moves if move[1] == latest_session]
                leader, best = max(comparable, key=lambda pair: pair[1][0])
                laggard, worst = min(comparable, key=lambda pair: pair[1][0])
                advancing = sum(move[0] > 0 for _, move in comparable)
                st.write(f"At the {latest_session:%b %d} close, {advancing} of {len(comparable)} covered U.S. sector ETFs advanced. "
                         f"{leader} led at {best[0]:+.2%}; {laggard} had the lowest return at {worst[0]:+.2%}.")
            else:
                st.info("Sector returns are temporarily unavailable.")

            st.markdown("**What to watch**")
            if market_update and market_update.get("news"):
                if not update_is_fresh:
                    st.caption(f"Last successful headline refresh: {market_update['fetched_at']}.")
                for article in market_update["news"]:
                    st.text(article["title"])
                    if article["url"].startswith("https://"):
                        st.caption(f"[Read source]({article['url']}) · {article['publisher']} · {article['published']}")
            else:
                st.caption("Current headlines are temporarily unavailable.")
            st.markdown("[Read Yahoo Finance’s original Morning Brief](https://finance.yahoo.com/topic/morning-brief/)")
            st.caption("This brief is generated from the available data. It does not reproduce Yahoo Finance’s newsletter or infer causes of market moves.")
        for column, (ticker, label) in zip(st.columns(3), MARKET_INDEXES.items()):
            move = moves.get(ticker)
            column.metric(label, f"{move[0]:+.2%}" if move else "Unavailable",
                          help=f"Adjusted close return from {move[2]} to {move[1]}" if move else "No verified price history returned.")
            if move:
                column.caption(f"Close {move[1]:%b %d}")
        st.subheader("Sector heatmap")
        st.caption("U.S. sector ETF adjusted returns through the latest available completed trading session. Select a sector to explore its companies.")
        sectors_by_etf = {SECTOR_ETF_LABELS.get(s, s): s for s in sector_counts.index}
        entries = sorted(SECTOR_ETFS.items(), key=lambda item: moves.get(item[1], (-float("inf"), None, None))[0], reverse=True)
        for offset in range(0, len(entries), 4):
            for column, (label, ticker) in zip(st.columns(4), entries[offset:offset+4]):
                move = moves.get(ticker)
                value = move[0] if move else None
                color = "#6f6a62" if value is None or value == 0 else ("#17603e" if value > 0 else "#a52d35")
                shown = f"{value:+.2%}" if value is not None else "Unavailable"
                dated = f"{move[1]:%b %d}" if move else "No price"
                column.markdown(
                    f'<div style="background:{color};color:white;border-radius:10px;padding:14px 10px;min-height:116px;text-align:center;">'
                    f'<div style="font-size:.85rem;min-height:2.5em">{escape(label)}</div>'
                    f'<strong style="font-size:1.45rem">{shown}</strong><div style="font-size:.72rem">{ticker} · {dated}</div></div>',
                    unsafe_allow_html=True,
                )
                actual = sectors_by_etf.get(label)
                column.button("Explore sector", key=f"market_sector_{ticker}", disabled=actual is None,
                              on_click=open_sector, args=(actual,), width="stretch")
        with st.expander("Detailed sector performance"):
            chart_rows = pd.DataFrame([{"Sector": label, "Return": moves[ticker][0], "As of": str(moves[ticker][1])}
                                       for label, ticker in entries if ticker in moves])
            if not chart_rows.empty:
                fig = px.bar(chart_rows, x="Return", y="Sector", orientation="h", color="Return",
                             color_continuous_scale=["#a52d35", "#efe8df", "#17603e"], color_continuous_midpoint=0,
                             hover_data=["As of"])
                fig.update_xaxes(tickformat=".0%")
                fig.update_layout(coloraxis_showscale=False, height=420)
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.subheader("Market opportunities")
        st.caption("BUY and SELL candidates use the full research universe and current score thresholds, not daily price changes.")
        opportunities = pd.DataFrame(explorer_groups(sector_labels, sector_counts)).sort_values("buys", ascending=False)
        if not opportunities.empty:
            leaders = opportunities.head(3)
            for column, (_, entry) in zip(st.columns(3), leaders.iterrows()):
                column.metric(entry["label"], f"{entry['buys']:,} BUY candidates")
                column.caption(f"{entry['sells']:,} SELL risk · {entry['count']:,} companies")
        st.subheader("Gainers, losers and market breadth")
        st.caption("Daily close-to-close price changes. The scan is on demand, independent of the performance period above.")
        size = st.selectbox("Stock scan coverage", [100, 250, len(recommendation_universe)],
                            format_func=lambda n: "Entire research universe (slower)" if n == len(recommendation_universe) else f"Largest {n} companies by market cap",
                            key="market_scan_size")
        scan_tickers = tuple(recommendation_universe.sort_values("market_cap_usd", ascending=False).head(size)["ticker"])
        if st.button("Run stock market scan", key="market_scan_run"):
            with st.spinner(f"Fetching daily closes for {len(scan_tickers):,} stocks…"):
                st.session_state["market_scan_result"] = market_stock_moves(scan_tickers, cutoff)
                st.session_state["market_scan_tickers"] = scan_tickers
        scan = st.session_state.get("market_scan_result")
        if scan is not None and st.session_state.get("market_scan_tickers") == scan_tickers:
            if scan.empty:
                st.info("No comparable daily closes were returned. Try again later.")
            else:
                returns = scan["return"]
                up, down, flat = int(returns.gt(0).sum()), int(returns.lt(0).sum()), int(returns.eq(0).sum())
                st.caption(f"{len(scan):,}/{len(scan_tickers):,} requested stocks returned prices for the same two sessions · latest close {scan['session'].iloc[0]}.")
                for column, name, count in zip(st.columns(3), ["Advancing", "Declining", "Unchanged"], [up, down, flat]):
                    column.metric(name, f"{count/len(scan):.1%}", f"{count:,} stocks", delta_color="off")
                gain_col, loss_col = st.columns(2)
                for column, label, subset in [(gain_col, "Top gainers", scan.loc[returns.gt(0)].nlargest(5, "return")),
                                              (loss_col, "Top losers", scan.loc[returns.lt(0)].nsmallest(5, "return"))]:
                    column.markdown(f"**{label}**")
                    display = subset.assign(Company=subset["ticker"].map(company_names))[["ticker", "Company", "return"]]
                    column.dataframe(display, hide_index=True, width="stretch", column_config={
                        "ticker": "Ticker", "return": st.column_config.NumberColumn("Daily change", format="percent")})
        else:
            st.info("Choose a scan size and run the scan to see gainers, losers and market breadth.")
        st.subheader("Market headlines and year-to-date context")

        if not market_update:
            st.info("Live market data from Yahoo Finance is temporarily unavailable. Refresh the page to try again.")
        else:
            news_col, leader_col = st.columns(2)
            with news_col:
                st.markdown("#### Latest Yahoo Finance market coverage")
                if market_update["news"]:
                    for article in market_update["news"]:
                        st.markdown(f"**{article['title']}**")
                        st.caption(" · ".join(x for x in [article["publisher"], article["published"]] if x))
                        if article["url"].startswith("https://"):
                            st.caption(f"[Read market coverage]({article['url']})")
                else:
                    st.write("Yahoo Finance returned no current market headlines.")
            with leader_col:
                st.markdown("#### Leading S&P 500 sector · year to date")
                leader = market_update["leader"]
                if leader:
                    st.markdown(f"**{leader['sector']}** · {leader['return_pct']:+.2f}% through {leader['last_close']} (ETF: {leader['ticker']})")
                    st.caption("Year-to-date returns use adjusted S&P 500 sector ETF prices through the latest available regular session. Intraday values can change before the close.")
                    if market_update["sector_news"]:
                        for article in market_update["sector_news"]:
                            st.markdown(f"**Related coverage:** {article['title']}")
                            if article["url"].startswith("https://"):
                                st.caption(f"[Read sector coverage]({article['url']})")
                    else:
                        st.write("No matching Yahoo Finance sector headline was returned, so no cause is inferred.")
                else:
                    st.write("Sector performance is temporarily unavailable from Yahoo Finance.")
            if update_is_fresh:
                st.markdown(
                    f'<p class="market-data-timestamp">Market data fetched {escape(market_update["fetched_at"])}'
                    '</p>',
                    unsafe_allow_html=True,
                )
            else:
                st.warning(f"Yahoo Finance could not refresh. Showing this session’s last successful update from {market_update['fetched_at']}.")

def reset_filters():
    st.session_state["selected_sectors"] = sectors
    st.session_state["selected_markets"] = market_options
    st.session_state["listing_group"] = "All listings"
    st.session_state["size_choice"] = size_options[0]
    st.session_state["score_buy"] = 0.70
    st.session_state["min_cfo_to_opening_assets_pct"] = 0
    st.session_state["gpa_min"] = 0.0
    st.session_state["bm_min"] = 0.0
    st.session_state["score_sell"] = 0.70
    st.session_state["sta_cut"] = 0.10
    st.session_state["snoa_cut"] = 0.50
    st.session_state["z_cut"] = 1.81
    st.session_state["flags_required"] = 2

st.sidebar.button("Reset filters", on_click=reset_filters, use_container_width=True)
selected_sectors = st.sidebar.multiselect("Sectors", sectors, default=sectors, key="selected_sectors")
selected_markets = st.sidebar.multiselect(
    "Listing markets", market_options, default=market_options, key="selected_markets",
) if len(market_options) > 1 else market_options
size_choice = st.sidebar.selectbox("Company size", size_options, key="size_choice")

eligible_listing = market.isin(selected_markets)
listing_options = ["All listings", *exchange_counts.index]
if "sp500_ivv_holding" in recommendation_universe:
    listing_options.append("S&P 500 (IVV holdings)")
listing_group = st.sidebar.selectbox(
    "Exchange or index", listing_options, key="listing_group",
    help="S&P 500 membership is approximated using IVV's published equity holdings.",
)
if listing_group in exchange_counts:
    eligible_listing &= exchange_labels.eq(listing_group)
elif listing_group == "S&P 500 (IVV holdings)":
    eligible_listing &= recommendation_universe["sp500_ivv_holding"].eq(True)
base = recommendation_universe[
    sector_labels.isin(selected_sectors) & eligible_listing
].copy()
cap = base["market_cap_usd"]
if size_choice == "Large cap (≥ $10B)":
    base = base[cap >= 10_000_000_000]
elif size_choice == "Mid cap ($2B–$10B)":
    base = base[(cap >= 2_000_000_000) & (cap < 10_000_000_000)]
elif size_choice == "Small cap (< $2B)":
    base = base[cap < 2_000_000_000]

# Peer-relative composite scores recalculate on sector and size selections.
buy_inputs = ["GPA", "Book_to_Market", "cfo"]
sell_inputs = ["STA", "SNOA", "Altman_Z"]

def rank_score(frame, cols, directions):
    available = frame[cols].notna().all(axis=1)
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    if available.any():
        pieces = []
        for col, high_is_good in zip(cols, directions):
            ranks = frame.loc[available, col].rank(pct=True, method="average")
            pieces.append(ranks if high_is_good else 1.0 - ranks)
        out.loc[available] = pd.concat(pieces, axis=1).mean(axis=1)
    return out

def value(row, name):
    try:
        x = float(row.get(name))
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def fmt_input(x):
    if x is None:
        return "—"
    return f"{x:,.2f}"

def safe_div(a, b):
    return a / b if a is not None and b not in (None, 0) else None

def company_calculation_rows(row):
    rev0, cogs0 = value(row, "revenue_y0"), value(row, "cogs_y0")
    gp0 = rev0 - cogs0 if rev0 is not None and cogs0 is not None else None
    assets0 = value(row, "total_assets_y0")
    ni0, cfo0 = value(row, "net_income_y0"), value(row, "operating_cash_flow_y0")
    opening_assets = value(row, "total_assets_y1")
    latest_end = pd.to_datetime(row.get("y0_period_end"), errors="coerce")
    prior_end = pd.to_datetime(row.get("y1_period_end"), errors="coerce")
    cfo_ratio = None
    if pd.notna(latest_end) and pd.notna(prior_end) and 350 <= (latest_end - prior_end).days <= 380:
        if opening_assets is not None and opening_assets > 0:
            cfo_ratio = safe_div(cfo0, opening_assets)
    gpa = safe_div(gp0, assets0)
    sta = safe_div(ni0 - cfo0, assets0) if ni0 is not None and cfo0 is not None else None
    cash = value(row, "cash_y0")
    total_debt = value(row, "SNOA_debt")
    consolidated = value(row, "SNOA_equity")
    op_assets = assets0 - cash if assets0 is not None and cash is not None else None
    op_liabs = (assets0 - total_debt - consolidated
                if all(x is not None for x in [assets0, total_debt, consolidated]) else None)
    snoa = safe_div(op_assets - op_liabs, assets0) if op_assets is not None and op_liabs is not None else None
    x1, x2, x3, x4, x5 = [value(row, f"Altman_X{i}") for i in range(1, 6)]
    z = (0.012*x1 + 0.014*x2 + 0.033*x3 + 0.006*x4 + 0.999*x5
         if all(x is not None for x in [x1, x2, x3, x4, x5]) else None)
    equity, market_cap = value(row, "common_equity_y0"), value(row, "ratio_market_equity")
    currency = row.get("financial_currency")
    currency = str(currency) if currency is not None and pd.notna(currency) and str(currency).strip() else "unknown"
    saved = lambda col: value(row, col)
    bm = safe_div(equity, market_cap)
    return [
        {"Measure":"GPA", "Course formula":"(Revenue − COGS) ÷ Total Assets", "Substitution / inputs":f"({fmt_input(rev0)} − {fmt_input(cogs0)}) ÷ {fmt_input(assets0)}", "Recalculated":"—" if gpa is None else f"{gpa:.6f}", "Exported value":"—" if saved("GPA") is None else f"{saved('GPA'):.6f}"},
        {"Measure":"Book-to-Market", "Course formula":"Book Value of Common Equity ÷ Market Capitalization", "Substitution / inputs":f"Book equity {fmt_input(equity)} ({currency}) ÷ market cap {fmt_input(market_cap)} ({currency})", "Recalculated":"—" if bm is None else f"{bm:.6f}", "Exported value":"—" if saved("Book_to_Market") is None else f"{saved('Book_to_Market'):.6f}"},
        {"Measure": SIGNALS["cfo"].label, "Course formula": SIGNALS["cfo"].formula,
         "Substitution / inputs": f"{fmt_input(cfo0)} ÷ {fmt_input(opening_assets)}",
         "Recalculated": "—" if cfo_ratio is None else f"{cfo_ratio:.6f}",
         "Exported value": "—" if saved("cfo") is None else f"{saved('cfo'):.6f}"},
        {"Measure":"STA", "Course formula":"(Net Income − Operating Cash Flow) ÷ Total Assets", "Substitution / inputs":f"({fmt_input(ni0)} − {fmt_input(cfo0)}) ÷ {fmt_input(assets0)}", "Recalculated":"—" if sta is None else f"{sta:.6f}", "Exported value":"—" if saved("STA") is None else f"{saved('STA'):.6f}"},
        {"Measure":"SNOA", "Course formula":"(Operating Assets − Operating Liabilities) ÷ Total Assets", "Substitution / inputs":f"Operating assets {fmt_input(op_assets)}; operating liabilities {fmt_input(op_liabs)}; assets {fmt_input(assets0)}; consolidated equity {fmt_input(consolidated)}", "Recalculated":"—" if snoa is None else f"{snoa:.6f}", "Exported value":"—" if saved("SNOA") is None else f"{saved('SNOA'):.6f}"},
        {"Measure":"Altman Z", "Course formula":"0.012X1 + 0.014X2 + 0.033X3 + 0.006X4 + 0.999X5", "Substitution / inputs":f"X1={fmt_input(x1)}, X2={fmt_input(x2)}, X3={fmt_input(x3)}, X4={fmt_input(x4)} (market equity uses {currency} conversion), X5={fmt_input(x5)}", "Recalculated":"—" if z is None else f"{z:.6f}", "Exported value":"—" if saved("Altman_Z") is None else f"{saved('Altman_Z'):.6f}"},
    ]

base["BUY_score_live"] = model_score(base, BUY_CORE, [True, True, True], BUY_EXTRA, True)
base["SELL_score_live"] = model_score(base, SELL_CORE, [True, True, False], SELL_EXTRA, False)

# Adjustable BUY thresholds.
score_buy = st.sidebar.slider("Minimum BUY composite score", 0.0, 1.0, 0.70, 0.01, key="score_buy")
min_cfo_pct = st.sidebar.slider(
    "Minimum CFO / opening assets (%)", -100, 200, 0, key="min_cfo_to_opening_assets_pct",
    help=ratio_help("cfo"),
)
gpa_min = st.sidebar.slider("Minimum GPA", -1.0, 2.0, 0.0, 0.01, key="gpa_min")
bm_min = st.sidebar.slider("Minimum Book-to-Market", -1.0, 3.0, 0.0, 0.01, key="bm_min")

# Independent SELL red-flag thresholds.
score_sell = st.sidebar.slider("Minimum SELL risk score", 0.0, 1.0, 0.70, 0.01, key="score_sell")
sta_cut = st.sidebar.slider("Flag STA above", -0.5, 0.5, 0.10, 0.01, key="sta_cut")
snoa_cut = st.sidebar.slider("Flag SNOA above", -1.0, 2.0, 0.50, 0.01, key="snoa_cut")
z_cut = st.sidebar.slider("Flag Altman Z below", -2.0, 6.0, 1.81, 0.01, key="z_cut")
flags_required = st.sidebar.slider("Required SELL red flags", 1, 3, 2, 1, key="flags_required")

buy = base[
    base["BUY_score_live"].ge(score_buy)
    & base["cfo"].ge(min_cfo_pct / 100)
    & base["GPA"].ge(gpa_min)
    & base["Book_to_Market"].ge(bm_min)
].copy()
buy = buy.sort_values("BUY_score_live", ascending=False)

sell = base.copy()
sell["STA_flag"] = sell["STA"].gt(sta_cut)
sell["SNOA_flag"] = sell["SNOA"].gt(snoa_cut)
sell["Altman_flag"] = sell["Altman_Z"].lt(z_cut)
sell["SELL_red_flags"] = sell[["STA_flag", "SNOA_flag", "Altman_flag"]].sum(axis=1)
sell = sell[
    sell["SELL_score_live"].ge(score_sell)
    & sell["SELL_red_flags"].ge(flags_required)
].sort_values("SELL_score_live", ascending=False)

# Top-level counts and data-quality visibility.
pulled = int(df.get("data_pull_status", pd.Series(index=df.index, dtype=object)).isin(["pulled", "partial"]).sum())
partial = int((df.get("data_pull_status", pd.Series(index=df.index, dtype=object)) == "partial").sum())
rankable_buy = int(recommendation_universe[buy_inputs].notna().all(axis=1).sum())
rankable_sell = int(recommendation_universe[sell_inputs].notna().all(axis=1).sum())

with screener_tab:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Companies in filter", f"{len(base):,}", f"{len(df):,} in screening universe", delta_color="off")
    m2.metric("BUY candidates", f"{len(buy):,}", f"{rankable_buy:,} fully rankable before filters")
    m3.metric("SELL candidates", f"{len(sell):,}", f"{rankable_sell:,} fully rankable before filters")
    m4.metric("Full core statements", f"{int((df.get('data_pull_status', pd.Series(dtype=object)) == 'pulled').sum()):,}/{len(df):,}", f"{partial} partial")
    strategy_tab, candidate_search_tab, sector_screen_tab, ney_tab, top_tab, remaining_tab, conclusion_tab = st.tabs(
        ["Strategy Lab", "BUY / SELL", "Sector Screen", "Earnings yield", "Top candidates", "Remaining candidates", "Investment conclusions"],
        key="screener_view", on_change="rerun",
    )

buy_ranked = buy.copy()
buy_ranked.insert(0, "Rank", range(1, len(buy_ranked) + 1))
sell_ranked = sell.copy()
sell_ranked.insert(0, "Rank", range(1, len(sell_ranked) + 1))

def buy_table(frame):
    view = frame[["Rank", "ticker", "company_name", "sector", "GPA", "Book_to_Market", "cfo", "liabilities_to_assets", "BUY_score_live"]].copy()
    view["Rating"] = "BUY"
    view["Composite (%)"] = view["BUY_score_live"].map(lambda x: f"{x:.1%}")
    view = view[["Rating", "Rank", "Composite (%)", "company_name", "ticker", "sector", "GPA", "Book_to_Market", "cfo", "liabilities_to_assets"]]
    return view.rename(columns={"company_name":"Company", "ticker":"Ticker", "sector":"Sector", "Book_to_Market":"Book-to-Market"})

def sell_table(frame):
    view = frame[["Rank", "ticker", "company_name", "sector", "STA", "SNOA", "Altman_Z", "liabilities_to_assets", "SELL_score_live"]].copy()
    view["Rating"] = "SELL risk"
    view["Composite (%)"] = view["SELL_score_live"].map(lambda x: f"{x:.1%}")
    view = view[["Rating", "Rank", "Composite (%)", "company_name", "ticker", "sector", "STA", "SNOA", "Altman_Z", "liabilities_to_assets"]]
    return view.rename(columns={"company_name":"Company", "ticker":"Ticker", "sector":"Sector", "Altman_Z":"Altman Z"})


SCREEN_RATIO_HELP = {
    "liabilities_to_assets": st.column_config.NumberColumn("Liabilities / assets", format="percent", help=ratio_help("liabilities")),
    "GPA": st.column_config.NumberColumn(format="percent", help=ratio_help("gpa")),
    "Book-to-Market": st.column_config.NumberColumn(format="percent", help=ratio_help("book_to_market")),
    "cfo": st.column_config.NumberColumn(SIGNALS["cfo"].label, format="percent", help=ratio_help("cfo")),
    "STA": st.column_config.NumberColumn(format="percent", help=ratio_help("sta")),
    "SNOA": st.column_config.NumberColumn(format="percent", help=ratio_help("SNOA")),
    "Altman Z": st.column_config.NumberColumn(format="%.2f", help=ratio_help("Altman_Z")),
}


def render_candidate_table(frame, side):
    table = buy_table(frame) if side == "BUY" else sell_table(frame)
    color = "#17603e" if side == "BUY" else "#a52d35"
    styled = table.style.map(lambda _: f"color: {color}; font-weight: 700;", subset=["Rating", "Composite (%)"])
    st.dataframe(styled, width="stretch", hide_index=True, column_config=SCREEN_RATIO_HELP)


def search_candidates(frame, query, sector):
    if sector is not None:
        frame = frame.loc[sector_labels.reindex(frame.index).eq(sector)]
    query = query.strip()
    if not query:
        return frame
    ticker_matches = frame["ticker"].str.contains(query, case=False, regex=False, na=False)
    name_matches = frame["company_name"].str.contains(query, case=False, regex=False, na=False)
    return frame.loc[ticker_matches | name_matches]


if screener_tab.open and candidate_search_tab.open:
    with candidate_search_tab:
        candidate_sector = st.selectbox(
            "Candidate sector", [None, *sorted(sector_labels.loc[base.index].unique())],
            format_func=lambda sector: "All filtered sectors" if sector is None else sector,
            key="candidate_search_sector",
            help="Limits the results to this sector. To rank companies against sector peers, use Sectors in Screen filters.",
        )
        buy_search_tab, sell_search_tab = st.tabs(["BUY", "SELL risk"])
        for panel, side, candidates in [(buy_search_tab, "BUY", buy_ranked), (sell_search_tab, "SELL", sell_ranked)]:
            with panel:
                query = st.text_input(
                    f"Search {side} candidates", placeholder="Ticker or company name",
                    key=f"{side.lower()}_candidate_search",
                )
                results = search_candidates(candidates, query, candidate_sector)
                if results.empty:
                    st.info(f"No {side} candidates match. Try a different search or adjust your filters.")
                else:
                    st.caption(f"{len(results):,} matching {side} candidates. Ranks follow the current screen.")
                    render_candidate_table(results, side)


with sector_screen_tab:
    sector = st.selectbox("Sector", sector_counts.index.tolist(), key="sector_screen")

if sector_screen_tab.open and screener_tab.open:
    with sector_screen_tab:
        sector_rows = recommendation_universe.loc[sector_labels.eq(sector)]
        st.subheader(f"{sector} · {len(sector_rows):,} companies")
        st.caption("This screen includes every company in the selected sector from the app’s eligible universe.")

        market_col, etf_col = st.columns([2, 3])
        with market_col:
            st.markdown("#### Market cap by company country")
            countries = sector_rows["ticker"].map(issuer_countries)
            reported = countries.notna()
            weights = sector_rows["market_cap_usd"].where(sector_rows["market_cap_usd"].gt(0), 0)
            country_caps = weights[reported].groupby(countries[reported]).sum().sort_values(ascending=False)
            total_cap = weights.sum()
            if total_cap > 0 and not country_caps.empty:
                chart_caps = country_caps.head(5).copy()
                remainder = country_caps.iloc[5:].sum()
                unknown = weights[~reported].sum()
                if remainder > 0:
                    chart_caps.loc["Other countries"] = remainder
                if unknown > 0:
                    chart_caps.loc["Unknown"] = unknown
                geography = chart_caps.div(total_cap).rename_axis("Country").reset_index(name="Share")
                geo_chart = px.bar(
                    geography, x="Share", y="Country", text="Share", orientation="h",
                    color_discrete_sequence=["#a9472b"],
                )
                geo_chart.update_traces(texttemplate="%{x:.1%}", textposition="outside", cliponaxis=False)
                geo_chart.update_xaxes(tickformat=".0%", range=[0, 1.18], title="Share of sector market cap")
                geo_chart.update_yaxes(autorange="reversed", title=None)
                geo_chart.update_layout(height=275, margin=dict(l=8, r=12, t=8, b=32))
                st.plotly_chart(geo_chart, width="stretch", config={"displayModeBar": False})
            else:
                st.info("Country coverage is unavailable for this sector.")

        with etf_col:
            st.markdown("#### Sector ETF performance")
            sector_name = SECTOR_ETF_LABELS.get(sector, sector)
            fund_tickers = tuple(
                fund[sector_name] for fund in (SECTOR_ETFS, VANGUARD_SECTOR_ETFS) if sector_name in fund
            )
            if fund_tickers:
                closes = sector_etf_prices(fund_tickers, "3mo")
                complete = closes.loc[closes.index.date <= latest_market_close_date()] if not closes.empty else closes
                quotes = yahoo_regular_session_quotes(fund_tickers)
                fund_columns = st.columns(len(fund_tickers))
                chart_series = {}
                for column, ticker in zip(fund_columns, fund_tickers):
                    column.caption(f"{sector_fund_name(sector_name, ticker)} · **{ticker}**")
                    move = latest_etf_move(complete, ticker)
                    if ticker in quotes:
                        change, quoted_at = quotes[ticker]
                        column.metric(ticker, f"{change:+.2%}", label_visibility="collapsed")
                        column.caption(f"Yahoo Finance quote · {market_quote_time(quoted_at)}")
                    elif move:
                        change, last_close = move
                        column.metric(ticker, f"{change:+.2%}", label_visibility="collapsed")
                        column.caption(f"Adjusted return at the {last_close:%b %d} close")
                    else:
                        column.caption("Latest move unavailable")
                    if ticker in closes:
                        series = closes[ticker].dropna()
                        if len(series) >= 2:
                            chart_series[ticker] = series
                if chart_series:
                    aligned = pd.concat(chart_series, axis=1, join="inner").sort_index()
                    if len(aligned) >= 2:
                        returns = aligned.div(aligned.iloc[0]).sub(1)
                        trend = px.line(
                            returns, labels={"index": "Session", "value": "Cumulative return", "variable": "ETF"},
                            color_discrete_sequence=["#a9472b", "#57544f"],
                        )
                        trend.update_yaxes(tickformat=".0%")
                        trend.update_xaxes(title=None)
                        trend.update_layout(
                            height=275, margin=dict(l=8, r=12, t=8, b=30),
                            legend=dict(orientation="h", y=1.05, title_text=""),
                        )
                        st.plotly_chart(trend, width="stretch", config={"displayModeBar": False})
                        st.caption(f"Adjusted returns through {aligned.index[-1]:%b %d, %Y}. The current session can change before the close.")
                    else:
                        st.info("The available ETF histories do not overlap enough for a comparison.")
                else:
                    st.info("Recent ETF prices are unavailable.")
            else:
                st.info("This sector has no mapped U.S. sector ETFs.")

        st.markdown("#### All companies in this sector")
        stocks = sector_rows[["ticker", "company_name", "exchange_name", "market_cap_usd", "GPA", "STA", "liabilities_to_assets"]].join(
            universe_signals["normalized_earnings_yield"]
        ).sort_values("market_cap_usd", ascending=False, na_position="last")
        stocks.insert(3, "country", stocks["ticker"].map(issuer_countries).fillna("Unknown"))
        st.dataframe(stocks, hide_index=True, width="stretch", column_config={
            "ticker": "Ticker", "company_name": "Company", "exchange_name": "Exchange", "country": "Reported country",
            "market_cap_usd": st.column_config.NumberColumn("Market cap (USD)", format="dollar"),
            "GPA": st.column_config.NumberColumn("Gross profit / assets", format="percent", help=ratio_help("gpa")),
            "liabilities_to_assets": st.column_config.NumberColumn("Liabilities / assets", format="percent", help=ratio_help("liabilities")),
            "STA": st.column_config.NumberColumn("Scaled total accruals", format="percent", help=ratio_help("sta")),
            "normalized_earnings_yield": st.column_config.NumberColumn(
                "Five-year NEY", format="percent", help=ratio_help("normalized_earnings_yield", sector_ney_medians.get(sector)),
            ),
        })
        with st.expander("Compare companies in this sector"):
            render_comparison(f"sector_screen_compare_{sector}", sector_rows["ticker"].tolist())
        with st.expander("Compare sector valuations"):
            valuation = recommendation_universe[["sector", "Book_to_Market"]].join(
                universe_signals["normalized_earnings_yield"]
            )
            sector_summary = valuation.groupby("sector").agg(
                Listings=("sector", "size"), With_yield=("normalized_earnings_yield", "count"),
                Book_to_market=("Book_to_Market", "median"), With_book_to_market=("Book_to_Market", "count"),
            )
            sector_summary["Median NEY"] = sector_ney_medians
            measure = st.radio("Compare by", ["Five-year earnings yield", "Book-to-market"], horizontal=True)
            comparison_col = "Median NEY" if measure == "Five-year earnings yield" else "Book_to_market"
            st.caption(
                "Higher median yields or book-to-market ratios indicate lower prices relative to the selected measure. "
                "Sector medians use covered companies; five-year earnings yield requires at least five observations."
            )
            comparable = sector_summary.reset_index().dropna(subset=[comparison_col]).sort_values(comparison_col)
            if not comparable.empty:
                fig = px.bar(
                    comparable, x=comparison_col, y="sector", orientation="h",
                    color_discrete_sequence=["#a9472b"], hover_data=["With_yield", "With_book_to_market", "Listings"],
                )
                fig.update_xaxes(tickformat=".0%", title=measure)
                fig.update_yaxes(title=None)
                fig.update_layout(height=305, margin=dict(l=8, r=12, t=8, b=30))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.dataframe(sector_summary.sort_values(comparison_col, ascending=False), width="stretch", column_config={
                "Median NEY": st.column_config.NumberColumn(format="percent", help=ratio_help("normalized_earnings_yield")),
                "Book_to_market": st.column_config.NumberColumn("Median book-to-market", format="percent", help=ratio_help("book_to_market")),
                "With_yield": "With five-year NEY", "With_book_to_market": "With book-to-market",
            })

def render_sector_comparison(distribution):
    available = distribution.index.tolist()
    selected = st.multiselect(
        "Sectors to compare", available, default=available[:2], max_selections=3,
        key="sector_comparison_sectors",
        help="Compare up to three sectors using the companies in the current screen.",
    )
    if len(selected) < 2:
        st.info("Select at least two sectors to compare their ratios.")
        return
    ratios = comparison_ratios(base)
    groups = sector_labels.loc[base.index]
    medians = ratios.groupby(groups).median().reindex(selected)
    display, shades = comparison_rows(medians)
    counts = distribution.loc[selected, "Companies"]
    rows = {"Companies in filter": {name: f"{count:,}" for name, count in counts.items()}, **display}
    table = pd.DataFrame.from_dict(rows, orient="index")
    style_grid = pd.DataFrame.from_dict(shades, orient="index").reindex_like(table).fillna("")
    st.caption("Sector medians use companies with a value for each ratio. Green marks the stronger median where the ratio has a ranking direction.")
    st.dataframe(table.style.apply(lambda _: style_grid, axis=None), width="stretch")
    yield_counts = ratios["normalized_earnings_yield"].groupby(groups).count().reindex(selected)
    st.caption("Verified five-year yield coverage · " + " · ".join(
        f"{name} {yield_counts.at[name]:,}/{counts.at[name]:,}" for name in selected
    ))


def open_distribution_sector():
    chart = st.session_state.get("sector_candidate_chart", {})
    points = chart.get("selection", {}).get("points", [])
    if points:
        selected = points[-1].get("y")
        if isinstance(selected, str):
            st.session_state["sector_candidate_drilldown"] = selected


def render_sector_distribution(distribution):
    st.subheader("BUY and SELL distribution by sector")
    st.caption("Percentages use the number of filtered companies in each sector. Select a bar to see its candidates.")
    buy_leader, sell_leader = st.columns(2)
    chart = go.Figure()
    for side, panel, colors in [
        ("BUY", buy_leader, ("#17603e", "#82b39a")),
        ("SELL risk", sell_leader, ("#a52d35", "#d59298")),
    ]:
        counts = distribution[side]
        shares = counts.div(distribution["Companies"])
        highest = counts.max()
        leading_sectors = counts.index[counts.eq(highest)].tolist() if highest > 0 else []
        panel.metric(
            f"Most {side} candidates", f"{highest:,}",
            ", ".join(leading_sectors) if leading_sectors else None,
            delta_color="off",
        )
        chart.add_bar(
            name=side, x=counts, y=counts.index, orientation="h",
            marker_color=[colors[0] if sector in leading_sectors else colors[1] for sector in counts.index],
            text=[f"{count:,} ({share:.1%})" for count, share in zip(counts, shares)],
            textposition="outside", cliponaxis=False,
            customdata=np.column_stack((shares, distribution["Companies"])),
            hovertemplate=(
                f"<b>%{{y}}</b><br>{side}: %{{x:,}} of %{{customdata[1]:,.0f}} companies"
                "<br>%{customdata[0]:.1%} of sector<extra></extra>"
            ),
        )
    chart.update_layout(
        barmode="group", bargap=.28, height=max(235, 100 + 48 * len(distribution)),
        clickmode="event+select", dragmode=False,
        margin=dict(l=10, r=22, t=12, b=48),
        legend=dict(orientation="h", y=1.08),
        paper_bgcolor="#fffefa", plot_bgcolor="#fffefa",
    )
    peak = distribution[["BUY", "SELL risk"]].to_numpy().max()
    chart.update_xaxes(title="Candidates", range=[0, max(1, peak * 1.36)], fixedrange=True, gridcolor="#ebe5da")
    chart.update_yaxes(title=None, autorange="reversed", fixedrange=True, automargin=True)
    st.plotly_chart(
        chart, width="stretch", key="sector_candidate_chart", on_select=open_distribution_sector,
        selection_mode="points", config={"displayModeBar": False},
    )

    options = distribution.index.tolist()
    if st.session_state.get("sector_candidate_drilldown") not in options:
        st.session_state["sector_candidate_drilldown"] = None
    picked = st.selectbox(
        "Explore candidates by sector", [None, *options], key="sector_candidate_drilldown",
        format_func=lambda sector: "Choose a sector" if sector is None else sector,
    )
    if picked is None:
        return
    st.subheader(f"{picked} candidates")
    buy_panel, sell_panel = st.tabs(["BUY", "SELL risk"])
    for panel, side, ranked in [(buy_panel, "BUY", buy_ranked), (sell_panel, "SELL risk", sell_ranked)]:
        with panel:
            candidates = search_candidates(ranked, "", picked)
            share = len(candidates) / distribution.at[picked, "Companies"]
            if candidates.empty:
                st.info(f"No {side} candidates in {picked} under the current filters.")
            else:
                st.caption(f"{len(candidates):,} {side} candidates · {share:.1%} of filtered {picked} companies")
                render_candidate_table(candidates, side)


with compare_tab:
    compare_sectors_tab, compare_companies_tab = st.tabs(
        ["Compare Sectors", "Compare Companies"], key="compare_mode", on_change="rerun",
    )
    with compare_companies_tab:
        render_comparison("screener_comparison")
    if compare_tab.open and compare_sectors_tab.open:
        with compare_sectors_tab:
            if base.empty:
                st.info("No companies match the current screen filters.")
            else:
                distribution = sector_labels.loc[base.index].value_counts().rename("Companies").to_frame()
                for side, candidates in [("BUY", buy_ranked), ("SELL risk", sell_ranked)]:
                    counts = sector_labels.loc[candidates.index].value_counts()
                    distribution[side] = counts.reindex(distribution.index, fill_value=0)
                render_sector_comparison(distribution)
                render_sector_distribution(distribution)
                with st.expander("Compare companies within a sector", expanded=True):
                    peer_sector = st.selectbox("Choose sector for company comparison", distribution.index.tolist(), key="compare_peer_sector")
                    render_comparison(f"sector_compare_{peer_sector}", base.loc[sector_labels.loc[base.index].eq(peer_sector), "ticker"].tolist())

with strategy_tab:
    st.subheader("Accounting signal ranker")
    preset = st.selectbox("Investment strategy", ["Custom", *PRESETS], key="strategy_preset")
    signals = universe_signals.loc[base.index].assign(book_to_market=base["Book_to_Market"])
    directions = {key: details[2] for key, details in RATIO_DETAILS.items()}
    directions["liabilities"] = False
    if preset == "Custom":
        controls = st.columns(6)
        weights = {
            key: column.number_input(
                signal.label, min_value=0, max_value=100,
                value=0 if key in ("normalized_earnings_yield", "liabilities") else 25, step=5, key=f"weight_{key}",
                help=ratio_help(key),
            )
            for (key, signal), column in zip(
                ((key, signal) for key, signal in SIGNALS.items() if signal.higher_is_better is not None or key == "liabilities"),
                controls,
            )
        }
    else:
        weights = PRESETS[preset]
        st.caption(" · ".join(f"{RATIO_DETAILS[key][0]} {weight}%" for key, weight in weights.items()))
    if preset in {"Momentum", "Low Risk", "Insider Buying"}:
        max_sample = 12 if preset == "Insider Buying" else 40
        allowed = base.loc[base["currency"].eq("USD")] if preset == "Insider Buying" else base
        sample = allowed.sort_values("market_cap_usd", ascending=False).head(max_sample)
        requested = st.multiselect(
            "Choose companies for fresh market data", allowed["ticker"].sort_values().tolist(),
            max_selections=max_sample, format_func=company_option, key=f"market_sample_{preset}",
            placeholder=f"Defaults to the {max_sample} largest companies in the current filter",
        )
        if requested:
            sample = allowed.loc[allowed["ticker"].isin(requested)]
        market_signal = "insider_purchase_yield" if preset == "Insider Buying" else ("momentum" if preset == "Momentum" else "volatility")
        data_key = (preset, tuple(sample["ticker"]))
        signals[market_signal] = np.nan
        latest_market = st.session_state.get("strategy_market_results", {})
        if st.button("Load market data", key=f"market_strategy_load_{preset}", disabled=sample.empty):
            with st.spinner("Loading market data for the selected companies…"):
                if preset == "Insider Buying":
                    values = pd.Series({
                        item.ticker: fetch_insider_purchases(item.ticker, item.market_cap_usd)
                        for item in sample.itertuples()
                    })
                else:
                    history = fetch_price_signals(tuple(sample["ticker"]))
                    values = history.get(market_signal, pd.Series(dtype=float))
                latest_market[data_key] = values
                st.session_state["strategy_market_results"] = latest_market
        if data_key in latest_market:
            signals[market_signal] = base["ticker"].map(latest_market[data_key])
        st.caption(
            f"Market data scope: {len(sample)} companies. "
            + ("Ranks reported open-market purchases within 90 days; blank means no verified positive purchase signal."
               if preset == "Insider Buying" else "Only stocks with sufficient adjusted price history can rank.")
        )
    peer_choice, cutoff_choice = st.columns(2)
    peer_scope = peer_choice.radio("Ranking peers", ["Filtered universe", "Within sector", "Within market"], horizontal=True)
    cutoff = cutoff_choice.slider("Candidate tails (%)", 5, 25, 10, 5) / 100
    groups = {"Within sector": base["sector"], "Within market": market.reindex(base.index)}.get(peer_scope)
    percentiles, scores = rank_signals(signals, weights, groups, directions)
    st.caption(f"{len(scores):,} of {len(base):,} filtered companies rank with the active weights.")
    if not sum(weights.values()):
        st.info("Set at least one signal weight above zero.")
    elif scores.empty:
        st.info("The selected inputs have insufficient coverage. For five-year valuation coverage, check more stocks in Earnings yield.")
    else:
        ranks = scores.rank(method="average", pct=True)
        if groups is not None:
            ranks = scores.groupby(groups.reindex(scores.index)).rank(method="average", pct=True)
        classification = np.select(
            [ranks.gt(1 - cutoff), ranks.le(cutoff)],
            ["Long candidate", "Short research candidate"] if len(scores) >= 5 and preset in {"Custom", "Quality", "Value", "Quantitative Value (QV)"}
            else ["Higher rank", "Lower rank"],
            default="Neutral",
        )
        ranked = base.loc[scores.index, ["ticker", "company_name", "sector", "five_year_average_eps", "earnings_yield_currency"]].assign(
            Score=scores, Peer_percentile=ranks, Screen=classification,
            normalized_earnings_yield=signals["normalized_earnings_yield"],
        ).sort_values("Score", ascending=False)
        st.dataframe(ranked, hide_index=True, width="stretch", column_config={
            "Score": st.column_config.NumberColumn("Strategy score", format="percent"),
            "Peer_percentile": st.column_config.NumberColumn("Peer percentile", format="percent"),
            "five_year_average_eps": st.column_config.NumberColumn("Five-year EPS", format="%.2f"),
            "earnings_yield_currency": "EPS currency",
            "normalized_earnings_yield": st.column_config.NumberColumn("Five-year NEY", format="percent", help=ratio_help("normalized_earnings_yield")),
        })
        export = ranked.join(signals.drop(columns="normalized_earnings_yield"))
        st.download_button("Download ranked universe", export.to_csv(index=False), "alsaidan-signal-rankings.csv", "text/csv")
        selected_index = st.selectbox(
            "Inspect a ranked company", ranked.index.tolist(),
            format_func=lambda index: company_option(ranked.at[index, "ticker"]),
        )
        result = ranked.loc[selected_index]
        st.markdown(f"**{escape(result['ticker'])} · {result['Screen']}**")
        evidence = []
        for key, weight in weights.items():
            if weight:
                percentile = percentiles.at[selected_index, key]
                evidence.append({
                    "Signal": RATIO_DETAILS[key][0], "Weight": weight / sum(weights.values()),
                    "Ratio": signals.at[selected_index, key], "Favorable percentile": percentile,
                    "Score contribution": percentile * weight / sum(weights.values()),
                })
        st.dataframe(pd.DataFrame(evidence), hide_index=True, width="stretch", column_config={
            label: st.column_config.NumberColumn(label, format="percent")
            for label in ["Weight", "Ratio", "Favorable percentile", "Score contribution"]
        })
    with st.expander("Signal formulas and interpretation"):
        for key in RATIO_DETAILS:
            st.markdown(f"**{RATIO_DETAILS[key][0]}** · {ratio_help(key).split('. ', 1)[1]}")

with ney_tab:
    window = st.radio("Fiscal years", ["Three years", "Five years"], horizontal=True, key="ney_window")
    if window == "Three years":
        st.subheader("Three-year normalized earnings yield")
        st.caption("Average diluted EPS over three consecutive fiscal years divided by the latest verified share price in the same currency and on the same share basis.")
        table = base[["ticker", "company_name", "sector", "currency"]].rename(columns={"currency": "Trading currency"}).join(three_year_earnings, on="ticker")
        table["status"] = table["status"].fillna("Awaiting EPS and market data")
        yields = table["normalized_earnings_yield"]
        st.caption(f"{yields.notna().sum():,} of {len(table):,} filtered companies have a verified three-year yield.")
        include_missing = st.checkbox("Include companies with unavailable yields", value=True, key="ney_three_include_missing")
        threshold = st.number_input("Minimum three-year yield (%)", value=None, placeholder="Any yield", step=0.5)
        eligible = yields.notna() if threshold is None else yields.ge(threshold / 100)
        table = table.loc[eligible | (include_missing & yields.isna())]
        st.dataframe(
            table.sort_values("normalized_earnings_yield", ascending=False),
            hide_index=True, width="stretch", column_config={
                "average_eps": st.column_config.NumberColumn("Average diluted EPS", format="%.2f"),
                "price": st.column_config.NumberColumn("Share price", format="%.2f"),
                "price_date": "Price date",
                "price_symbol": "Price symbol",
                "currency": "Verified price / EPS currency",
                "fiscal_years": "Annual EPS observations",
                "status": "Status",
                "normalized_earnings_yield": st.column_config.NumberColumn("Three-year NEY", format="percent"),
                "eps_source": "EPS source",
                "last_fiscal_end": "Latest fiscal year end",
            },
        )
    else:
        st.subheader("Five-year normalized earnings yield")
        st.caption("Average annual diluted EPS over five consecutive fiscal years ÷ latest verified share price in the same currency. Each company shows the price date and currency.")
        if st.session_state.get("ney_refresh_notice"):
            st.caption(st.session_state["ney_refresh_notice"])
        selected_ney = st.multiselect(
            "Check more companies", base["ticker"].sort_values().tolist(), format_func=company_option,
            max_selections=10, key="ney_check_tickers",
        )
        if st.button("Check five-year earnings", disabled=not selected_ney):
            with st.spinner("Checking reported EPS and share prices…"):
                refresh_ney(selected_ney)
        neq = base[["ticker", "company_name", "sector", "currency", "five_year_average_eps", "earnings_yield_close"]].rename(columns={"currency": "Trading currency"}).join(
            universe_signals["normalized_earnings_yield"],
        )
        neq["Price date"] = neq["ticker"].map(earnings_snapshot["price_date"])
        neq["Verified price / EPS currency"] = neq["ticker"].map(earnings_snapshot["currency"])
        neq["Price symbol"] = neq["ticker"].map(earnings_snapshot["price_symbol"]).fillna(neq["ticker"])
        neq["Status"] = neq["ticker"].map(earnings_snapshot["status"]).fillna("Five-year history unchecked")
        neq["Annual EPS years"] = neq["ticker"].map(reported_eps_counts).fillna(0).astype(int)
        neq["Latest annual EPS"] = neq["ticker"].map(latest_reported_eps["eps"])
        neq["EPS currency"] = neq["ticker"].map(latest_reported_eps["currency"])
        neq["Trailing EPS (TTM)"] = neq["ticker"].map(trailing_eps_snapshot["trailing_eps"])
        neq["Trailing EPS currency"] = neq["ticker"].map(trailing_eps_snapshot["currency"])
        pending = neq["Status"].eq("Five-year history unchecked") & neq["Annual EPS years"].gt(0)
        neq.loc[pending & neq["Annual EPS years"].eq(5), "Status"] = "Five EPS observations found; price and splits unchecked"
        neq.loc[pending & neq["Annual EPS years"].lt(5), "Status"] = "Partial annual EPS history"
        trailing_only = neq["Status"].eq("Five-year history unchecked") & neq["Trailing EPS (TTM)"].notna()
        neq.loc[trailing_only, "Status"] = "Trailing EPS available; annual history unverified"
        neq["Sector median"] = neq["sector"].map(sector_ney_medians)
        reported_count = (neq["Latest annual EPS"].notna() | neq["Trailing EPS (TTM)"].notna()).sum()
        st.caption(
            f"{reported_count:,} of {len(neq):,} filtered companies have reported EPS. "
            f"{neq['normalized_earnings_yield'].notna().sum():,} have a verified five-year yield."
        )
        show_missing = st.checkbox("Include companies with partial or unchecked yields", value=True)
        minimum = st.number_input("Minimum NEY (%)", value=None, placeholder="Any yield", step=0.5)
        yields = neq["normalized_earnings_yield"]
        if minimum is not None:
            neq = neq.loc[yields.ge(minimum / 100) | (show_missing & yields.isna())]
        elif not show_missing:
            neq = neq.loc[yields.notna()]
        st.dataframe(neq.sort_values("normalized_earnings_yield", ascending=False, na_position="last"),
                     hide_index=True, width="stretch", column_config={
            "five_year_average_eps": st.column_config.NumberColumn("Average annual EPS", format="%.2f"),
            "earnings_yield_close": st.column_config.NumberColumn("Share price", format="%.2f"),
            "normalized_earnings_yield": st.column_config.NumberColumn("Five-year NEY", format="percent", help=ratio_help("normalized_earnings_yield")),
            "Sector median": st.column_config.NumberColumn("Sector median NEY", format="percent"),
            "Latest annual EPS": st.column_config.NumberColumn(format="%.2f"),
            "Trailing EPS (TTM)": st.column_config.NumberColumn(format="%.2f"),
        })

with top_tab:
    st.caption("Composite: 85% original course signals and 15% supplemental signals. Missing supplemental inputs use the core score; rankings are not return forecasts.")
    top_count = st.radio(
        "Candidates per list", [5, 10, 25], format_func=lambda count: f"Top {count}",
        horizontal=True, key="top_candidate_count",
    )
    st.caption("BUY: 85% core profitability, value and CFO; 5% each ROA, net margin and asset turnover. SELL risk: 85% STA, SNOA and Altman Z; 15% low current ratio. Existing cutoffs and red flags still apply.")
    buy_col, sell_col = st.columns(2, vertical_alignment="top")
    with buy_col:
        st.markdown(f'<h2 class="buy-title">Top {top_count} BUY</h2>', unsafe_allow_html=True)
        if buy.empty:
            st.write("No companies meet the current BUY filters.")
        else:
            render_candidate_table(buy_ranked.head(top_count), "BUY")
    with sell_col:
        st.markdown(f'<h2 class="sell-title">Top {top_count} SELL</h2>', unsafe_allow_html=True)
        if sell.empty:
            st.write("No companies meet the current SELL filters.")
        else:
            render_candidate_table(sell_ranked.head(top_count), "SELL")

with remaining_tab:
    st.subheader("All remaining candidates")
    st.caption(f"Ranks {top_count + 1} onward, based on the list size selected in Top candidates.")
    buy_col, sell_col = st.columns(2)
    with buy_col:
        st.markdown('<h3 class="buy-title">Remaining BUY candidates</h3>', unsafe_allow_html=True)
        buy_rest = buy_ranked.iloc[top_count:]
        if buy_rest.empty:
            st.write("There are no additional BUY candidates under the current filters.")
        else:
            render_candidate_table(buy_rest, "BUY")
    with sell_col:
        st.markdown('<h3 class="sell-title">Remaining SELL risk candidates</h3>', unsafe_allow_html=True)
        sell_rest = sell_ranked.iloc[top_count:]
        if sell_rest.empty:
            st.write("There are no additional SELL risk candidates under the current filters.")
        else:
            render_candidate_table(sell_rest, "SELL")

with company_tab:
    st.subheader("Individual company analysis")
    choices = base.sort_values("ticker")["ticker"].dropna().unique().tolist()
    lookup_ticker = st.session_state.get("lookup_ticker")
    if lookup_ticker in company_names and lookup_ticker not in choices:
        choices = sorted([*choices, lookup_ticker])
    selected = st.selectbox(
        "Select a company", choices, key="company_analysis_ticker",
        format_func=lambda ticker: f"{ticker} · {company_names[ticker]}",
    ) if choices else None
    if selected:
        filtered_row = base.loc[base["ticker"].eq(selected)]
        in_screen = not filtered_row.empty
        row = filtered_row.iloc[0] if in_screen else recommendation_universe.loc[
            recommendation_universe["ticker"].eq(selected)
        ].iloc[0]
        st.markdown(f"### {row.get('company_name', selected)} ({selected})")
        profile_metrics = universe_signals.assign(
            book_to_market=recommendation_universe["Book_to_Market"],
            SNOA=recommendation_universe["SNOA"],
            Altman_Z=recommendation_universe["Altman_Z"],
        )
        peers = profile_metrics.loc[recommendation_universe["sector"].eq(row["sector"])]
        medians = peers.median().where(peers.count().ge(5))
        profile_value = profile_metrics.loc[row.name]
        k1, k2, k3, k4 = st.columns(4)
        for panel, key in zip((k1, k2, k3, k4), ("gpa", "book_to_market", "cfo", "Altman_Z")):
            amount = profile_value[key]
            formatted = (
                "—" if pd.isna(amount) else f"{amount:.2f}" if key == "Altman_Z" else f"{amount:.2%}"
            )
            panel.metric(RATIO_DETAILS[key][0], formatted, help=ratio_help(key, medians[key]))
        k5, k6, k7, k8, k9 = st.columns(5)
        for panel, key in zip((k5, k6), ("sta", "SNOA")):
            amount = profile_value[key]
            panel.metric(RATIO_DETAILS[key][0], f"{amount:.2%}" if pd.notna(amount) else "—",
                         help=ratio_help(key, medians[key]))
        liability_ratio = profile_value["liabilities"]
        k9.metric("Liabilities / assets", f"{liability_ratio:.2%}" if pd.notna(liability_ratio) else "—",
                  help=ratio_help("liabilities", medians["liabilities"]))
        k7.metric("Market cap", "—" if pd.isna(row.market_cap_usd) else f"${row.market_cap_usd/1e9:,.1f}B")
        k8.metric("Trading currency", str(row["currency"]) if pd.notna(row["currency"]) else "Unknown",
                  help="Currency of the listed shares; financial statement currency may differ.")
        st.caption(f"Statement currency: {row['financial_currency'] if pd.notna(row['financial_currency']) else 'Unknown'}")
        with st.expander("Additional profitability and liquidity ratios"):
            for panel, key in zip(st.columns(4), ("roa", "net_margin", "asset_turnover", "current_ratio")):
                amount = profile_value[key]
                shown = "—" if pd.isna(amount) else f"{amount:.2f}x" if key in ("asset_turnover", "current_ratio") else f"{amount:.2%}"
                panel.metric(RATIO_DETAILS[key][0], shown, help=ratio_help(key, medians[key]))
        neyield = profile_value["normalized_earnings_yield"]
        ne_sector = medians["normalized_earnings_yield"]
        ny, avg, median = st.columns(3)
        ny.metric("Five-year normalized earnings yield", f"{neyield:.2%}" if pd.notna(neyield) else "Unavailable",
                  help=ratio_help("normalized_earnings_yield", ne_sector))
        average_eps = row["five_year_average_eps"]
        avg.metric("Five-year average diluted EPS",
                   f"{average_eps:,.2f} {row['earnings_yield_currency']}" if pd.notna(average_eps) else "—")
        median.metric("Sector median NEY", f"{ne_sector:.2%}" if pd.notna(ne_sector) else "—")
        if selected in earnings_snapshot.index:
            record = earnings_snapshot.loc[selected]
            if pd.notna(neyield):
                price_symbol = record["price_symbol"] if pd.notna(record["price_symbol"]) else selected
                st.caption(f"{price_symbol} share price {record['price']:,.2f} {record['currency']} · {record['price_date']}.")
            else:
                years = record.get("fiscal_years", 0)
                coverage = f" ({int(years)}/5 years)" if pd.notna(years) else ""
                st.caption(f"{record['status']}{coverage}.")
        else:
            st.caption("Five-year EPS history has not been checked for this company.")
        if st.button("Check current price and five-year EPS", key="profile_ney_refresh"):
            with st.spinner("Checking reported EPS and share price…"):
                refresh_ney([selected])
        if selected in three_year_earnings.index:
            record = three_year_earnings.loc[selected]
            yield_three = record["normalized_earnings_yield"]
            three_yield_col, three_eps_col = st.columns(2)
            three_yield_col.metric("Three-year normalized earnings yield",
                                   f"{yield_three:.2%}" if pd.notna(yield_three) else "Unavailable")
            if pd.notna(yield_three):
                three_eps_col.metric("Three-year average diluted EPS",
                                     f"{record['average_eps']:,.2f} {record['currency']}")
                st.caption(f"Share price {record['price']:,.2f} {record['currency']} · {record['price_date']} · {record['eps_source']}")
            else:
                st.caption(record["status"])
        with st.expander("Reported EPS history", expanded=pd.isna(neyield)):
            annual = annual_eps_history.loc[annual_eps_history["ticker"].eq(selected)].sort_values("fiscal_end", ascending=False)
            if not annual.empty:
                st.dataframe(annual[["fiscal_end", "eps", "currency", "source"]], hide_index=True, width="stretch", column_config={
                    "fiscal_end": "Fiscal year ended", "eps": st.column_config.NumberColumn("Reported annual diluted EPS", format="%.2f"),
                    "currency": "Currency",
                })
                st.caption(f"{len(annual)} annual EPS values found in SEC filings.")
            elif selected in trailing_eps_snapshot.index:
                quote = trailing_eps_snapshot.loc[selected]
                st.metric("Reported trailing EPS (TTM)", f"{quote['trailing_eps']:,.2f} {quote['currency']}")
                st.caption(f"Yahoo Finance snapshot · {quote['captured_date']}.")
            else:
                st.caption("No reported annual or trailing EPS was found in the current data.")

        st.subheader("Strengths and weaknesses")
        st.caption(f"Compared with {row['sector']} peers in the dataset, using ratios with at least five reported values.")
        findings = []
        for key in ("gpa", "sta", "roa", "cfo", "liabilities", "normalized_earnings_yield", "Altman_Z"):
            amount = profile_value[key]
            sector_median = medians[key]
            if pd.isna(amount) or pd.isna(sector_median):
                continue
            high = RATIO_DETAILS[key][2]
            peer_values = peers[key].dropna()
            better = peer_values.lt(amount) if high else peer_values.gt(amount)
            percentile = (better.sum() + 0.5 * peer_values.eq(amount).sum()) / len(peer_values)
            format_string = ".2f" if key == "Altman_Z" else ".2%"
            findings.append((percentile, RATIO_DETAILS[key][0], format(amount, format_string), format(sector_median, format_string)))
        strength_col, weakness_col = st.columns(2)
        for panel, label, color, entries in [
            (strength_col, "Strengths", "buy-title", sorted([f for f in findings if f[0] >= .75], reverse=True)),
            (weakness_col, "Weaknesses to investigate", "sell-title", sorted([f for f in findings if f[0] <= .25])),
        ]:
            panel.markdown(f'<h4 class="{color}">{label}</h4>', unsafe_allow_html=True)
            if not entries:
                panel.caption("No available ratio is in this quartile.")
            for _, name, amount, benchmark in entries[:3]:
                panel.markdown(f"**{name}** · {amount} vs. sector median {benchmark}")
        st.markdown("#### Annual statement period ends")
        st.caption("y0 is the latest annual period in the export; y1 and y2 are the two preceding annual periods. Fiscal year-end dates vary by company.")
        period_dates = pd.DataFrame({
            "Period": ["Latest annual period (y0)", "Prior annual period (y1)", "Two years prior (y2)"],
            "Fiscal period end": [row.get("y0_period_end"), row.get("y1_period_end"), row.get("y2_period_end")],
        })
        period_dates["Fiscal period end"] = period_dates["Fiscal period end"].fillna("Not reported by Yahoo")
        st.dataframe(period_dates, width="stretch", hide_index=True)
        with st.expander("Calculation breakdown for this company", expanded=True):
            ratios_view, ranking_view = st.tabs(["Ratios", "BUY / SELL scores"])

            with ratios_view:
                measures = {item["Measure"]: item for item in company_calculation_rows(row)}
                measure = st.selectbox("Ratio to inspect", list(measures), key="company_ratio")
                details = measures[measure]
                recalculated = details["Recalculated"]
                exported = details["Exported value"]
                can_recalculate = recalculated not in ("—", "FX rate not retained")

                def format_ratio(number):
                    return f"{float(number):,.2f}" if measure == "Altman Z" else f"{float(number):.2%}"

                if can_recalculate:
                    result = format_ratio(recalculated)
                elif exported != "—":
                    result = format_ratio(exported)
                else:
                    result = "Unavailable"
                st.markdown(
                    '<div class="calculation-card">'
                    f'<strong>{escape(result)}</strong>'
                    f'<p>{escape(details["Course formula"])}</p>'
                    f'<p class="calculation-inputs">{escape(details["Substitution / inputs"])}</p></div>',
                    unsafe_allow_html=True,
                )
                if can_recalculate and exported != "—" and abs(float(recalculated) - float(exported)) > 0.000001:
                    st.warning(f"The saved value is {format_ratio(exported)}. It differs from the recalculation.")
                elif not can_recalculate and exported != "—":
                    st.caption("Saved value shown. The source does not include every input needed to verify it.")

            with ranking_view:
                if not in_screen:
                    st.caption("This company is outside the current screener filters.")
                else:
                    st.caption("Each score uses 85% core ranks and 15% supplemental ranks; missing supplemental inputs use the core average.")
                    buy_panel, sell_panel = st.columns(2)
                    composites = [
                        (buy_panel, "BUY", "buy-title", "BUY_score_live", buy_inputs, ["GPA", "Book-to-Market", SIGNALS["cfo"].label]),
                        (sell_panel, "SELL risk", "sell-title", "SELL_score_live", sell_inputs, ["STA", "SNOA", "Altman Z risk"]),
                    ]
                    for panel, name, color, score_key, inputs, labels in composites:
                        with panel:
                            score = row[score_key]
                            result = f"{score:.1%}" if pd.notna(score) else "Unavailable"
                            st.markdown(f'<h4 class="{color}">{name} · {result}</h4>', unsafe_allow_html=True)
                            if pd.isna(score):
                                st.caption("At least one input is missing.")
                                continue
                            is_buy = name == "BUY"
                            extras = BUY_EXTRA if is_buy else SELL_EXTRA
                            ranks = composite_components(base, inputs, [True, True, is_buy], extras, is_buy).loc[row.name]
                            weights = [(1-sum(extras.values()))/len(inputs)]*len(inputs) + list(extras.values())
                            contributions = pd.DataFrame({"Measure": labels + [RATIO_DETAILS[k][0] for k in extras], "Peer percentile": ranks.to_numpy(), "Weight": [f"{w:.1%}" for w in weights]})
                            st.dataframe(
                                contributions, hide_index=True, width="stretch",
                                column_config={"Peer percentile": st.column_config.ProgressColumn(
                                    "Peer percentile", format="percent", min_value=0, max_value=1,
                                )},
                            )

        with st.expander("Raw financial inputs"):
            st.caption(f"Statement currency · {row.get('financial_currency') if pd.notna(row.get('financial_currency')) else 'Unknown'}")
            friendly = {
                "cogs": "Cost of goods sold",
                "ebit": "EBIT",
            }
            exported_inputs = []
            for column in row.index:
                if column.endswith("_y0"):
                    name = column.removesuffix("_y0")
                    exported_inputs.append({
                        "Financial input": friendly.get(name, name.replace("_", " ").capitalize()),
                        "Reported value": fmt_input(value(row, column)),
                    })
            st.dataframe(pd.DataFrame(exported_inputs), width="stretch", hide_index=True)

with screener_tab:
    with st.expander("Export screening results"):
        buy_export, sell_export = st.columns(2)
        buy_export.download_button("Download BUY screen", buy_ranked.to_csv(index=False), "alsaidan-buy.csv", "text/csv")
        sell_export.download_button("Download SELL screen", sell_ranked.to_csv(index=False), "alsaidan-sell-risk.csv", "text/csv")

with conclusion_tab:
    st.subheader("Written investment conclusions")
    st.caption("These screen-based conclusions update with the sector, size, and threshold filters. They explain why the highest-ranked candidates merit further review; they are not personalized investment advice.")
    conclusion_buy, conclusion_sell = st.columns(2)

    with conclusion_buy:
        st.markdown('<h3 class="buy-title">BUY case</h3>', unsafe_allow_html=True)
        if buy.empty:
            st.write("No BUY candidate meets the current filters, so there is no qualifying BUY case to summarize.")
        else:
            top_buy = buy.iloc[0]
            peer_buy = base.loc[base[buy_inputs].notna().all(axis=1)]
            buy_percentiles = {
                "GPA": peer_buy["GPA"].rank(pct=True, method="average").get(top_buy.name, np.nan),
                "Book-to-Market": peer_buy["Book_to_Market"].rank(pct=True, method="average").get(top_buy.name, np.nan),
                "cfo": peer_buy["cfo"].rank(pct=True, method="average").get(top_buy.name, np.nan),
            }
            st.markdown(f"**{top_buy['company_name']} ({top_buy['ticker']}) — highest BUY composite under the current filters ({top_buy['BUY_score_live']:.0%}).**")
            st.write(
                f"GPA is {top_buy['GPA']:.3f} ({buy_percentiles['GPA']:.0%} percentile), "
                f"Book-to-Market is {top_buy['Book_to_Market']:.3f} ({buy_percentiles['Book-to-Market']:.0%} percentile), "
                f"and CFO / opening assets is {top_buy['cfo']:.2%} ({buy_percentiles['cfo']:.0%} percentile) among companies with complete BUY inputs in the filtered peer set."
            )
            st.write(
                "**Conclusion:** Together, these results suggest strong gross profitability, relatively high book value compared with market value, and strong operating cash flow relative to opening assets. "
                f"Based on this screen, I would consider {top_buy['ticker']} a candidate for further research as a potential investment. "
                "This ranking does not prove that its shares are undervalued or account for factors outside the measures used."
            )

    with conclusion_sell:
        st.markdown('<h3 class="sell-title">SELL risk case</h3>', unsafe_allow_html=True)
        if sell.empty:
            st.write("No SELL risk candidate meets the current filters, so there is no qualifying SELL case to summarize.")
        else:
            top_sell = sell.iloc[0]
            peer_sell = base.loc[base[sell_inputs].notna().all(axis=1)]
            sell_percentiles = {
                "STA": peer_sell["STA"].rank(pct=True, method="average").get(top_sell.name, np.nan),
                "SNOA": peer_sell["SNOA"].rank(pct=True, method="average").get(top_sell.name, np.nan),
                "Altman Z risk": 1 - peer_sell["Altman_Z"].rank(pct=True, method="average").get(top_sell.name, np.nan),
            }
            flagged_measures = [name for name, flag in [("STA", "STA_flag"), ("SNOA", "SNOA_flag"), ("Altman Z", "Altman_flag")] if bool(top_sell[flag])]
            unflagged_measures = [name for name, flag in [("STA", "STA_flag"), ("SNOA", "SNOA_flag"), ("Altman Z", "Altman_flag")] if not bool(top_sell[flag])]
            st.markdown(f"**{top_sell['company_name']} ({top_sell['ticker']}) — highest SELL risk composite under the current filters ({top_sell['SELL_score_live']:.0%}).**")
            st.write(
                f"STA is {top_sell['STA']:.3f} ({sell_percentiles['STA']:.0%} high-accrual risk percentile), "
                f"SNOA is {top_sell['SNOA']:.3f} ({sell_percentiles['SNOA']:.0%} high-SNOA risk percentile), "
                f"and Altman Z is {top_sell['Altman_Z']:.3f} ({sell_percentiles['Altman Z risk']:.0%} low-Z risk percentile)."
            )
            st.write(
                f"**Conclusion:** {', '.join(flagged_measures)} trigger the selected risk thresholds"
                + (f", while {', '.join(unflagged_measures)} do not." if unflagged_measures else ".")
                + f" The flagged measures point to possible earnings-quality or financial-distress concerns. Based on this screen, I would review {top_sell['ticker']} more closely before making an investment decision. This result does not establish that its shares are overvalued or, by itself, mean that investors should sell them."
            )

with sources_tab:
    method_tab, coverage_tab = st.tabs(["How screening works", "Data coverage"])

with method_tab:
    st.subheader("How a company gets ranked")
    steps = [
        ("Choose a peer group", "Filter by sector, market, or company size. Strategy Lab can also rank within a sector or market."),
        ("Calculate the signals", "Each active signal needs reported inputs. A company with a missing input drops out of that ranking."),
        ("Rank and apply cutoffs", "Convert each signal to a peer percentile, then average the percentiles using your weights."),
    ]
    for column, (title, description) in zip(st.columns(3), steps):
        column.markdown(
            f'<section class="method-step"><h3>{escape(title)}</h3><p>{escape(description)}</p></section>',
            unsafe_allow_html=True,
        )

    st.subheader("Course screens")
    buy_method, sell_method = st.columns(2)
    with buy_method:
        st.markdown('<h4 class="buy-title">BUY</h4>', unsafe_allow_html=True)
        st.markdown("**Gross profitability · Book-to-market · CFO / opening assets**")
        st.caption("85% equally split among core ranks; 5% each for ROA, net margin and asset turnover. Original thresholds remain.")
    with sell_method:
        st.markdown('<h4 class="sell-title">SELL risk</h4>', unsafe_allow_html=True)
        st.markdown("**High accruals · High net operating assets · Low Altman Z**")
        st.caption("85% equally split among core risk ranks; 15% for low current ratio. Original red-flag requirements remain. Missing supplemental values use the core average.")

    st.subheader("Ratio reference")
    ratio = st.selectbox("Choose a ratio", list(RATIO_DETAILS), format_func=lambda key: RATIO_DETAILS[key][0], key="method_ratio")
    st.info(ratio_help(ratio))
    with st.expander("Course calculation details and exclusions"):
        st.markdown(
            "**CFO / opening assets** divides annual operating cash flow by total assets at the previous fiscal year-end. "
            "The ratio requires consecutive annual periods and a positive opening asset balance."
        )
        st.markdown(
            "**SNOA** uses operating assets equal to assets less cash. Operating liabilities subtract short- and long-term debt, "
            "consolidated equity from assets. Consolidated equity comes from assets less reported liabilities or the complete reported equity components. Conflicting inputs remain blank."
        )
        st.markdown(
            "**Altman Z** uses the course equation `0.012X₁ + 0.014X₂ + 0.033X₃ + 0.006X₄ + 0.999X₅`. "
            "The inputs are working capital/assets, retained earnings/assets, EBIT/assets, market equity/total liabilities, "
            "and sales/assets. The course distress threshold is **1.81**."
        )
        excluded = ", ".join(FINANCIAL_EXCLUDED_PRESENT)
        st.markdown(
            "**Universe exclusions** include the course’s pitch company (WDC) and financial businesses classified "
            f"outside Financial Services ({excluded or 'none in this snapshot'})."
        )
        st.caption(
            f"{RATIO_GAP_EXCLUSION_COUNT:,} additional companies are excluded because at least one "
            "of the six screening ratios lacks verified inputs."
        )

with coverage_tab:
    st.subheader("What the data supports")
    coverage_measures = {
        "Gross profitability": recommendation_universe["GPA"],
        "Book-to-market": recommendation_universe["Book_to_Market"],
        SIGNALS["cfo"].label: recommendation_universe["cfo"],
        "Scaled total accruals": recommendation_universe["STA"],
        "Scaled net operating assets": recommendation_universe["SNOA"],
        "Altman Z": recommendation_universe["Altman_Z"],
        "Liabilities / assets": universe_signals["liabilities"],
        **{RATIO_DETAILS[k][0]: universe_signals[k] for k in ("roa", "net_margin", "asset_turnover", "current_ratio")},
        "Reported annual or trailing EPS": recommendation_universe["ticker"].where(
            recommendation_universe["ticker"].isin(latest_reported_eps.index.union(trailing_eps_snapshot.index))
        ),
        "Five annual EPS observations": recommendation_universe["ticker"].where(
            recommendation_universe["ticker"].map(reported_eps_counts).ge(5)
        ),
        "Five-year earnings yield": universe_signals["normalized_earnings_yield"],
    }
    coverage = pd.DataFrame([
        {"Signal": label, "Companies": int(series.notna().sum())}
        for label, series in coverage_measures.items()
    ]).sort_values("Companies", ascending=False)
    if len(recommendation_universe):
        coverage["Coverage"] = coverage["Companies"] / len(recommendation_universe)
        coverage["Label"] = coverage.apply(lambda row: f"{row['Companies']:,} ({row['Coverage']:.0%})", axis=1)
        cover_chart = px.bar(
            coverage, x="Coverage", y="Signal", orientation="h", text="Label",
            color_discrete_sequence=["#a9472b"], hover_data={"Label": False, "Companies": True, "Coverage": ":.1%"},
        )
        cover_chart.update_traces(textposition="outside", cliponaxis=False)
        cover_chart.update_yaxes(autorange="reversed", title=None, automargin=True)
        cover_chart.update_xaxes(tickformat=".0%", range=[0, 1.25], title="Share of eligible companies", gridcolor="#ebe5da")
        cover_chart.update_layout(height=330, margin=dict(l=10, r=18, t=10, b=36),
                                  paper_bgcolor="#fffefa", plot_bgcolor="#fffefa", font_color="#292622")
        st.plotly_chart(cover_chart, width="stretch", config={"displayModeBar": False})
    st.caption(f"Availability across {len(recommendation_universe):,} eligible companies. Missing values remain blank.")
    with st.expander("Fiscal-period coverage"):
        period_fields = {
            "Latest fiscal year (y0)": "y0_period_end",
            "Prior fiscal year (y1)": "y1_period_end",
            "Two fiscal years prior (y2)": "y2_period_end",
        }
        period_counts = [
            {"Fiscal period": label, "Companies with a date": int(recommendation_universe[column].notna().sum())}
            for label, column in period_fields.items() if column in recommendation_universe
        ]
        st.dataframe(pd.DataFrame(period_counts), hide_index=True, width="stretch")
        st.caption("Fiscal dates are the annual period ends reported by Yahoo Finance. Companies can have different year-end dates.")
    with st.expander("Sources and data limits"):
        st.markdown(
            "**Five-year earnings yield.** Five consecutive diluted annual EPS observations divided by the latest verified Yahoo Finance share price in the same currency. "
            "Filing values are adjusted for intervening splits. Statement figures with an unverified split basis are left out of the yield. "
            "Sector medians use covered companies. [SEC EDGAR](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data)"
        )
        st.markdown(
            "**Reported EPS.** Annual figures show fiscal dates, reporting currency, and source. "
            "Where annual filings are unavailable, the app can show Yahoo Finance’s reported trailing-twelve-month EPS separately."
        )
        st.markdown(
            "**Company geography.** Sector Explorer uses the reported country or headquarters and weights results by USD market cap. "
            "Unmatched companies are grouped as Unknown. "
            "[Nasdaq Stock Screener](https://www.nasdaq.com/market-activity/stocks/screener) · "
            "[TMX issuer directory](https://www.tsx.com/en/listings/current-market-statistics)"
        )
        st.markdown(
            "**Sector ETFs.** Adjusted daily closes are from Yahoo Finance. The funds track different U.S. sector indexes. "
            "[State Street sector ETFs](https://www.ssga.com/us/en/individual/capabilities/equities/sector-investing/select-sector-etfs) · "
            "[Vanguard sector ETFs](https://investor.vanguard.com/investment-products/list/etfs?assetclass=sector_specialty&filters=open&managementstyle=index)"
        )
        st.caption("Book-to-market and Altman X4 use market capitalization in the statement currency. Non-USD conversions use dated central bank rates or historical market quotes. Ratios requiring an unavailable rate remain blank.")
