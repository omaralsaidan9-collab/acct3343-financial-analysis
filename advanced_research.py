"""Supplemental research inputs and local watchlist storage."""

from contextlib import closing
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf


ROOT = Path(__file__).resolve().parent
SEC_HEADERS = {"User-Agent": "Alsaidan Research academic equity screener"}
SNAPSHOT = ROOT / "earnings_yield_snapshot.csv"
THREE_YEAR_SNAPSHOT = ROOT / "three_year_earnings_yield_snapshot.csv"
THREE_YEAR_FIELDS = [
    "average_eps", "price", "price_date", "currency", "fiscal_years",
    "status", "normalized_earnings_yield", "eps_source", "last_fiscal_end",
]
FIVE_YEAR_FIELDS = [*THREE_YEAR_FIELDS, "price_symbol"]
CROSS_LISTED_PRICE_SYMBOLS = {"CNI": ("CNR.TO", "CAD")}
WATCHLIST = ROOT / "watchlist.sqlite3"
ANNUAL_EPS = ROOT / "annual_eps_history.csv"
TRAILING_EPS = ROOT / "trailing_eps_snapshot.csv"

PRESETS = {
    "Quality": {"gpa": 25, "roa": 25, "cfo": 25, "sta": 25},
    "Value": {"normalized_earnings_yield": 70, "book_to_market": 30},
    "Quantitative Value (QV)": {"normalized_earnings_yield": 50, "gpa": 25, "sta": 25},
    "Momentum": {"momentum": 100},
    "Low Risk": {"volatility": 65, "liabilities": 35},
    "Insider Buying": {"insider_purchase_yield": 100},
}

EXTRA_METRICS = {
    "normalized_earnings_yield": ("Five-year normalized earnings yield", "Mean of five annual diluted EPS values ÷ latest verified share price. Higher means more historical earnings per dollar of price.", True),
    "book_to_market": ("Book-to-market", "Common equity ÷ market capitalization in the same currency. Higher means more book equity per dollar of price.", True),
    "momentum": ("12–1 month momentum", "Adjusted return from 12 months ago to one month ago. Higher means stronger prior performance.", True),
    "volatility": ("Annualized volatility", "Standard deviation of daily adjusted returns over the last year × √252. Lower means smaller historical price swings.", False),
    "insider_purchase_yield": ("Reported insider purchase yield", "Disclosed open-market purchase value over 90 days ÷ USD market cap. Higher indicates more reported buying relative to size.", True),
}

def load_earnings_snapshot():
    if SNAPSHOT.is_file():
        data = pd.read_csv(SNAPSHOT).set_index("ticker")
        if "currency" not in data:
            data["currency"] = "USD"
        return data.reindex(columns=FIVE_YEAR_FIELDS)
    return pd.DataFrame(columns=FIVE_YEAR_FIELDS)


def load_three_year_earnings_snapshot(file_stamp=None):
    if THREE_YEAR_SNAPSHOT.is_file():
        return pd.read_csv(THREE_YEAR_SNAPSHOT).set_index("ticker")
    return pd.DataFrame(columns=THREE_YEAR_FIELDS)


def load_reported_eps():
    columns = ["ticker", "fiscal_end", "filed", "eps", "currency", "source"]
    annual = pd.read_csv(ANNUAL_EPS, usecols=columns) if ANNUAL_EPS.is_file() else pd.DataFrame(columns=columns)
    fields = ["ticker", "trailing_eps", "currency", "captured_date", "source"]
    trailing = pd.read_csv(TRAILING_EPS, usecols=fields) if TRAILING_EPS.is_file() else pd.DataFrame(columns=fields)
    return annual, trailing.set_index("ticker")


def sec_annual_eps(cik, currency="USD"):
    response = requests.get(
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json",
        headers=SEC_HEADERS, timeout=10,
    )
    response.raise_for_status()
    facts = response.json().get("facts", {})
    entries = []
    for concept in (facts.get("us-gaap", {}).get("EarningsPerShareDiluted", {}),
                    facts.get("us-gaap", {}).get("EarningsPerShareBasicAndDiluted", {}),
                    facts.get("ifrs-full", {}).get("DilutedEarningsLossPerShare", {})):
        entries.extend(concept.get("units", {}).get(f"{currency}/shares", []))
    return annual_eps_rows(entries)


def annual_eps_rows(entries):
    data = pd.DataFrame(entries)
    fields = {"start", "end", "filed", "val", "form"}
    if not fields.issubset(data):
        return pd.DataFrame(columns=["end", "filed", "val"])
    data = data.loc[data["form"].isin(["10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"])].copy()
    for key in ("start", "end", "filed"):
        data[key] = pd.to_datetime(data[key], errors="coerce")
    data = data.dropna(subset=["start", "end", "filed", "val"])
    data = data.loc[(data.end - data.start).dt.days.between(349, 379)]
    current_date = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    data = data.loc[data["filed"].le(current_date)]
    return data.sort_values(["end", "filed"]).drop_duplicates("end", keep="last").tail(5)


def calculate_earnings_yield(earnings, history, quote_currency, latest_expected=None, cutoff=None, *, years=5):
    """Compare consecutive annual diluted EPS with a currency-matched share price."""
    fields = ["end", "filed", "val", "currency", "source"]
    earnings = earnings.reindex(columns=fields).copy()
    for field in ("end", "filed"):
        earnings[field] = pd.to_datetime(earnings[field], errors="coerce")
    earnings["val"] = pd.to_numeric(earnings["val"], errors="coerce")
    earnings = (earnings.loc[np.isfinite(earnings["val"])]
                .dropna(subset=["end", "currency", "source"])
                .sort_values(["end", "filed"]).drop_duplicates("end", keep="last").tail(years))
    result = dict.fromkeys(THREE_YEAR_FIELDS)
    result["fiscal_years"] = len(earnings)
    if not earnings.empty:
        result["last_fiscal_end"] = earnings.end.iloc[-1].date().isoformat()
        result["eps_source"] = ", ".join(sorted(set(earnings.source)))
    if not history.empty:
        history = history.copy()
        history.index = pd.DatetimeIndex(history.index).tz_localize(None).normalize()
        history = history.sort_index()
    price_date = None
    if "Close" in history and not history.empty:
        prices = pd.to_numeric(history["Close"], errors="coerce")
        if cutoff is not None:
            prices = prices.loc[:pd.Timestamp(cutoff)]
        prices = prices[np.isfinite(prices) & prices.gt(0)]
        if not prices.empty:
            price_date = prices.index[-1]
            result.update(price=float(prices.iloc[-1]), price_date=price_date.date().isoformat(), currency=quote_currency)
    result["status"] = f"Fewer than {years} consecutive annual diluted EPS values"
    if len(earnings) != years or not earnings.end.diff().dropna().dt.days.between(350, 380).all():
        return result
    # The universe stores month-end dates for some last-weekday fiscal years.
    if pd.notna(latest_expected) and earnings.end.iloc[-1] < pd.Timestamp(latest_expected) - pd.Timedelta(days=7):
        result["status"] = "Latest fiscal-year EPS missing"
        return result
    if price_date is None or "Stock Splits" not in history:
        result["status"] = "Closing price or split history unavailable"
        return result
    if not quote_currency or not earnings.currency.eq(quote_currency).all():
        result["status"] = "EPS and quote currencies could not be matched"
        return result
    if cutoff is not None and pd.Timestamp(cutoff) - price_date > pd.Timedelta(days=7):
        result["status"] = "Recent closing price unavailable"
        return result
    starts = earnings.filed.fillna(earnings.end)
    if history.index.min() > starts.min() or starts.max() > price_date:
        result["status"] = "Price and split history does not cover EPS dates"
        return result
    splits = history["Stock Splits"]
    splits = splits[splits.gt(0) & splits.ne(1)]
    if (splits.index > price_date).any():
        result["status"] = "Waiting for a completed close after the latest split"
        return result
    adjusted = []
    for item in earnings.itertuples():
        if pd.isna(item.filed):
            if (splits.index >= item.end).any():
                result["status"] = "Split basis of statement EPS could not be verified"
                return result
            adjusted.append(item.val)
        else:
            if item.filed in splits.index:
                result["status"] = "Split and EPS filing share a date; basis unclear"
                return result
            adjusted.append(item.val / splits.loc[splits.index > item.filed].prod())
    average = float(np.mean(adjusted))
    result.update(average_eps=average, status="Available", normalized_earnings_yield=average / result["price"])
    return result


def calculate_three_year_yield(earnings, history, quote_currency, latest_expected=None, cutoff=None):
    return calculate_earnings_yield(earnings, history, quote_currency, latest_expected, cutoff, years=3)


def quote_earnings_yield(ticker, cik, currency, latest_expected=None):
    annual, _ = load_reported_eps()
    earnings = annual.loc[annual["ticker"].eq(ticker)].rename(columns={"fiscal_end": "end", "eps": "val"})
    price_symbol, price_currency = CROSS_LISTED_PRICE_SYMBOLS.get(ticker, (ticker, currency))
    listed_share_basis_verified = earnings["source"].str.contains("per ADS", case=False, na=False).any()
    if cik and price_currency and not listed_share_basis_verified:
        try:
            filings = sec_annual_eps(cik, price_currency)
            if not filings.empty:
                filings = filings.assign(currency=price_currency, source="SEC annual filing")
                earnings = pd.concat([earnings, filings], ignore_index=True)
        except (requests.RequestException, ValueError, KeyError):
            pass
    earnings["end"] = pd.to_datetime(earnings["end"], errors="coerce")
    if earnings["end"].nunique() < 5:
        return calculate_earnings_yield(earnings, pd.DataFrame(), None, latest_expected)
    try:
        quote = yf.Ticker(price_symbol)
        history = quote.history(period="10y", auto_adjust=False, actions=True, timeout=10)
        price_currency = quote.history_metadata.get("currency") if not history.empty else None
        now = pd.Timestamp.now(tz="America/New_York")
        # Yahoo's daily bar includes the latest regular-session price.
        result = calculate_earnings_yield(earnings, history, price_currency, latest_expected, now.date())
        result["price_symbol"] = price_symbol
        return result
    except Exception:
        result = calculate_earnings_yield(earnings, pd.DataFrame(), None, latest_expected)
        if result["fiscal_years"] >= 5:
            result["status"] = "Current share price or split history unavailable"
        return result


def price_signals(tickers):
    try:
        data = yf.download(list(tickers), period="2y", interval="1d", auto_adjust=True, progress=False, timeout=8, threads=4)
        closes = data["Close"].sort_index()
    except Exception:
        return pd.DataFrame(index=tickers)
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(tickers[0])
    now = pd.Timestamp.now(tz="America/New_York")
    cutoff = now.date() if now.hour >= 16 else (now - pd.Timedelta(days=1)).date()
    closes = closes.loc[closes.index.date <= cutoff]
    rows = {}
    for ticker in tickers:
        if ticker not in closes:
            continue
        series = closes[ticker].where(closes[ticker].gt(0)).dropna()
        if len(series) < 2:
            continue
        end = series.index[-1]
        anchor = series.loc[:end - pd.DateOffset(years=1)]
        recent = series.loc[:end - pd.DateOffset(months=1)]
        daily = series.loc[end - pd.DateOffset(years=1):].pct_change().dropna()
        rows[ticker] = {
            "momentum": recent.iloc[-1] / anchor.iloc[-1] - 1 if len(anchor) and len(recent) else np.nan,
            "volatility": daily.std() * np.sqrt(252) if len(daily) >= 200 else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def insider_purchase_yield(ticker, market_cap):
    if not np.isfinite(market_cap) or market_cap <= 0:
        return np.nan
    try:
        data = yf.Ticker(ticker).get_insider_transactions()
        dates = pd.to_datetime(data["Start Date"], errors="coerce")
        today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
        cutoff = today - pd.Timedelta(days=90)
        purchases = data.loc[dates.between(cutoff, today) & data["Text"].str.match(r"^Purchase at price ", case=False, na=False)]
        values = pd.to_numeric(purchases["Value"], errors="coerce").dropna()
        return values[values.gt(0)].sum() / market_cap if values.gt(0).any() else np.nan
    except Exception:
        return np.nan


def saved_tickers():
    if not WATCHLIST.is_file():
        return []
    with closing(sqlite3.connect(WATCHLIST)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS watchlist (ticker TEXT PRIMARY KEY)")
        return [ticker for (ticker,) in db.execute("SELECT ticker FROM watchlist ORDER BY ticker")]


def update_watchlist(ticker, save):
    with closing(sqlite3.connect(WATCHLIST)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS watchlist (ticker TEXT PRIMARY KEY)")
        if save:
            db.execute("INSERT OR IGNORE INTO watchlist VALUES (?)", (ticker,))
        else:
            db.execute("DELETE FROM watchlist WHERE ticker = ?", (ticker,))
