"""Refresh the three-year valuation snapshot from public filings and market data."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Lock
import time

import pandas as pd
import requests
import yfinance as yf

from advanced_research import (
    ANNUAL_EPS, ROOT, SEC_HEADERS, THREE_YEAR_FIELDS, THREE_YEAR_SNAPSHOT,
    annual_eps_rows, calculate_three_year_yield,
)

SEC_CONCEPTS = (
    ("us-gaap", "EarningsPerShareDiluted"),
    ("us-gaap", "EarningsPerShareBasicAndDiluted"),
    ("ifrs-full", "DilutedEarningsLossPerShare"),
)
SEC_LOCK = Lock()
next_request = 0.0


def sec_eps(cik, currencies):
    global next_request
    with SEC_LOCK:
        wait = max(0, next_request - time.monotonic())
        time.sleep(wait)
        next_request = time.monotonic() + 0.2
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"
    response = requests.get(url, headers=SEC_HEADERS, timeout=10)
    response.raise_for_status()
    facts = response.json()["facts"]
    for currency in currencies:
        entries = []
        for taxonomy, concept in SEC_CONCEPTS:
            units = facts.get(taxonomy, {}).get(concept, {}).get("units", {})
            entries.extend(units.get(f"{currency}/shares", []))
        annual = annual_eps_rows(entries)
        if len(annual) >= 3:
            return annual.assign(currency=currency, source="SEC annual filing")
    return pd.DataFrame()


def yahoo_eps(quote):
    info = quote.get_info()
    currency = info.get("financialCurrency")
    statement = quote.get_income_stmt(freq="yearly")
    if not currency or "Diluted EPS" not in statement.index:
        return pd.DataFrame()
    values = statement.loc["Diluted EPS"].dropna()
    return pd.DataFrame({
        "end": values.index, "val": values.to_numpy(), "currency": currency,
        "source": "Yahoo Finance annual income statement",
    })


def collect_stock(row, annual, mapping, cutoff):
    ticker = row.ticker
    quote = yf.Ticker(ticker)
    earnings = annual.get(ticker, pd.DataFrame())
    errors = []
    latest_expected = row.y0_period_end - pd.Timedelta(days=7)
    dates = pd.to_datetime(earnings.get("end", pd.Series(dtype="datetime64[ns]"))).dropna().drop_duplicates().sort_values().tail(3)
    if len(dates) < 3 or dates.iloc[-1] < latest_expected or not dates.diff().dropna().dt.days.between(350, 380).all():
        if ticker in mapping:
            try:
                filed = sec_eps(mapping[ticker], [row.currency, row.financial_currency])
                if not filed.empty:
                    earnings = filed
            except (requests.RequestException, ValueError, KeyError):
                errors.append("SEC EPS request failed")
    try:
        dates = pd.to_datetime(earnings.get("end", pd.Series(dtype="datetime64[ns]"))).dropna().drop_duplicates().sort_values().tail(3)
        if len(dates) < 3 or dates.iloc[-1] < latest_expected or not dates.diff().dropna().dt.days.between(350, 380).all():
            alternative = yahoo_eps(quote)
            if len(alternative) >= 3:
                earnings = alternative
    except Exception:
        errors.append("Yahoo annual EPS request failed")
    try:
        history = quote.history(period="5y", auto_adjust=False, actions=True, timeout=12)
        currency = quote.history_metadata.get("currency") if not history.empty else None
    except Exception:
        history, currency = pd.DataFrame(), None
        errors.append("Yahoo price request failed")
    result = calculate_three_year_yield(earnings, history, currency, row.y0_period_end, cutoff)
    if result["status"] != "Available" and errors:
        result["status"] += " (" + "; ".join(errors) + ")"
    return {"ticker": ticker, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tickers", nargs="*")
    parser.add_argument("--retry-missing", action="store_true", help="Recheck listings without a verified yield")
    args = parser.parse_args()
    folder = ROOT / "US Expansion"
    universe = pd.read_csv(folder / "universe.csv")
    dates = pd.read_csv(folder / "period_dates.csv", parse_dates=["y0_period_end"])
    universe = universe.merge(dates[["ticker", "y0_period_end"]], on="ticker", validate="one_to_one")
    source = pd.read_csv(ANNUAL_EPS).rename(columns={"fiscal_end": "end", "eps": "val"})
    annual = dict(tuple(source.groupby("ticker")))
    mapping = json.loads((ROOT / "sec_issuer_ids.json").read_text())
    now = pd.Timestamp.now(tz="America/New_York")
    cutoff = (now if now.hour >= 16 else now - pd.Timedelta(days=1)).date()
    base = pd.read_csv(THREE_YEAR_SNAPSHOT).set_index("ticker").to_dict("index") if THREE_YEAR_SNAPSHOT.exists() else {}
    symbols = set(args.tickers)
    selected = universe.loc[universe.ticker.isin(symbols)] if symbols else universe
    if symbols != set(selected.ticker) and symbols:
        raise ValueError("One or more requested tickers are outside the universe")
    if args.retry_missing:
        verified = [
            ticker for ticker, record in base.items()
            if record["status"] == "Available"
            and pd.Timestamp(cutoff) - pd.Timestamp(record["price_date"]) <= pd.Timedelta(days=7)
        ]
        selected = selected.loc[~selected.ticker.isin(verified)]
        selected = selected.assign(
            eps_count=selected.ticker.map(source.groupby("ticker")["end"].nunique()).fillna(0),
        ).sort_values(["eps_count", "market_cap_usd"], ascending=False)
    state = dict(base)
    tmp = THREE_YEAR_SNAPSHOT.with_suffix(".tmp")

    def save():
        data = pd.DataFrame.from_dict(state, orient="index", columns=THREE_YEAR_FIELDS)
        data.sort_index().to_csv(tmp, index_label="ticker")
        tmp.replace(THREE_YEAR_SNAPSHOT)

    def collect(row):
        return collect_stock(row, annual, mapping, cutoff)

    counts = Counter()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index, result in enumerate(pool.map(collect, selected.itertuples(index=False)), 1):
            ticker = result.pop("ticker")
            counts[result["status"]] += 1
            previous = state.get(ticker, {})
            if (result["status"] == "Available" or previous.get("status") != "Available"
                    or pd.Timestamp(cutoff) - pd.Timestamp(previous["price_date"]) > pd.Timedelta(days=7)):
                state[ticker] = result
            if index % 25 == 0:
                save()
                print(f"{index}/{len(selected)} checked, {counts['Available']} available", flush=True)
    save()
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
