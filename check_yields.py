from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yfinance as yf

from advanced_research import CROSS_LISTED_PRICE_SYMBOLS, calculate_earnings_yield

changed = pd.read_csv("yahoo_eps_recovery_audit.csv")
changed = set(changed.loc[changed.annual_eps_recovered.gt(0), "ticker"])
annual = pd.read_csv("annual_eps_history.csv").rename(columns={"fiscal_end": "end", "eps": "val"})
annual.end = pd.to_datetime(annual.end)
groups = dict(tuple(annual.sort_values("end").groupby("ticker")))
u = pd.read_csv("US Expansion/universe.csv").merge(
    pd.read_csv("US Expansion/period_dates.csv")[["ticker", "y0_period_end"]], on="ticker"
).merge(pd.read_csv("issuer_countries.csv")[["ticker", "country"]], how="left", on="ticker")
paths = {3: "three_year_earnings_yield_snapshot.csv", 5: "earnings_yield_snapshot.csv"}
base = {years: pd.read_csv(path).set_index("ticker") for years, path in paths.items()}
now = pd.Timestamp.now(tz="America/New_York")
cutoff = (now - pd.Timedelta(days=int(now.hour < 16))).date()


def fetch(company):
    ticker = company.ticker
    earnings = groups[ticker]
    price_symbol, expected_currency = CROSS_LISTED_PRICE_SYMBOLS.get(ticker, (ticker, company.currency))
    result = {}
    for years, current in base.items():
        if ticker in current.index and current.at[ticker, "status"] == "Available":
            continue
        detail = calculate_earnings_yield(earnings, pd.DataFrame(), None, company.y0_period_end, years=years)
        result[years] = detail
    eligible = [years for years, detail in result.items() if detail["status"] == "Closing price or split history unavailable"]
    if not eligible:
        return ticker, result
    history, currency = pd.DataFrame(), None
    listed_basis = (company.country in ("United States", "Canada") or ticker.endswith(".TO") or ticker == "CNI")
    if listed_basis:
        try:
            quote = yf.Ticker(price_symbol)
            history = quote.history(period="10y", auto_adjust=False, actions=True, timeout=8)
            currency = quote.history_metadata.get("currency") if not history.empty else None
        except Exception:
            pass
    for years in eligible:
        if not listed_basis:
            result[years]["status"] = "EPS per listed share could not be verified"
        elif not earnings.tail(years).currency.eq(expected_currency).all() or (currency and currency != expected_currency):
            result[years]["status"] = "EPS and quote currencies could not be matched"
        else:
            result[years] = calculate_earnings_yield(earnings, history, currency, company.y0_period_end, cutoff, years=years)
            result[years]["price_symbol"] = price_symbol
    return ticker, result


def main():
    work = list(u.loc[u.ticker.isin(changed)].itertuples(index=False))
    added = {years: 0 for years in paths}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index, (ticker, changes) in enumerate(pool.map(fetch, work), 1):
            for years, item in changes.items():
                base[years].loc[ticker] = pd.Series(item)
                added[years] += item["status"] == "Available"
            if index % 50 == 0:
                print(f"{index}/{len(work)} reviewed. New yields {added}.", flush=True)
    for years, path in paths.items():
        data = base[years]
        good = data.status.eq("Available")
        assert data.index.is_unique
        assert np.allclose(data.loc[good, "average_eps"] / data.loc[good, "price"], data.loc[good, "normalized_earnings_yield"])
        assert data.loc[~good, "normalized_earnings_yield"].isna().all()
        data.to_csv(path)
    print(f"Recovered verified yields: {added}", flush=True)


if __name__ == "__main__":
    main()
