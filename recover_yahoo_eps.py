"""Recover missing annual diluted EPS from Yahoo Finance's public statements."""
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
from time import sleep
from urllib.parse import quote

from lxml import html
import pandas as pd
import requests
import os

ROOT = Path.cwd()
BASE = ROOT / "annual_eps_history.csv"
ANNUAL = pd.read_csv(BASE, keep_default_na=False)
UNIVERSE = pd.read_csv(ROOT / "US Expansion/universe.csv")
PERIODS = pd.read_csv(ROOT / "US Expansion/period_dates.csv")
COMPANIES = UNIVERSE.merge(PERIODS[["ticker", "y0_period_end"]], on="ticker", validate="one_to_one")
DATES = {
    ticker: pd.to_datetime(group.fiscal_end).tolist()
    for ticker, group in ANNUAL.groupby("ticker")
}
GAPS = {}
for filename, years in (("earnings_yield_snapshot.csv", 5), ("three_year_earnings_yield_snapshot.csv", 3)):
    snapshot = pd.read_csv(ROOT / filename)
    GAPS[years] = set(snapshot.loc[snapshot.status.isin([
        f"Fewer than {years} consecutive annual diluted EPS values", "Latest fiscal-year EPS missing"
    ]), "ticker"])


def collect(company):
    ticker = company.ticker
    url = f"https://finance.yahoo.com/quote/{quote(ticker, safe='')}/financials/"
    existing = DATES.get(ticker, [])
    try:
        for attempt in range(2):
            response = requests.get(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "en-US", "Accept-Encoding": "gzip, deflate"}, timeout=10)
            if response.status_code not in (429, 502, 503, 504):
                break
            sleep(1 + attempt)
        response.raise_for_status()
        document = html.parse(StringIO(response.text))
        currency = document.xpath('//span[starts-with(normalize-space(.),"Currency in ")]/text()')
        if len(currency) != 1 or currency[0].strip().split()[-1] != company.financial_currency:
            return ticker, [], "statement currency unavailable or different"
        tables = document.xpath('//table[.//span[@title="Diluted EPS"]]')
        if len(tables) != 1 or not document.xpath('//*[@id="tab-annual" and @aria-selected="true"]'):
            return ticker, [], "annual diluted EPS unavailable"
        table = tables[0]
        periods = {node.get("data-testid-header"): pd.to_datetime(node.text_content().strip(), format="%m/%d/%Y", errors="coerce")
                   for node in table.xpath('.//th[@data-testid-header]')}
        rows = table.xpath('.//tr[.//span[@title="Diluted EPS"]]')
        if len(rows) != 1:
            return ticker, [], "annual diluted EPS ambiguous"
        additions = []
        for cell in rows[0].xpath('./td[@data-testid-cell]'):
            end = periods.get(cell.get("data-testid-cell"), pd.NaT)
            value = pd.to_numeric(cell.text_content().strip().replace(",", "").replace("−", "-"), errors="coerce")
            if pd.isna(end) or pd.isna(value) or not float("-inf") < value < float("inf"):
                continue
            if any(abs((end - date).days) <= 7 for date in existing):
                continue
            additions.append({"ticker": ticker, "fiscal_end": end.date().isoformat(), "filed": "",
                              "eps": float(value), "currency": company.financial_currency, "source": url})
            existing = [*existing, end]
        return ticker, additions, "recovered" if additions else "no additional annual values"
    except (requests.RequestException, ValueError) as error:
        return ticker, [], str(getattr(getattr(error, "response", None), "status_code", type(error).__name__))


def main():
    work = [company for company in COMPANIES.itertuples(index=False)
            if len(DATES.get(company.ticker, [])) < 5 or any(company.ticker in group for group in GAPS.values())]
    retry_path = os.getenv("YAHOO_RECOVERY_RETRY_WORKLIST")
    if retry_path:
        retry = set(Path(retry_path).read_text().splitlines())
        work = [company for company in work if company.ticker in retry]
    print(f"Checking {len(work)} Yahoo Finance annual statements", flush=True)
    all_additions, checked = [], []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for ticker, additions, status in pool.map(collect, work):
            checked.append({"ticker": ticker, "annual_eps_recovered": len(additions), "source_status": status})
            all_additions.extend(additions)
            if len(checked) % 40 == 0:
                recovered = sum(item["annual_eps_recovered"] > 0 for item in checked)
                print(f"{len(checked)}/{len(work)} checked. {len(all_additions)} annual EPS values for {recovered} companies.", flush=True)
    pd.DataFrame(checked).to_csv("yahoo_eps_recovery_audit.csv", index=False)
    if all_additions:
        combined = pd.concat([ANNUAL, pd.DataFrame(all_additions)], ignore_index=True)
        assert not combined.duplicated(["ticker", "fiscal_end"]).any()
        assert combined.eps.map(lambda value: float("-inf") < value < float("inf")).all()
        combined.sort_values(["ticker", "fiscal_end"]).to_csv(BASE, index=False)
    recovered = sum(item["annual_eps_recovered"] > 0 for item in checked)
    summary = f"Checked {len(checked)} companies. Recovered {len(all_additions)} annual EPS values for {recovered} companies."
    print(summary, flush=True)
    Path("yahoo_eps_recovery_summary.txt").write_text(summary + "\n")


if __name__ == "__main__":
    main()
