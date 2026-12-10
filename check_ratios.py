"""Find missing course inputs using period-matched Yahoo Finance statements."""
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import pandas as pd
import yfinance as yf

from course_signals import SCREENING_RATIO_COLUMNS, apply_filing_ratio_inputs, apply_verified_ratio_inputs, recalculate_course_ratios

u = pd.read_csv("US Expansion/universe.csv").merge(
    pd.read_csv("US Expansion/period_dates.csv", parse_dates=[f"y{i}_period_end" for i in range(3)]),
    on="ticker", validate="one_to_one"
)
path = "filing_ratio_inputs.csv"
original = pd.read_csv(path, dtype={"cik": str, "accession": str})
existing = set(zip(original.ticker, original.field))
fx = pd.read_csv("ratio_fx_reference.csv").set_index(["capture_date", "currency"])
anchored = apply_verified_ratio_inputs(u, pd.read_csv("ratio_recovered_inputs.csv").set_index("ticker"))
base = apply_filing_ratio_inputs(anchored, original)
original_anchors = anchored.set_index("ticker")
ratios = recalculate_course_ratios(base, fx).set_index("ticker")

BALANCE = {
    "total_assets": "TotalAssets", "total_liabilities": "TotalLiabilitiesNetMinorityInterest",
    "common_equity": "CommonStockEquity", "current_assets": "CurrentAssets",
    "current_liabilities": "CurrentLiabilities", "cash": "CashAndCashEquivalents",
    "short_term_debt": "CurrentDebtAndCapitalLeaseObligation",
    "long_term_debt": "LongTermDebtAndCapitalLeaseObligation",
    "reported_total_debt": "TotalDebt", "retained_earnings": "RetainedEarnings",
}
INCOME = {"revenue": "TotalRevenue", "cogs": "CostOfRevenue", "net_income": "NetIncome", "ebit": "EBIT"}
FLOW = {
    "operating_cash_flow": "OperatingCashFlow", "net_common_stock_issuance": "NetCommonStockIssuance",
    "common_stock_issuance": "CommonStockIssuance", "stock_repurchase": "CommonStockPayments",
}
STATEMENTS = [
    ("balance-sheet", "get_balance_sheet", BALANCE, ["total_assets", "total_liabilities", "common_equity"], (0, 1, 2)),
    ("financials", "get_income_stmt", INCOME, ["revenue", "net_income", "ebit"], (0, 1)),
    ("cash-flow", "get_cashflow", FLOW, ["operating_cash_flow", "net_common_stock_issuance"], (0,)),
]


def exact_equal(left, right):
    return left is not None and pd.notna(right) and math.isclose(left, right, rel_tol=1e-6, abs_tol=1)


def field_value(series, key):
    value = series.get(key)
    return float(value) if value is not None and pd.notna(value) and math.isfinite(value) else None


def infer(series, target, label):
    value = field_value(series, label)
    if value is not None:
        return (abs(value) if target == "stock_repurchase" else value), label
    identity = {
        "cash": ("CashCashEquivalentsAndShortTermInvestments", "OtherShortTermInvestments"),
        "long_term_debt": ("TotalDebt", "CurrentDebtAndCapitalLeaseObligation"),
        "short_term_debt": ("TotalDebt", "LongTermDebtAndCapitalLeaseObligation"),
    }.get(target)
    if identity:
        total, component = (field_value(series, key) for key in identity)
        if total is not None and component is not None and total >= component >= 0:
            return total - component, " - ".join(identity)
    if target == "cogs":
        total, gross = (field_value(series, key) for key in ("TotalRevenue", "GrossProfit"))
        if total is not None and gross is not None and total >= gross:
            return total - gross, "TotalRevenue - GrossProfit"
    return None, label


def collect(row):
    ticker = row.ticker
    if not isinstance(row.financial_currency, str):
        return ticker, [], []
    record = row._asdict()
    quote = yf.Ticker(ticker)
    additions, failures = [], []
    for page, method, targets, anchors, years in STATEMENTS:
        candidates = {year: [key for key in targets if f"{key}_y{year}" in anchored.columns
                       and pd.isna(record.get(f"{key}_y{year}"))
                       and (ticker, f"{key}_y{year}") not in existing] for year in years}
        if not any(candidates.values()):
            continue
        if page == "cash-flow" and pd.notna(ratios.at[ticker, "F_SCORE"]) and pd.notna(ratios.at[ticker, "STA"]):
            continue
        try:
            statement = getattr(quote, method)()
        except Exception as error:
            failures.append(page + ": " + type(error).__name__)
            continue
        for year in years:
            end = record[f"y{year}_period_end"]
            if not candidates[year] or pd.isna(end):
                continue
            for date in statement.columns:
                if abs((date - end).days) > 7:
                    continue
                series = statement[date]
                matched = [f"{anchor}_y{year}" for anchor in anchors
                           if exact_equal(field_value(series, targets[anchor]), original_anchors.at[ticker, f"{anchor}_y{year}"])]
                if not matched:
                    continue
                # Refuse disagreement with an available anchor on the same statement.
                conflicting = [anchor for anchor in anchors if pd.notna(record[f"{anchor}_y{year}"])
                               and field_value(series, targets[anchor]) is not None and f"{anchor}_y{year}" not in matched]
                if conflicting:
                    continue
                for key in candidates[year]:
                    value, label = infer(series, key, targets[key])
                    if value is None or (key in ("cash", "short_term_debt", "long_term_debt", "reported_total_debt", "cogs") and value < 0):
                        continue
                    additions.append(dict(ticker=ticker, field=f"{key}_y{year}", period_end=date.date().isoformat(),
                                          currency=row.financial_currency, value=value, cik="", accession="",
                                          source_element=f"https://finance.yahoo.com/quote/{ticker}/{page}/ [{label}]",
                                          anchor_field=matched[0], anchor_value=record[matched[0]]))
                break
    return ticker, additions, failures


def main():
    work = base.loc[base.ticker.isin(ratios.index[ratios[list(SCREENING_RATIO_COLUMNS)].isna().any(axis=1)])]
    print(f"Checking financial statements for {len(work)} companies with ratio gaps", flush=True)
    collected, audit = [], []
    with ThreadPoolExecutor(max_workers=5) as workers:
        for index, (ticker, additions, failures) in enumerate(workers.map(collect, work.itertuples(index=False)), 1):
            collected.extend(additions)
            audit.append(dict(ticker=ticker, recovered_inputs=len(additions), errors=" | ".join(failures)))
            if index % 75 == 0:
                print(f"{index}/{len(work)} reviewed, {len(collected)} statement inputs found.", flush=True)
    pd.DataFrame(audit).to_csv("yahoo_ratio_recovery_audit.csv", index=False)
    if collected:
        combined = pd.concat([original, pd.DataFrame(collected)], ignore_index=True)
        assert not combined.duplicated(["ticker", "field"]).any()
        refreshed = recalculate_course_ratios(apply_filing_ratio_inputs(anchored, combined), fx).set_index("ticker")
        old = ratios[list(SCREENING_RATIO_COLUMNS)]
        new = refreshed[list(SCREENING_RATIO_COLUMNS)]
        assert not (old.notna() & new.isna()).any().any()
        print("Recovered ratio cells", (old.isna() & new.notna()).sum().to_dict(), flush=True)
        recovered = (old.isna() & new.notna()).any(axis=1)
        used = set(recovered[recovered].index)
        combined = pd.concat([original, pd.DataFrame(item for item in collected if item["ticker"] in used)], ignore_index=True)
        pd.DataFrame(collected).to_csv("yahoo_ratio_inputs_reviewed.csv", index=False)
        if used:
            combined.sort_values(["ticker", "field"]).to_csv(path, index=False)
    print(f"{len(collected)} statement inputs across {sum(item['recovered_inputs'] > 0 for item in audit)} companies", flush=True)


if __name__ == "__main__":
    main()
