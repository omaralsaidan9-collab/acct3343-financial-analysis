"""Class 9 accounting signals and peer ranking."""

from dataclasses import dataclass
import operator as op

import numpy as np
import pandas as pd


SCREENING_RATIO_COLUMNS = ("GPA", "Book_to_Market", "cfo", "STA", "SNOA", "Altman_Z")


@dataclass(frozen=True)
class Signal:
    label: str
    numerator: tuple[str, ...]
    denominator: str
    formula: str
    higher_is_better: bool | None = None


SIGNALS = {
    "gpa": Signal("Gross profit / assets", ("gross_profit_y0",), "total_assets_y0", "Gross profit ÷ closing assets", True),
    "sta": Signal("Scaled total accruals", ("net_income_y0", "operating_cash_flow_y0"), "total_assets_y0", "(Net income − operating cash flow) ÷ closing assets", False),
    "roa": Signal("ROA / opening assets", ("net_income_y0",), "total_assets_y1", "Net income ÷ opening assets", True),
    "cfo": Signal("CFO / opening assets", ("operating_cash_flow_y0",), "total_assets_y1", "Operating cash flow ÷ opening assets", True),
    "margin": Signal("Gross margin", ("gross_profit_y0",), "revenue_y0", "Gross profit ÷ revenue"),
    "liabilities": Signal("Liabilities / assets", ("total_liabilities_y0",), "total_assets_y0", "Total liabilities ÷ closing assets"),
    "asset_growth": Signal("Asset growth", ("total_assets_y0", "total_assets_y1"), "total_assets_y1", "(Closing assets − opening assets) ÷ opening assets"),
    "normalized_earnings_yield": Signal(
        "Normalized earnings yield",
        ("five_year_average_eps",),
        "earnings_yield_close",
        "Five-year average annual diluted EPS ÷ latest verified share price",
        True,
    ),
}


def signal_inputs(frame, signal):
    missing = pd.Series(float("nan"), index=frame.index)
    inputs = [
        pd.to_numeric(frame.get("course_gross_profit", frame.get(key, missing)) if key == "gross_profit_y0"
                      else frame.get(key, missing), errors="coerce")
        for key in signal.numerator
    ]
    numerator = inputs[0]
    if len(inputs) == 2:
        numerator = inputs[0] - inputs[1]
    denominator = pd.to_numeric(frame.get(signal.denominator, missing), errors="coerce")
    return numerator, denominator


def calculate_signals(frame):
    results = {}
    missing_dates = pd.Series(pd.NaT, index=frame.index)
    current = pd.to_datetime(frame.get("y0_period_end", missing_dates), errors="coerce")
    previous = pd.to_datetime(frame.get("y1_period_end", missing_dates), errors="coerce")
    adjacent_years = current.sub(previous).dt.days.between(350, 380)
    for key, signal in SIGNALS.items():
        numerator, denominator = signal_inputs(frame, signal)
        results[key] = numerator.div(denominator.where(denominator.gt(0)))
        if signal.denominator.endswith("_y1"):
            results[key] = results[key].where(adjacent_years)
    return pd.DataFrame(results, index=frame.index).replace([float("inf"), float("-inf")], float("nan"))


def rank_signals(values, weights, groups=None, directions=None):
    active = pd.Series({key: weight for key, weight in weights.items() if weight > 0}, dtype=float)
    eligible = values.loc[:, active.index].dropna()
    if active.empty:
        return pd.DataFrame(index=values.index[:0]), pd.Series(dtype=float)
    if directions is None:
        directions = {key: signal.higher_is_better for key, signal in SIGNALS.items()}
    directed = eligible.mul([1 if directions[key] else -1 for key in eligible.columns])
    if groups is None:
        percentiles = directed.rank(method="average", pct=True)
    else:
        peer_groups = groups.reindex(directed.index)
        percentiles = directed.groupby(peer_groups).rank(method="average", pct=True)
        percentiles = percentiles.loc[peer_groups.groupby(peer_groups).transform("size").ge(5)]
    scores = percentiles.mul(active / active.sum()).sum(axis=1)
    return percentiles, scores


def apply_verified_ratio_inputs(frame, recovered):
    d = frame.copy()
    verified = recovered.reindex(d["ticker"]).set_axis(d.index)

    def matches(left, right):
        return np.isclose(d[left], verified[right], rtol=1e-6, atol=1)

    def same_period(original, actual):
        return (pd.to_datetime(d[original], errors="coerce") -
                pd.to_datetime(verified[actual], errors="coerce")).dt.days.abs().le(7)

    assets_match = matches("total_assets_y0", "assets")
    liabilities_match = matches("total_liabilities_y0", "liabilities")
    equity_match = matches("common_equity_y0", "common_equity")
    same_latest = (
        same_period("y0_period_end", "fiscal_end")
        & d["financial_currency"].eq(verified["currency"])
        & ((assets_match & liabilities_match) | (equity_match & (assets_match | liabilities_match)))
    )
    # A duplicated assets value in the liabilities field is inconsistent
    # with independently matched, positive common equity.
    duplicate_assets = (
        d["total_assets_y0"].eq(d["total_liabilities_y0"])
        & d["common_equity_y0"].gt(0) & assets_match & equity_match
        & ~liabilities_match
    )
    d["total_liabilities_y0"] = d["total_liabilities_y0"].mask(duplicate_assets & same_latest)
    for target, field in (
        ("total_assets_y0", "assets"), ("total_liabilities_y0", "liabilities"),
        ("cash_y0", "cash"), ("short_term_debt_y0", "short_debt"),
        ("long_term_debt_y0", "long_debt"), ("retained_earnings_y0", "retained_earnings"),
    ):
        d[target] = d[target].combine_first(verified[field].where(same_latest))
    d["reported_total_debt_y0"] = verified["total_debt"].where(same_latest)
    same_prior = (
        same_period("y1_period_end", "prior_end")
        & matches("total_assets_y1", "prior_assets") & matches("total_liabilities_y1", "prior_liabilities")
    )
    same_cashflow = same_period("y0_period_end", "cashflow_end") & matches("operating_cash_flow_y0", "operating_cash_flow")
    d["long_term_debt_y1"] = d["long_term_debt_y1"].combine_first(verified["prior_debt"].where(same_prior))
    d["net_common_stock_issuance_y0"] = d["net_common_stock_issuance_y0"].combine_first(
        verified["net_issuance"].where(same_cashflow)
    )
    return d


def apply_filing_ratio_inputs(frame, filings):
    """Fill blank fields only when the filing reconciles to the in-use statement."""
    if filings.duplicated(["ticker", "field"]).any():
        raise ValueError("Duplicate ticker and field in the filing supplement")
    d = frame.copy().set_index("ticker", verify_integrity=True)
    source = d.copy()
    checked = filings.loc[filings["ticker"].isin(d.index)]
    for (field, anchor), records in checked.groupby(["field", "anchor_field"], sort=False):
        fiscal_year = field.rsplit("_y", 1)[-1]
        date_field = f"y{fiscal_year}_period_end"
        if anchor not in source or date_field not in source:
            continue
        if field not in source and field not in ("reported_total_debt_y0", "reported_consolidated_equity_y0"):
            raise ValueError(f"Unknown filing input: {field}")
        records = records.set_index("ticker")
        actual = source.loc[records.index]
        matching = (
            pd.to_datetime(actual[date_field], errors="coerce")
            .sub(pd.to_datetime(records["period_end"], errors="coerce")).dt.days.abs().le(7)
            & actual["financial_currency"].eq(records["currency"])
            & np.isclose(actual[anchor], records["anchor_value"], rtol=1e-6, atol=1)
            & np.isfinite(records["value"])
        )
        if field not in d:
            d[field] = np.nan
        eligible = records.index[matching & d.loc[records.index, field].isna()]
        d.loc[eligible, field] = records.loc[eligible, "value"]
    return d.reset_index()


def recalculate_course_ratios(frame, fx_rates=None):
    """Rebuild the six course screen ratios from period-aligned statement inputs."""
    d = frame.copy()

    def number(name):
        values = pd.to_numeric(d.get(name, pd.Series(index=d.index, dtype=float)), errors="coerce")
        return values.where(values.abs().lt(float("inf")))

    def divide(numerator, denominator):
        return numerator.div(denominator.where(denominator.gt(0)))

    def compare(left, right, op):
        return op(left, right).astype(float).where(left.notna() & right.notna())

    assets = [number(f"total_assets_y{year}") for year in range(3)]
    revenue = [number(f"revenue_y{year}") for year in range(2)]
    cost = [number(f"cogs_y{year}") for year in range(2)]
    income = [number(f"net_income_y{year}") for year in range(2)]
    flow = number("operating_cash_flow_y0")
    liabilities = number("total_liabilities_y0").where(lambda x: x.ge(0))
    equity = number("common_equity_y0")
    cash = number("cash_y0").where(lambda x: x.ge(0))
    short_debt = number("short_term_debt_y0").where(lambda x: x.ge(0))
    long_debt = number("long_term_debt_y0").where(lambda x: x.ge(0))
    total_debt = (short_debt + long_debt).combine_first(number("reported_total_debt_y0").where(lambda x: x.ge(0)))
    asset_equity = assets[0] - liabilities
    direct_equity = equity + number("minority_interest_y0") + number("preferred_stock_y0")
    # A published balance-sheet identity can supply consolidated equity. If
    # the complete reported components materially disagree, flag the input.
    tolerance = assets[0].abs() * 0.001
    conflicting_equity = direct_equity.notna() & asset_equity.notna() & direct_equity.sub(asset_equity).abs().gt(tolerance)
    reported_equity = number("reported_consolidated_equity_y0")
    reconciled_equity = reported_equity.where(reported_equity.sub(asset_equity).abs().le(tolerance))
    consolidated_equity = reconciled_equity.combine_first(
        asset_equity.combine_first(direct_equity).mask(conflicting_equity)
    )
    d["SNOA_equity"] = consolidated_equity
    d["SNOA_equity_conflict"] = conflicting_equity
    d["SNOA_debt"] = total_debt
    d["course_gross_profit"] = revenue[0] - cost[0]
    d["GPA"] = divide(d["course_gross_profit"], assets[0])
    d["STA"] = divide(income[0] - flow, assets[0])
    d["SNOA"] = divide(total_debt + consolidated_equity - cash, assets[0])

    currency = d["financial_currency"]
    fx = pd.Series(1.0, index=d.index).where(currency.eq("USD"))
    reference = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
    if fx_rates is not None and not fx_rates.empty:
        captures = pd.to_datetime(d["captured_at_utc"], format="ISO8601", utc=True, errors="coerce").dt.date.astype("string")
        key = pd.MultiIndex.from_arrays([captures, currency], names=["capture_date", "currency"])
        fx = fx.combine_first(pd.Series(fx_rates["units_per_usd"].reindex(key).to_numpy(), index=d.index))
        reference = pd.Series(pd.to_datetime(fx_rates["reference_date"].reindex(key).to_numpy()), index=d.index)
    market_equity = number("market_cap_usd") * fx
    d["ratio_fx_date"] = reference
    d["ratio_fx_per_usd"] = fx
    d["ratio_market_equity"] = market_equity
    d["Book_to_Market"] = divide(equity, market_equity)

    current_assets = [number(f"current_assets_y{year}") for year in range(2)]
    current_liabs = [number(f"current_liabilities_y{year}") for year in range(2)]
    d["Altman_X1"] = divide(current_assets[0] - current_liabs[0], assets[0])
    d["Altman_X2"] = divide(number("retained_earnings_y0"), assets[0])
    d["Altman_X3"] = divide(number("ebit_y0"), assets[0])
    d["Altman_X4"] = divide(market_equity, liabilities)
    d["Altman_X5"] = divide(revenue[0], assets[0])
    weights = pd.Series({"Altman_X1": .012, "Altman_X2": .014, "Altman_X3": .033, "Altman_X4": .006, "Altman_X5": .999})
    d["Altman_Z"] = d[weights.index].mul(weights).sum(axis=1, min_count=len(weights))

    dates = [
        pd.to_datetime(d.get(f"y{year}_period_end", pd.Series(pd.NaT, index=d.index)), errors="coerce")
        for year in range(3)
    ]
    adjacent = [(dates[i] - dates[i + 1]).dt.days.between(350, 380) for i in range(2)]
    roa = [divide(income[i], assets[i + 1]).where(adjacent[i]) for i in range(2)]
    cfo = divide(flow, assets[1]).where(adjacent[0])
    d["cfo"] = cfo.where(np.isfinite(cfo))
    leverage = [divide(long_debt, assets[0]), divide(number("long_term_debt_y1"), assets[1])]
    current = [divide(current_assets[i], current_liabs[i]) for i in range(2)]
    margin = [divide(revenue[i] - cost[i], revenue[i]) for i in range(2)]
    turnover = [divide(revenue[i], assets[i + 1]).where(adjacent[i]) for i in range(2)]
    issuance = number("net_common_stock_issuance_y0").combine_first(
        number("common_stock_issuance_y0") - number("stock_repurchase_y0").abs()
    )
    zero = pd.Series(0.0, index=d.index)
    flags = {
        "F_ROA_positive": compare(roa[0], zero, op.gt),
        "F_CFO_positive": compare(cfo, zero, op.gt),
        "F_delta_ROA_positive": compare(*roa, op.gt),
        "F_CFO_exceeds_ROA": compare(cfo, roa[0], op.gt),
        "F_leverage_decreased": compare(*leverage, op.lt).where(adjacent[0]),
        "F_current_ratio_increased": compare(*current, op.gt).where(adjacent[0]),
        "F_no_net_equity_issue": compare(issuance, zero, op.le),
        "F_gross_margin_increased": compare(*margin, op.gt).where(adjacent[0]),
        "F_asset_turnover_increased": compare(*turnover, op.gt),
    }
    d["F_issuance_used"] = issuance
    for field, values in flags.items():
        d[field] = values
    d["F_SCORE"] = d[list(flags)].sum(axis=1, min_count=len(flags))
    return d
