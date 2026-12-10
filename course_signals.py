"""Class 9 accounting signals and peer ranking."""

from dataclasses import dataclass

import pandas as pd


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
        "Five-year average annual diluted EPS ÷ latest closing share price",
        True,
    ),
}


def signal_inputs(frame, signal):
    missing = pd.Series(float("nan"), index=frame.index)
    inputs = [pd.to_numeric(frame.get(key, missing), errors="coerce") for key in signal.numerator]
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
