"""T7-0: how far other calculations fall from the reference of a numeric question.

    python -m maeda_v2.tolerance_study --clean CLEAN.csv --dirty DIRTY.csv \
        --measures <rag>/eval/fixtures/eventbench2/measures.py

Development tables only. CLEAN and DIRTY are the pair written by rag's
`render_base.py` (dirty rows 0..n-1 are the clean rows in order, the rest are
appended copies). References use rag's frozen `aggregate`. Every question cell is
(region or all) x (month, quarter, half-year or year); each alternative is scored
with `numeric_score.correct` at each candidate tolerance.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

from . import numeric_score

TOLERANCES = (0, 0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
REGIONS = (None, "Central", "East", "North", "South", "West")
STATISTICS = (("sum", None), ("mean", None), ("median", None),
              ("trimmed_mean", 0.05), ("trimmed_mean", 0.1))


def load_measures(path):
    spec = importlib.util.spec_from_file_location("_eb2_measures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def windows():
    months = [f"{y}-{m:02d}" for y in range(2017, 2025) for m in range(1, 13)]
    for size in (1, 3, 6, 12):
        for start in range(0, len(months), size):
            yield size, months[start:start + size]


def cleaned_tables(clean: pd.DataFrame, dirty: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """What a system might compute from: the dirty table, cleaned to various degrees."""
    n = len(clean)
    head = dirty.iloc[:n].reset_index(drop=True)
    if not (head[["date", "region", "units", "rep_id"]] == clean[["date", "region", "units", "rep_id"]]).all().all():
        raise ValueError("the dirty table is not the clean table followed by copies")
    # every outlier put back, every appended copy gone, blanks still blank
    repaired = head.copy()
    repaired["revenue"] = clean["revenue"].where(head["revenue"].notna())

    def filled(values) -> pd.DataFrame:
        frame = repaired.copy()
        frame["revenue"] = frame["revenue"].fillna(values)
        return frame

    by_product = repaired.groupby("product")["revenue"].transform("median")
    unit_price = (repaired["revenue"] / repaired["units"]).groupby(repaired["product"]).transform("median")
    dedup = dirty.drop_duplicates().reset_index(drop=True)
    low, high = dedup["revenue"].quantile([0.25, 0.75])
    clipped = dedup.copy()
    clipped["revenue"] = dedup["revenue"].clip(low - 1.5 * (high - low), high + 1.5 * (high - low))
    return {
        "dirty: not cleaned": dirty,
        "dirty: exact duplicates dropped only": dedup,
        "dirty: duplicates dropped, outliers clipped at 1.5 IQR": clipped,
        "cleaned perfectly except blanks (left out)": repaired,
        "  + blanks = column median": filled(repaired["revenue"].median()),
        "  + blanks = product median": filled(by_product),
        "  + blanks = units x product unit price": filled(unit_price * repaired["units"]),
    }


def same_definition(values, months, aggregation, share, decimals, reference):
    """Other ways of computing what the question words; all should pass."""
    out = {"reference, not rounded": reference,
           "reference, other rounding mode": numeric_score.rounded(reference, decimals, "half_up")}
    kept = values[~np.isnan(values)]
    if aggregation == "trimmed_mean":
        out["trim count as int(n * s) in floating point"] = float(
            np.sort(kept)[int(len(kept) * share):len(kept) - int(len(kept) * share)].mean())
        out["scipy.stats.trim_mean"] = float(trim_mean(kept, share))
    if aggregation == "sum" and len(set(months)) > 1:
        out["sum of monthly sums rounded first"] = sum(
            round(float(np.nansum(values[months == m])), decimals) for m in np.unique(months))
    return out


def other_definition(values, months, days, aggregation, share):
    """Calculations that do not answer the question; all should fail."""
    kept = np.sort(values[~np.isnan(values)])
    n = len(kept)
    out = {}
    if aggregation == "mean":
        out["median instead of mean"] = float(np.median(kept))
        out["5% trimmed mean instead of mean"] = float(trim_mean(kept, 0.05))
    if aggregation in ("median", "trimmed_mean"):
        out["mean instead"] = float(kept.mean())
    if aggregation == "trimmed_mean":
        k = math.ceil(share * n)
        out["trim count rounded up"] = float(kept[k:n - k].mean())
        low, high = np.quantile(kept, [share, 1 - share])
        out["keep values between the two quantiles"] = float(kept[(kept >= low) & (kept <= high)].mean())
        k = int(share * n)
        out["winsorised mean"] = float(np.clip(kept, kept[k], kept[n - k - 1]).mean())
    unique = np.unique(months)
    if len(unique) > 1 and aggregation in ("mean", "median"):
        function = np.nanmean if aggregation == "mean" else np.nanmedian
        out[f"{aggregation} of monthly {aggregation}s"] = float(
            function([function(values[months == m]) for m in unique]))
    last = days == np.unique(days)[-1]
    if aggregation == "sum":
        out["last day of the window missed"] = float(np.nansum(values[~last]))
    return out


def study(clean, dirty, measures) -> dict:
    tables = cleaned_tables(clean, dirty)
    columns = {}
    for name, frame in [("truth", clean), *tables.items()]:
        columns[name] = {"region": frame["region"].to_numpy(str),
                         "month": frame["date"].str.slice(0, 7).to_numpy(str),
                         "date": frame["date"].to_numpy(str),
                         **{m: frame[m].to_numpy(float) for m in ("revenue", "units")}}
    # month -> row positions, so that a window is a concatenation
    index = {name: {m: np.flatnonzero(c["month"] == m) for m in np.unique(c["month"])}
             for name, c in columns.items()}
    hits = collections.defaultdict(lambda: np.zeros(len(TOLERANCES), int))
    errors = collections.defaultdict(list)
    references = collections.defaultdict(list)

    def score(kind, label, key, candidate, reference, decimals):
        truth = numeric_score.rounded(reference, decimals, "half_even")
        answer = str(numeric_score.rounded(candidate, max(decimals, 6), "half_even"))
        group = (kind, label, *key)
        hits[group] += [numeric_score.correct(answer, reference, relative=x, decimals=decimals,
                                              mode="half_even") for x in TOLERANCES]
        errors[group].append(abs(float(candidate) - float(truth)) / abs(float(truth)) if truth else 0.0)

    for size, window in windows():
        rows = {name: np.concatenate([index[name].get(m, np.array([], int)) for m in window])
                for name in columns}
        for region in REGIONS:
            selected = {name: (r if region is None else r[columns[name]["region"][r] == region])
                        for name, r in rows.items()}
            base = columns["truth"]
            here = selected["truth"]
            for measure in ("revenue", "units"):
                values, months = base[measure][here], base["month"][here]
                for aggregation, share in STATISTICS:
                    decimals = 0 if (measure, aggregation) == ("units", "sum") else 2
                    reference = measures.aggregate(values, aggregation, trim_share=share)
                    key = (measure, aggregation)
                    references[key].append((size, abs(reference)))
                    for label, value in same_definition(
                            values, months, aggregation, share, decimals, reference).items():
                        score("should pass", label, key, value, reference, decimals)
                    for label, value in other_definition(
                            values, months, base["date"][here], aggregation, share).items():
                        score("should fail", label, key, value, reference, decimals)
                    for name in tables:
                        other = measures.aggregate(columns[name][measure][selected[name]],
                                                   aggregation, trim_share=share)
                        score("from the dirty table", name, key, other, reference, decimals)

    def summarise(group):
        e = np.array(errors[group])
        return {"cells": len(e), "error_median": float(np.median(e)),
                "error_p90": float(np.quantile(e, 0.9)), "error_max": float(e.max()),
                "accepted": [round(float(h) / len(e), 4) for h in hits[group]]}

    return {"tolerances": TOLERANCES,
            "groups": [{"kind": g[0], "label": g[1], "measure": g[2], "aggregation": g[3],
                        **summarise(g)} for g in sorted(hits)],
            "smallest_reference": {f"{m}/{a}": min(v for _, v in vs)
                                   for (m, a), vs in references.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--dirty", required=True)
    ap.add_argument("--measures", required=True)
    args = ap.parse_args()
    print(json.dumps(study(pd.read_csv(args.clean), pd.read_csv(args.dirty),
                           load_measures(args.measures))))


if __name__ == "__main__":
    main()
