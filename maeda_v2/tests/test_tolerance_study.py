"""The T7-0 study on a tiny made-up table (no rag code, no real data)."""
import math

import numpy as np
import pandas as pd

from maeda_v2 import tolerance_study as study


class Measures:
    @staticmethod
    def aggregate(values, aggregation, *, trim_share=None):
        v = np.sort(np.asarray(values, float)[~np.isnan(values)])
        if aggregation == "trimmed_mean":
            k = math.floor(trim_share * len(v))
            return float(v[k:len(v) - k].mean())
        return float({"sum": np.sum, "mean": np.mean, "median": np.median}[aggregation](v))


def test_study_separates_noise_from_truth():
    rng = np.random.default_rng(0)
    rows = [{"date": f"{month}-{day:02d}", "region": region, "product": "w",
             "revenue": float(rng.integers(100, 900)), "units": float(rng.integers(1, 20)),
             "rep_id": 1}
            for _, window in study.windows() if len(window) == 1
            for month in window for region in study.REGIONS[1:] for day in (1, 2, 3, 4)]
    clean = pd.DataFrame(rows)
    head = clean.copy()
    head.loc[::50, "revenue"] *= 10
    dirty = pd.concat([head, head.iloc[::40]], ignore_index=True)
    result = study.study(clean, dirty, Measures)
    groups = {(g["kind"], g["label"], g["measure"], g["aggregation"]): g for g in result["groups"]}
    exact = result["tolerances"].index(0.001)
    assert all(g["accepted"][exact] == 1 for key, g in groups.items()
               if key[:2] == ("from the dirty table", "cleaned perfectly except blanks (left out)"))
    assert groups[("from the dirty table", "dirty: not cleaned", "revenue", "sum")]["accepted"][exact] < 1
    assert all(g["accepted"][exact] > 0.99 for key, g in groups.items() if key[0] == "should pass")
    assert groups[("should fail", "last day of the window missed", "units", "sum")]["accepted"][exact] == 0
