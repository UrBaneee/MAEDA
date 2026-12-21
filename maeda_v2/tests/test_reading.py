"""Reading rules: synthetic cases, and a comparison with the Data Cleaner's."""
import io
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from maeda_v2.sandbox import reading

CLEANER = Path.home() / "agentic-data-cleaner-v2"
CLEANER_COMMIT = "56b1d27"

CASES = {
    "na_region": "region,n\nNA,1\nEast,NA\n,3\n",
    "null_tokens": "a,b\nnull,N/A\n1,x\nnan,None\n",
    "mixed": "amount\n1\n2\n3\nabc\nNA\n4\n5\n6\n",
    "zero_padded": "mcc,x\n0742,0\n5411,0.5\n",
    "bools": "f,g\nTrue,true\nFalse,\n",
    "all_empty": "a,b\n,1\n,2\n",
    "spaces_and_signs": "a,b,c\n 1,+05,1e3\n2 ,-7,inf\n",
}


def raw(text):
    return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)


def read(name):
    return reading.typed_view(raw(CASES[name]))


def test_na_is_a_value_in_text_and_missing_in_numbers():
    frame = read("na_region")
    assert frame.region.tolist()[:2] == ["NA", "East"] and frame.region.isna().sum() == 1
    assert frame.n.isna().sum() == 1 and frame.n.sum() == 4


def test_mixed_column_stays_text_and_is_reported():
    amount = read("mixed").amount
    assert amount.tolist() == ["1", "2", "3", "abc", "NA", "4", "5", "6"]
    assert reading.non_numeric_values(amount).tolist() == ["abc", "NA"]


def test_zero_padded_codes_and_plain_text_are_not_reported():
    frame = read("zero_padded")
    assert frame.mcc.tolist() == ["0742", "5411"] and frame.x.sum() == 0.5
    assert reading.non_numeric_values(frame.mcc) is None
    assert reading.non_numeric_values(read("null_tokens").b) is None


@pytest.fixture(scope="module")
def cleaner():
    """The Cleaner's reading functions at the pinned commit, read with git."""
    shown = subprocess.run(
        ["git", "-C", str(CLEANER), "show", f"{CLEANER_COMMIT}:mcp_server/tools/_utils.py"],
        capture_output=True, text=True)
    if shown.returncode != 0:
        pytest.skip("Data Cleaner repository not available")
    namespace = {"__name__": "cleaner_utils"}
    exec(compile(shown.stdout, "cleaner_utils", "exec"), namespace)
    return namespace


@pytest.mark.parametrize("name", CASES)
def test_same_as_the_cleaner(name, cleaner):
    mine = read(name)
    pd.testing.assert_frame_equal(mine, cleaner["typed_view"](raw(CASES[name])))
    for column in mine.columns:
        series = mine[column]
        numbers = cleaner["numeric_values"](series)
        others = reading.non_numeric_values(series)
        if others is not None:  # mostly numeric text: the Cleaner treats it so too
            assert numbers.isna().sum() == series.isna().sum() + len(others)
        elif not pd.api.types.is_numeric_dtype(series):
            assert numbers is None
