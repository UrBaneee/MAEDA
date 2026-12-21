"""How a CSV is read in the sandbox: `load_version` and the profile.

The rules of the Data Cleaner's `typed_view` (its commit 56b1d27), kept as a
copy because the two projects stay independent; tests compare the two. Change
the rules only together with `READING_RULES_VERSION`.

`runner` puts this file in front of `driver.py` when it starts a session, so it
must stay self-contained and import pandas only inside functions.
"""
READING_RULES_VERSION = "1"

# "NA" can be a real value (a region, a country code). It means "no value" only
# in a column that is otherwise numeric.
_AMBIGUOUS_NULLS = frozenset({"NA"})
_LEADING_ZERO = r"^\s*[+-]?0\d"  # codes such as "00123" stay text
_BOOL_TEXT = {"True": True, "TRUE": True, "true": True,
              "False": False, "FALSE": False, "false": False}
_MOSTLY_NUMERIC = 0.75


def typed_view(raw):
    """Typed copy of an all-text frame. A mixed column stays text."""
    import pandas as pd
    from pandas._libs.parsers import STR_NA_VALUES
    null_tokens = frozenset(STR_NA_VALUES) - _AMBIGUOUS_NULLS
    view = {}
    for column in raw.columns:
        s = raw[column]
        null = s.isin(null_tokens)
        absent = null | s.isin(_AMBIGUOUS_NULLS)
        rest = s[~absent]
        if (pd.to_numeric(rest, errors="coerce").notna().all()
                and not rest.str.match(_LEADING_ZERO).any()):
            view[column] = pd.to_numeric(s.mask(absent))
        elif not null.any() and s.isin(_BOOL_TEXT).all():
            view[column] = s.map(_BOOL_TEXT).astype(bool)
        else:
            view[column] = s.mask(null)
    return pd.DataFrame(view, columns=raw.columns, index=raw.index)


def read_table(path):
    import pandas as pd
    return typed_view(pd.read_csv(path, dtype=str, keep_default_na=False))


def non_numeric_values(series):
    """For a text column that is mostly numbers: its other values, else None."""
    import pandas as pd
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return None
    rest = series.dropna().astype(str)
    if rest.empty or rest.str.match(_LEADING_ZERO).any():
        return None
    numbers = pd.to_numeric(rest, errors="coerce")
    if numbers.notna().mean() < _MOSTLY_NUMERIC:
        return None
    return rest[numbers.isna()]
