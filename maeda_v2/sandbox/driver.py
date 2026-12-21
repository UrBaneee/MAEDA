"""Runs inside the container: a persistent notebook-like Python session.

The protocol uses private copies of stdin/stdout; everything the executed code
(or a native library, or a subprocess) writes to fd 1 and 2 goes to a file in
the tmpfs. This keeps the protocol intact by accident, not against an attacker:
the container is the boundary.
"""
import ast
import json
import os
import sys
import traceback

OUTPUT_CAP = 2_000_000  # bytes returned to the host per cell
DATA_ROOTS = ("/data/", "/versions/")

_in = os.fdopen(os.dup(0), "r", encoding="utf-8")
_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
_null = os.open(os.devnull, os.O_RDONLY)
os.dup2(_null, 0)

_globals = {"__name__": "__main__"}
_loaded, _opened = [], []


def _audit(event, args):
    if event == "open" and args and isinstance(args[0], str) and args[0].startswith(DATA_ROOTS):
        if args[0] not in _opened:
            _opened.append(args[0])


def list_versions():
    return sorted((n[:-4] for n in os.listdir("/versions")
                   if n.startswith("v") and n.endswith(".csv")), key=lambda v: int(v[1:]))


def load_version(version_id):
    """Return one data version as a DataFrame. `v0` is the original data."""
    import pandas as pd
    if version_id not in list_versions():
        raise ValueError(f"no such version: {version_id!r}; available: {list_versions()}")
    frame = pd.read_csv(f"/versions/{version_id}.csv")
    _loaded.append(version_id)
    return frame


def _profile(name):
    """Initial profile. No timestamps and no host paths."""
    import pandas as pd
    frame = pd.read_csv(name)
    columns = []
    for column in frame.columns:
        series = frame[column]
        columns.append({
            "name": str(column), "dtype": str(series.dtype),
            "null_ratio": float(series.isna().mean()) if len(series) else 0.0,
            "unique_count": int(series.nunique(dropna=True)),
            "sample_values": [str(v)[:80] for v in series.dropna().unique()[:5]],
        })
    return {"file": os.path.basename(name), "row_count": int(len(frame)), "columns": columns,
            "duplicate_row_count": int(frame.duplicated().sum())}


def _run_cell(code):
    tree = ast.parse(code)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    exec(compile(tree, "<cell>", "exec"), _globals)
    if last is not None:
        value = eval(compile(last, "<cell>", "eval"), _globals)
        if value is not None:
            print(repr(value))


def _handle(request):
    capture = open(os.memfd_create("cell-output"), "w+b")
    os.dup2(capture.fileno(), 1)
    os.dup2(capture.fileno(), 2)
    sys.stdout = open(1, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False)
    sys.stderr = sys.stdout
    _loaded.clear()
    _opened.clear()
    reply = {"id": request["id"], "error": False}
    try:
        if request["op"] == "profile":
            reply["profile"] = _profile(request["path"])
        else:
            _run_cell(request["code"])
    except BaseException:  # noqa: B036 - SystemExit must not end the session
        reply["error"] = True
        traceback.print_exc()
    try:
        sys.stdout.flush()
        capture.seek(0, os.SEEK_END)
        total = capture.tell()
        capture.seek(0)
        reply["output"] = capture.read(OUTPUT_CAP).decode("utf-8", errors="replace")
    except BaseException:  # noqa: B036 - the cell may have broken stdout
        total, reply["output"], reply["error"] = 0, "output could not be read", True
    reply.update(total_bytes=total, capped=total > OUTPUT_CAP,
                 versions_loaded=list(_loaded), paths_opened=list(_opened))
    capture.close()
    return reply


def main():
    _globals.update(load_version=load_version, list_versions=list_versions)
    sys.addaudithook(_audit)
    _out.write(json.dumps({"ready": True}) + "\n")
    _out.flush()
    for line in _in:
        _out.write(json.dumps(_handle(json.loads(line))) + "\n")
        _out.flush()


main()
