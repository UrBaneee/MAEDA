"""Runs inside the container: a persistent notebook-like Python session.

The protocol uses private copies of stdin/stdout; everything the executed code
(or a native library, or a subprocess) writes to fd 1 and 2 goes to a file in
the tmpfs. This keeps the protocol intact by accident, not against an attacker:
the container is the boundary.
"""
import ast
import ctypes
import json
import os
import struct
import sys
import traceback

OUTPUT_CAP = 2_000_000  # bytes returned to the host per cell
DATA_ROOTS = ("/data/", "/versions/")

_in = os.fdopen(os.dup(0), "r", encoding="utf-8")
_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
_null = os.open(os.devnull, os.O_RDONLY)
os.dup2(_null, 0)

_globals = {"__name__": "__main__"}
_loaded = []

# DuckDB prints a timed progress bar when __main__ has no file, which would make
# the output differ between runs. This marks the session as not interactive.
__file__ = "<sandbox>"

# The record of opened data files comes from the kernel (inotify), so it also
# covers native readers such as DuckDB and subprocesses; a Python audit hook
# does not see those.
_IN_OPEN, _IN_Q_OVERFLOW, _IN_ISDIR = 0x20, 0x4000, 0x40000000
_libc = ctypes.CDLL(None, use_errno=True)
_watched = {}


def _start_watch():
    fd = _libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "inotify is not available")
    for root in DATA_ROOTS:
        for folder, _, _ in os.walk(root.rstrip("/")):
            watch = _libc.inotify_add_watch(fd, os.fsencode(folder), _IN_OPEN)
            if watch < 0:
                raise OSError(ctypes.get_errno(), f"cannot watch {folder}")
            _watched[watch] = folder
    return fd


def _drain(fd):
    """Data files opened since the last drain, in first-open order; and whether
    the kernel dropped events."""
    opened, overflow = {}, False
    while True:
        try:
            events = os.read(fd, 1 << 16)
        except BlockingIOError:
            return list(opened), overflow
        offset = 0
        while offset < len(events):
            watch, mask, _, length = struct.unpack_from("iIII", events, offset)
            name = events[offset + 16:offset + 16 + length].rstrip(b"\0")
            offset += 16 + length
            overflow = overflow or bool(mask & _IN_Q_OVERFLOW)
            if name and not mask & _IN_ISDIR and watch in _watched:
                opened[os.path.join(_watched[watch], os.fsdecode(name))] = None


def list_versions():
    return sorted((n[:-4] for n in os.listdir("/versions")
                   if n.startswith("v") and n.endswith(".csv")), key=lambda v: int(v[1:]))


def load_version(version_id):
    """Return one data version as a DataFrame. `v0` is the original data."""
    if version_id not in list_versions():
        raise ValueError(f"no such version: {version_id!r}; available: {list_versions()}")
    frame = read_table(f"/versions/{version_id}.csv")  # from reading.py
    _loaded.append(version_id)
    return frame


def _profile(name):
    """Initial profile. No timestamps and no host paths."""
    frame = read_table(name)
    columns = []
    for column in frame.columns:
        series = frame[column]
        entry = {
            "name": str(column), "dtype": str(series.dtype),
            "null_ratio": float(series.isna().mean()) if len(series) else 0.0,
            "unique_count": int(series.nunique(dropna=True)),
            "sample_values": [str(v)[:80] for v in series.dropna().unique()[:5]],
        }
        others = non_numeric_values(series)
        if others is not None:
            entry["non_numeric_count"] = int(len(others))
            entry["non_numeric_examples"] = [v[:80] for v in others.unique()[:3]]
        columns.append(entry)
    return {"file": os.path.basename(name), "row_count": int(len(frame)), "columns": columns,
            "duplicate_row_count": int(frame.duplicated().sum())}


def _note(value):
    """One neutral fact about a result that is clearly empty, else None."""
    pandas = sys.modules.get("pandas")
    if pandas is None or not isinstance(value, (pandas.DataFrame, pandas.Series)):
        return None
    if len(value) == 0:
        return "[note: the result has no rows]"
    if isinstance(value, pandas.Series):
        return "[note: every value of the result is missing]" if value.isna().all() else None
    empty = [str(name) for name, missing in value.isna().all().items() if missing]
    if empty:
        return f"[note: entirely missing in the result: {', '.join(empty[:10])}]"
    return None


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
            try:
                note = _note(value)
            except Exception:  # noqa: BLE001 - a hint never fails a cell
                note = None
            if note:
                print(note)


def _summary(exc):
    """The type and the last lines of an exception, short."""
    name = type(exc).__name__
    try:
        text = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        text = text.encode("utf-8", "replace").decode("utf-8")
    except BaseException:  # noqa: B036 - an exception that cannot be printed
        return name
    return text if len(text) <= 500 else f"{name}: ...{text[-500:]}"


def _handle(request, watch):
    capture = open(os.memfd_create("cell-output"), "w+b")
    os.dup2(capture.fileno(), 1)
    os.dup2(capture.fileno(), 2)
    sys.stdout = open(1, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False)
    sys.stderr = sys.stdout
    _loaded.clear()
    _drain(watch)
    reply = {"id": request["id"], "error": False}
    try:
        if request["op"] == "profile":
            reply["profile"] = _profile(request["path"])
        else:
            _run_cell(request["code"])
    except BaseException as exc:  # noqa: B036 - SystemExit must not end the session
        reply["error"] = True
        traceback.print_exc()
        reply["error_summary"] = _summary(exc)
    try:
        sys.stdout.flush()
        capture.seek(0, os.SEEK_END)
        total = capture.tell()
        capture.seek(0)
        reply["output"] = capture.read(OUTPUT_CAP).decode("utf-8", errors="replace")
    except BaseException:  # noqa: B036 - the cell may have broken stdout
        total, reply["output"], reply["error"] = 0, "output could not be read", True
    opened, overflow = _drain(watch)
    reply.update(total_bytes=total, capped=total > OUTPUT_CAP, versions_loaded=list(_loaded),
                 paths_opened=opened, paths_incomplete=overflow)
    capture.close()
    return reply


def main():
    import numpy
    # numpy 2 shows scalars as `np.float64(30.0)`; an answer copied from that is
    # misread by scorers that take the first number. Show the plain number.
    numpy.set_printoptions(legacy="1.25")
    _globals.update(load_version=load_version, list_versions=list_versions)
    watch = _start_watch()
    _out.write(json.dumps({"ready": True}) + "\n")
    _out.flush()
    for line in _in:
        _out.write(json.dumps(_handle(json.loads(line), watch)) + "\n")
        _out.flush()


main()
