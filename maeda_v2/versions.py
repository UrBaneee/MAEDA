"""Data versions of the primary table (`v0`, `v1`, ...). Append-only records.

Only published versions are copied into the directory the sandbox mounts, under
neutral names. Which version a step read comes from the trace, not from here.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

from . import shared_names as names
from .canon import canonical_json, sha256_file
from .registry import CLEANED_VERSION, TASK_DATA, Registry


def _shape(path: Path) -> tuple[int, int]:
    csv.field_size_limit(2**31 - 1)
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        return sum(1 for row in reader if row), len(header)


class VersionStore:
    def __init__(self, versions_dir, records_path, registry: Registry):
        self.versions_dir = Path(versions_dir)
        self.records_path = Path(records_path)
        self.registry = registry
        self.versions: list[dict] = []
        self.clean_calls: list[dict] = []

    def _append(self, kind: str, record: dict) -> None:
        with self.records_path.open("a", encoding="utf-8") as f:
            f.write(canonical_json({"record": kind, **record}) + "\n")

    def _publish(self, source: Path, parent: str | None, step: int, origin: str,
                 cleaner: dict) -> dict:
        version_id = f"v{len(self.versions)}"
        target = self.versions_dir / f"{version_id}.csv"
        partial = self.versions_dir / f".{version_id}.partial"
        shutil.copyfile(source, partial)
        partial.chmod(0o444)
        os.replace(partial, target)
        kind = TASK_DATA if origin == "input" else CLEANED_VERSION
        rows, columns = _shape(target)
        record = {
            "schema_version": names.VERSION_SCHEMA, "version_id": version_id,
            "parent_version_id": parent, "source": origin,
            "resource_id": self.registry.register(kind, target, target.name).resource_id,
            "content_sha256": sha256_file(target), "rows": rows, "columns": columns,
            "created_at_step": step,
            **{key: cleaner.get(key) for key in names.VERSION_CLEANER_FIELDS},
        }
        self.versions.append(record)
        self._append("version", record)
        return record

    def init(self, primary) -> dict:
        if self.versions:
            raise ValueError("v0 already exists")
        return self._publish(Path(primary), None, 0, "input", {})

    @property
    def current(self) -> dict:
        return self.versions[-1]

    def record_clean_call(self, *, clean_call_id: str, outcome: str, step: int,
                          cleaned_path=None, cleaner: dict | None = None) -> dict:
        """One record per clean call. Only `published` creates a version;
        the caller has already verified the artifact."""
        if outcome not in names.CLEAN_OUTCOMES:
            raise ValueError(f"unknown clean outcome {outcome!r}")
        cleaner = dict(cleaner or {})
        unknown = set(cleaner) - set(names.VERSION_CLEANER_FIELDS)
        if unknown:
            raise ValueError(f"unknown version fields {sorted(unknown)}")
        if any(c["clean_call_id"] == clean_call_id for c in self.clean_calls):
            raise ValueError("this clean call is already recorded")
        if (outcome == "published") != (cleaned_path is not None):
            raise ValueError("exactly the published outcome carries an artifact")
        version_id = self.current["version_id"]
        if outcome == "published":
            version_id = self._publish(
                Path(cleaned_path), version_id, step, "clean_data",
                {**cleaner, "clean_call_id": clean_call_id})["version_id"]
        record = {"clean_call_id": clean_call_id, "outcome": outcome, "step": step,
                  "current_version_id": version_id}
        self.clean_calls.append(record)
        self._append("clean_call", record)
        return record

    def records(self) -> list[dict]:
        return [json.loads(line) for line in
                self.records_path.read_text(encoding="utf-8").splitlines()]
