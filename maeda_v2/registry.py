"""Resource registry and the per-run input directory.

Tools take opaque resource ids, never paths. A run sees only what its frozen
manifest lists: data files are materialised into a new directory that is mounted
read-only, documents stay on the host and are read through the registry.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path

from .canon import sha256_file, sha256_json

MANIFEST_SCHEMA = "1"
TASK_DATA = "task_data"
TASK_DOC = "task_doc"
CLEANED_VERSION = "cleaned_version"
KINDS = (TASK_DATA, TASK_DOC, CLEANED_VERSION)


class ResourceDenied(Exception):
    pass


class ManifestError(Exception):
    pass


@dataclass(frozen=True)
class Resource:
    resource_id: str
    kind: str
    name: str
    host_path: Path
    sha256: str
    run_uid: str


class Registry:
    def __init__(self, run_uid: str):
        self.run_uid = run_uid
        self._items: dict[str, Resource] = {}
        self.denials: list[dict] = []

    def register(self, kind: str, path: Path, name: str) -> Resource:
        if kind not in KINDS:
            raise ValueError(f"unknown resource kind {kind!r}")
        resource = Resource(f"res_{secrets.token_hex(8)}", kind, name, Path(path),
                            sha256_file(path), self.run_uid)
        self._items[resource.resource_id] = resource
        return resource

    def _deny(self, resource_id, reason: str):
        self.denials.append({"resource_id": str(resource_id)[:200], "reason": reason})
        raise ResourceDenied(reason)

    def resolve(self, resource_id: str, kinds: tuple[str, ...]) -> Resource:
        resource = self._items.get(resource_id) if isinstance(resource_id, str) else None
        if resource is None:
            self._deny(resource_id, "not a resource of this run")
        if resource.kind not in kinds:
            self._deny(resource_id, f"a {resource.kind} resource cannot be used here")
        if sha256_file(resource.host_path) != resource.sha256:
            raise ManifestError(f"{resource.name} changed on disk during the run")
        return resource

    def read_document(self, resource_id: str) -> str:
        return self.resolve(resource_id, (TASK_DOC,)).host_path.read_text(encoding="utf-8")

    def listing(self) -> list[dict]:
        """What the model may be told: ids, kinds and neutral names."""
        return [{"resource_id": r.resource_id, "kind": r.kind, "name": r.name}
                for r in self._items.values()]


@dataclass
class InputBundle:
    data_dir: Path
    docs_dir: Path
    versions_dir: Path
    registry: Registry
    manifest_sha256: str
    primary: Path | None


def _plain_name(name) -> str:
    if not isinstance(name, str) or not name or name != os.path.basename(name) \
            or name.startswith("."):
        raise ManifestError(f"not a plain file name: {name!r}")
    return name


def _source(root: Path, relative: str) -> Path:
    path = root / relative
    real = path.resolve()
    if path.is_symlink() or not real.is_relative_to(root.resolve()) or not real.is_file():
        raise ManifestError(f"source is missing, a link or outside the source root: {relative!r}")
    return real


def _copy(source: Path, target: Path) -> None:
    shutil.copyfile(source, target)


def materialize(manifest: dict, source_root, run_root, run_uid: str,
                transforms: dict | None = None) -> InputBundle:
    """Build a new input directory for one run and verify every hash.

    `run_root/run_uid` must not exist: nothing is reused from an earlier run.
    """
    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise ManifestError("unknown manifest schema version")
    transforms = {"copy": _copy, **(transforms or {})}
    base = Path(run_root) / run_uid
    base.mkdir(parents=True, exist_ok=False)
    data_dir, docs_dir, versions_dir = base / "data", base / "docs", base / "versions"
    for directory in (data_dir, docs_dir, versions_dir):
        directory.mkdir(mode=0o755)
    registry = Registry(run_uid)
    question_set = manifest.get("question_set_sha256")
    seen: set[str] = set()
    for entry in manifest["files"]:
        name = _plain_name(entry.get("name"))
        kind = entry.get("kind")
        if name in seen or kind not in (TASK_DATA, TASK_DOC):
            raise ManifestError(f"duplicate name or bad kind: {name!r}")
        seen.add(name)
        source = _source(Path(source_root), entry["source"])
        source_hash = sha256_file(source)
        if source_hash != entry["source_sha256"]:
            raise ManifestError(f"source hash differs from the manifest: {name}")
        target = (data_dir if kind == TASK_DATA else docs_dir) / name
        transforms[entry.get("transform", "copy")](source, target)
        output_hash = sha256_file(target)
        if output_hash != entry["output_sha256"]:
            raise ManifestError(f"output hash differs from the manifest: {name}")
        if question_set and question_set in (source_hash, output_hash):
            raise ManifestError(f"the question set never enters a run: {name}")
        target.chmod(0o444)
        registry.register(kind, target, name)
    primary = manifest.get("primary")
    if primary is not None and not (data_dir / _plain_name(primary)).is_file():
        raise ManifestError("primary is not one of the data files")
    return InputBundle(data_dir, docs_dir, versions_dir, registry, sha256_json(manifest),
                       data_dir / primary if primary else None)


def load_manifest(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
