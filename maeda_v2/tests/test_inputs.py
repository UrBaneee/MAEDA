import pytest

from maeda_v2 import registry, shared_names, versions
from maeda_v2.canon import sha256_file

from .helpers import MANUAL, make_bundle, make_manifest, make_sources


def test_materialize_and_resolve(tmp_path):
    bundle = make_bundle(tmp_path)
    assert sorted(p.name for p in bundle.data_dir.iterdir()) == ["fees.json", "payments.csv"]
    listing = {r["name"]: r["resource_id"] for r in bundle.registry.listing()}
    assert bundle.registry.read_document(listing["manual.md"]) == MANUAL
    assert str(tmp_path) not in str(bundle.registry.listing())
    other = make_bundle(tmp_path / "other")
    foreign = other.registry.listing()[0]["resource_id"]
    for bad in (str(bundle.data_dir / "payments.csv"), "../manual.md", foreign, None,
                listing["payments.csv"]):
        with pytest.raises(registry.ResourceDenied):
            bundle.registry.read_document(bad)
    assert len(bundle.registry.denials) == 5


def test_nothing_is_reused_and_hashes_are_checked(tmp_path):
    source = make_sources(tmp_path / "source")
    manifest = make_manifest(source)
    uid = shared_names.new_run_uid()
    registry.materialize(manifest, source, tmp_path / "runs", uid)
    with pytest.raises(FileExistsError):
        registry.materialize(manifest, source, tmp_path / "runs", uid)
    (source / "fees.json").write_text("[]")
    with pytest.raises(registry.ManifestError, match="source hash"):
        registry.materialize(manifest, source, tmp_path / "runs", shared_names.new_run_uid())


@pytest.mark.parametrize("change", [
    {"name": "../x.csv"}, {"name": ".env"}, {"source": "../outside.csv"},
    {"source": "link.csv"}, {"output_sha256": "0" * 64}, {"kind": "cleaned_version"},
])
def test_bad_manifest_entries(tmp_path, change):
    source = make_sources(tmp_path / "source")
    (tmp_path / "outside.csv").write_text("a\n1\n")
    (source / "link.csv").symlink_to(tmp_path / "outside.csv")
    manifest = make_manifest(source)
    manifest["files"][0].update(change)
    with pytest.raises(registry.ManifestError):
        registry.materialize(manifest, source, tmp_path / "runs", shared_names.new_run_uid())


def test_question_set_never_enters(tmp_path):
    source = make_sources(tmp_path / "source")
    manifest = make_manifest(source, question_set_sha256=sha256_file(source / "fees.json"))
    with pytest.raises(registry.ManifestError, match="question set"):
        registry.materialize(manifest, source, tmp_path / "runs", shared_names.new_run_uid())


def test_version_chain(tmp_path):
    bundle = make_bundle(tmp_path)
    store = versions.VersionStore(bundle.versions_dir, tmp_path / "v.jsonl", bundle.registry)
    v0 = store.init(bundle.primary)
    assert (v0["rows"], v0["columns"], v0["cleaner_build"]) == (3, 3, None)
    uid = bundle.registry.run_uid
    for seq, outcome in ((1, "failed"), (2, "no_change"), (3, "unknown")):
        call = store.record_clean_call(
            clean_call_id=shared_names.clean_call_id(uid, seq), outcome=outcome, step=seq)
        assert call["current_version_id"] == "v0"
    cleaned = tmp_path / "out.csv"
    cleaned.write_text("merchant,amount,is_fraud\nalpha,10.0,1\n")
    store.record_clean_call(clean_call_id=shared_names.clean_call_id(uid, 4),
                            outcome="published", step=4, cleaned_path=cleaned)
    assert store.current["parent_version_id"] == "v0" and store.current["rows"] == 1
    assert sorted(p.name for p in bundle.versions_dir.iterdir()) == ["v0.csv", "v1.csv"]
    assert [r["record"] for r in store.records()].count("clean_call") == 4
    with pytest.raises(ValueError):
        store.record_clean_call(clean_call_id=shared_names.clean_call_id(uid, 4),
                                outcome="failed", step=5)
