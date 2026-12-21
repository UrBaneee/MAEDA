"""Synthetic inputs. No real benchmark data."""
from maeda_v2 import registry, shared_names
from maeda_v2.canon import sha256_file

PAYMENTS = "merchant,amount,is_fraud\nalpha,10.0,1\nbeta,20.0,0\nalpha,,0\n"
FEES = '[{"merchant": "alpha", "fee": 0.5}, {"merchant": "beta", "fee": 0.25}]'
MANUAL = "Fraud rate is fraud volume over total volume.\n"


def make_sources(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, text in (("payments.csv", PAYMENTS), ("fees.json", FEES), ("manual.md", MANUAL)):
        (root / name).write_text(text)
    return root


def make_manifest(root, names=("payments.csv", "fees.json", "manual.md"), **extra):
    files = [{"name": n, "source": n, "transform": "copy",
              "source_sha256": sha256_file(root / n), "output_sha256": sha256_file(root / n),
              "kind": registry.TASK_DOC if n.endswith(".md") else registry.TASK_DATA}
             for n in names]
    return {"schema_version": "1", "primary": "payments.csv", "files": files, **extra}


def make_bundle(tmp_path):
    source = make_sources(tmp_path / "source")
    return registry.materialize(make_manifest(source), source, tmp_path / "runs",
                                shared_names.new_run_uid())
