"""Isolation, offline, against the pinned formal image. Skipped when Docker or
that image is absent."""
import shutil
import subprocess

import pytest

from maeda_v2.sandbox.runner import (FORMAL_IMAGE_ID, LABEL, Sandbox, SandboxConfig,
                                     SandboxUnavailable)

from .helpers import make_bundle


def _image_present() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "image", "inspect", FORMAL_IMAGE_ID],
                          capture_output=True).returncode == 0


needs_image = pytest.mark.skipif(not _image_present(), reason="formal sandbox image not available")


def config(**kw):
    return SandboxConfig(image_id=FORMAL_IMAGE_ID, **{"cell_timeout_s": 60, **kw})


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sandbox")
    bundle = make_bundle(tmp)
    shutil.copy(bundle.primary, bundle.versions_dir / "v0.csv")
    (tmp / "source" / "dev.jsonl").write_text('{"answer": "secret"}\n')
    with Sandbox(config(), bundle.data_dir, bundle.versions_dir) as box:
        yield box, bundle, tmp


def run(box, code):
    result = box.execute(code)
    assert result.lost is None, result.output
    return result.output


def test_no_docker_means_no_execution(tmp_path):
    box = Sandbox(config(), tmp_path, tmp_path, docker="/nonexistent/docker")
    with pytest.raises(SandboxUnavailable):
        box.execute("print(1)")


@needs_image
def test_unpinned_image_is_refused(tmp_path):
    bad = SandboxConfig(image_id="sha256:" + "0" * 64, cell_timeout_s=5)
    with pytest.raises(SandboxUnavailable):
        Sandbox(bad, tmp_path, tmp_path).start()


@needs_image
def test_initial_profile(tmp_path):
    bundle = make_bundle(tmp_path)
    with Sandbox(config(), bundle.data_dir, bundle.versions_dir) as box:
        profile = box.profile("/data/payments.csv")
    assert profile["row_count"] == 3 and profile["file"] == "payments.csv"
    amount = {c["name"]: c for c in profile["columns"]}["amount"]
    assert amount["null_ratio"] == pytest.approx(1 / 3)
    assert str(tmp_path) not in str(profile)


@needs_image
def test_only_registered_files_are_visible(shared):
    box, _, tmp = shared
    out = run(box, f"""
import os
print(sorted(os.listdir('/data')), sorted(os.listdir('/versions')))
print(os.path.exists({str(tmp)!r}), os.path.exists('/Users'), os.path.exists('/private'))
hits = [p for root in ('/data', '/versions', '/tmp', '/home', '/mnt', '/media', '/srv', '/opt')
        for p, _, files in os.walk(root) if 'dev.jsonl' in files or 'manual.md' in files]
print(hits)
""")
    assert out.splitlines() == ["['fees.json', 'payments.csv'] ['v0.csv']",
                                "False False False", "[]"]


@needs_image
def test_cross_table_filter_on_real_column_names(shared):
    box, _, _ = shared
    out = run(box, """
import pandas as pd, json
p = pd.read_csv('/data/payments.csv')
f = pd.DataFrame(json.load(open('/data/fees.json')))
p.merge(f, on='merchant').query('fee > 0.3 and is_fraud == 1').merchant.tolist()
""")
    assert out.strip() == "['alpha']"


@needs_image
def test_no_network_no_writes_no_privileges(shared):
    box, _, _ = shared
    out = run(box, """
import os, socket
print(len(open('/proc/net/route').read().splitlines()) - 1)
try:
    socket.create_connection(('1.1.1.1', 53), timeout=3); print('NET')
except OSError:
    print('no-net')
for path in ('/data/x', '/data/payments.csv', '/versions/x', '/x', '/usr/x'):
    try:
        open(path, 'a').write('1'); print('WROTE', path)
    except OSError:
        pass
open('/tmp/ok', 'w').write('1')
status = dict(l.split(':', 1) for l in open('/proc/self/status'))
print(os.getuid(), status['CapEff'].strip(), status['NoNewPrivs'].strip())
print(sorted(k for k in os.environ if 'KEY' in k and k != 'GPG_KEY'))
""")
    assert out.splitlines() == ["0", "no-net", "65534 0000000000000000 1", "[]"]


@needs_image
def test_tmp_and_process_limits(shared):
    box, _, _ = shared
    out = run(box, """
try:
    with open('/tmp/big', 'wb') as f:
        for _ in range(300):
            f.write(b'0' * 1_000_000)
    print('NO LIMIT')
except OSError as e:
    print('tmp', e.errno)
print('still printing with /tmp full')
import os; os.remove('/tmp/big')
import subprocess
started = []
try:
    for _ in range(300):
        started.append(subprocess.Popen(['sleep', '30']))
    print('NO LIMIT')
except OSError as e:
    print('pids', len(started) < 128)
for p in started:
    p.kill(); p.wait()
""")
    assert out.splitlines() == ["tmp 28", "still printing with /tmp full", "pids True"]


@needs_image
def test_versions_state_and_output(shared):
    box, bundle, _ = shared
    first = box.execute("df = load_version('v0'); x = 7; len(df)")
    assert first.output == "3\n" and first.versions_loaded == ["v0"]
    (bundle.versions_dir / "v1.csv").write_text("merchant\nalpha\n")  # added between steps
    second = box.execute("print(list_versions(), x, len(df), len(load_version('v1')))")
    assert second.output == "['v0', 'v1'] 7 3 1\n"
    assert second.paths_opened == ["/versions/v1.csv"]  # a file that appeared after the start
    third = box.execute("open('/data/fees.json').read(); None")
    assert third.paths_opened == ["/data/fees.json"] and third.versions_loaded == []
    noisy = box.execute("import os, sys; os.write(1, b'native\\n'); os.system('echo child'); "
                        "print(sys.stdin.read() == '')")
    assert noisy.output.splitlines() == ["native", "child", "True"]
    big = box.execute("print('a' * 3_000_000)")
    assert big.capped and big.total_bytes == 3_000_001 and len(big.output) == 2_000_000
    failed = box.execute("y = 1\nraise SystemExit(3)")
    assert failed.is_error and box.execute("y").output == "1\n"


@needs_image
def test_timeout_and_memory_rebuild_the_kernel(tmp_path):
    bundle = make_bundle(tmp_path)
    limits = config(cell_timeout_s=5, memory="256m")
    with Sandbox(limits, bundle.data_dir, bundle.versions_dir) as box:
        box.execute("x = 1")
        slow = box.execute("import time; time.sleep(30)")
        assert slow.lost == "timeout"
        assert "NameError" in box.execute("x").output
        hungry = box.execute("b = bytearray(600_000_000)\nfor i in range(0, len(b), 4096): b[i] = 1")
        assert hungry.lost == "oom" or "MemoryError" in hungry.output
        assert box.execute("1 + 1").output == "2\n"


@needs_image
def test_containers_are_removed(tmp_path):
    with Sandbox(config(), tmp_path, tmp_path) as box:
        box.execute("1")
        name = box.name

    def names(filter_):
        return subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}", "--filter", filter_],
                              capture_output=True, text=True, check=True).stdout.split()

    assert name not in names(f"label={LABEL}")


@needs_image
def test_installed_versions(tmp_path):
    with Sandbox(config(), tmp_path, tmp_path) as box:
        out = run(box, "import duckdb, numpy, pandas; "
                       "print(duckdb.__version__, numpy.__version__, pandas.__version__)")
    assert out == "1.4.4 2.2.6 2.3.3\n"


@needs_image
def test_duckdb_cross_table_and_native_reads_are_recorded(shared):
    box, _, _ = shared
    result = box.execute("""
import duckdb
print(duckdb.sql("select p.merchant from read_csv('/data/payments.csv') p "
                 "join read_json('/data/fees.json') f using (merchant) "
                 "where f.fee > 0.3 and p.is_fraud = 1").fetchall())
""")
    assert result.output == "[('alpha',)]\n", result.output
    assert sorted(result.paths_opened) == ["/data/fees.json", "/data/payments.csv"]
    assert result.versions_loaded == [] and not result.paths_incomplete
    child = box.execute("import os; os.system('cat /versions/v0.csv > /dev/null'); None")
    assert child.paths_opened == ["/versions/v0.csv"]
    assert box.execute("1").paths_opened == []


@needs_image
def test_duckdb_cannot_write_or_fetch_extensions(shared):
    box, _, _ = shared
    out = run(box, """
import duckdb
for q in ("copy (select 1) to '/data/x.csv'", "copy (select 1) to '/x.csv'",
          "install httpfs", "select * from read_csv('https://example.com/a.csv')"):
    try:
        duckdb.sql(q); print('OK', q)
    except duckdb.Error:
        print('refused')
duckdb.sql("copy (select 1 as a) to '/tmp/x.csv'")
print(duckdb.sql("select count(*) from '/tmp/x.csv'").fetchall())
""")
    assert out.splitlines() == ["refused"] * 4 + ["[(1,)]"]


@needs_image
def test_load_version_and_profile_use_the_reading_rules(tmp_path):
    data, versions = tmp_path / "data", tmp_path / "versions"
    data.mkdir(), versions.mkdir()
    text = "region,amount,code\nNA,1,007\nEast,2,008\n,3,009\nWest,abc,010\n"
    (data / "t.csv").write_text(text)
    (versions / "v0.csv").write_text(text)
    with Sandbox(config(), data, versions) as box:
        columns = {c["name"]: c for c in box.profile("/data/t.csv")["columns"]}
        assert columns["region"]["null_ratio"] == 0.25
        assert columns["amount"]["non_numeric_count"] == 1
        assert columns["amount"]["non_numeric_examples"] == ["abc"]
        assert "non_numeric_count" not in columns["code"]
        out = run(box, "df = load_version('v0')\n"
                       "print(df.region.tolist()[:2], df.code.tolist()[0], df.amount.tolist()[0])")
    assert out == "['NA', 'East'] 007 1\n"


@needs_image
def test_duckdb_prints_no_progress_bar(shared):
    box, _, _ = shared
    out = run(box, """
import duckdb
for c in (duckdb, duckdb.connect()):
    print(c.sql("select current_setting('enable_progress_bar')").fetchall())
""")
    assert out == "[(False,)]\n" * 2


@needs_image
def test_numpy_scalars_show_as_plain_numbers(shared):
    box, _, _ = shared
    out = run(box, """
import numpy as np, pandas as pd
print(pd.Series([10.0, 20.0]).sum(), [np.int64(3), np.float64(0.5)], np.bool_(True))
pd.Series([1, 2]).sum()
""")
    assert out == "30.0 [3, 0.5] True\n3\n"


@needs_image
def test_a_clearly_empty_result_gets_one_neutral_note(shared):
    box, _, _ = shared
    frame = "import pandas as pd\ndf = pd.DataFrame({'a': [1.0, 2.0], 'b': [None, None]})\n"
    assert "[note: entirely missing in the result: b]" in run(box, frame + "df")
    assert "[note: the result has no rows]" in run(box, frame + "df[df.a > 5]")
    assert "[note: the result has no rows]" in run(box, frame + "df[df.a > 5].a")
    assert "[note: every value of the result is missing]" in run(box, frame + "df.b")
    for quiet in ("df[['a']]", "df.a.sum()", "[]", "print(df[df.a > 5])"):
        assert "[note" not in run(box, frame + quiet)
