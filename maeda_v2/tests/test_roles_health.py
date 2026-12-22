import json
from pathlib import Path

import pytest

from maeda_v2 import health, roles, run_header

from .stub_model import call, serve
from .test_contracts import header_fields

ENTRY = {"model": "m", "base_url": "http://127.0.0.1:1/v1", "key_variable": "STUB_KEY",
         "sampling_params": {"temperature": 0}, "max_output_tokens": 100,
         "prices": {"input": 1, "cached_input": 0.5, "output": 2}}


def load(tmp_path, entry):
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"roles": {"react": entry}}))
    return roles.load(path)


def test_roles_are_recorded_without_keys(tmp_path):
    loaded = load(tmp_path, ENTRY)
    recorded = roles.record(loaded)
    assert recorded["react"] == ENTRY
    run_header.build(**header_fields(), roles=recorded)  # passes the secrets check
    with pytest.raises(RuntimeError, match="STUB_KEY"):
        roles.client(loaded["react"], {}, timeout_s=1)
    for bad in ({**ENTRY, "api_key": "x"}, {k: v for k, v in ENTRY.items() if k != "prices"}):
        with pytest.raises(TypeError if "api_key" in bad else KeyError):
            load(tmp_path, bad)


def test_role_client_uses_its_own_key(tmp_path):
    with serve(call("final_answer", {})) as (stub, seen):
        role = load(tmp_path, {**ENTRY, "base_url": stub.url.rsplit("/chat", 1)[0]})["react"]
        client = roles.client(role, {"STUB_KEY": "from-env"}, timeout_s=10)
        client.complete({"model": role.model, "messages": []})
    assert seen[0]["authorization"] == "Bearer from-env"


V2 = {"status": "ok", "execution_contract_version": "2", "call_protocol_version": "1",
      "constraint_contract_version": "2", "strict_run_id": True, "rule_fallback_allowed": False,
      "planner_config_fingerprint": "f",
      "cleaner_build": {"commit": "c", "dirty": False, "code_sha256": "s"}}
V1 = {"status": "ok", "quality_contract_version": "2"}


def test_health_of_both_cleaners():
    assert health.problems("v2", V2) == [] and health.problems("v1-best", V1) == []
    assert health.problems("v1-best", V2) and health.problems("v2", V1)
    for key in V2:
        assert health.problems("v2", {k: v for k, v in V2.items() if k != key}), key
    for key, value in (("execution_contract_version", "1"), ("strict_run_id", False),
                       ("constraint_contract_version", "1"),
                       ("rule_fallback_allowed", True), ("rule_fallback_allowed", 0.5),
                       ("cleaner_build", {"commit": "c"}), ("planner_config_fingerprint", "")):
        assert health.problems("v2", {**V2, key: value}), key


def test_service_environment_matches_what_the_check_requires():
    lines = (Path(health.__file__).parent / "cleaner_service.env").read_text().splitlines()
    env = dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))
    assert env == {"CLEANER_STRICT_RUN_ID": "1", "CLEANER_NO_RULE_FALLBACK": "1"}
