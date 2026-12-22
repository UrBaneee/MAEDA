"""A Data Cleaner stand-in with the response shapes of appendix V.1 and JJ.3.
It drops exact duplicate rows; it is not the Cleaner and decides nothing."""
import csv
import hashlib
import json
from pathlib import Path

from maeda_v2 import cleaner, shared_names
from maeda_v2.transport import TransportError

DIRTY = "region,revenue,units\nEast,10.0,1\nEast,10.0,1\nWest,,2\nWest,30.0,3\n"
RULE = {"rule_id": "sales_unit_price", "amount_column": "revenue", "quantity_column": "units",
        "group_by": ["region"], "reference": "group_median", "relative_tolerance": 0.5,
        "min_group_rows": 1, "min_consistent_share": 0.9}
BUILD = {"commit": "c0ffee", "dirty": False, "code_sha256": "ab" * 32}
HEALTH = {"status": "ok", "execution_contract_version": "2", "call_protocol_version": "1",
          "constraint_contract_version": "2", "strict_run_id": True,
          "rule_fallback_allowed": False, "quality_contract_version": "2",
          "cleaner_build": BUILD, "planner_config_fingerprint": "f" * 8}
USAGE = {"calls": 1, "prompt_tokens": 1000, "cached_prompt_tokens": 0, "completion_tokens": 100,
         "calls_without_usage": 0, "attempts_failed": 0, "models": ["planner"]}


def settings(**changes):
    data = {"planner_mode": "llm", "planning_budget_s": 30, "call_timeout_s": 5,
            "deadline_s": 20, "row_removal": ["exact_duplicate"], "unit_price_rules": [RULE],
            "prices": {"input": 1, "cached_input": 1, "output": 1},
            "unknown_call_prompt_tokens": 5000, "unknown_call_completion_tokens": 1000}
    return cleaner.Settings.from_dict({**data, **changes})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class StubCleaner:
    """`script[tool]` is a list of what to do on successive calls of that tool:
    "lost" (run it, lose the reply), "drop" (lose the request), a dict (reply
    with it) or a function of the normal reply that returns the reply."""

    def __init__(self, health=None, **script):
        self.health = health or HEALTH
        self.script = {k: list(v) for k, v in script.items()}
        self.calls, self.stored = [], {}

    def of(self, tool):
        return [a for t, a in self.calls if t == tool]

    def call(self, tool, arguments, timeout_s):
        self.calls.append((tool, json.loads(json.dumps(arguments))))
        if tool == "health":
            return dict(self.health)
        action = self.script.get(tool, []).pop(0) if self.script.get(tool) else None
        if action == "drop":
            raise TransportError("dropped")
        if isinstance(action, dict):
            return action
        reply = getattr(self, tool)(arguments)
        if action == "lost":
            raise TransportError("reply lost")
        return action(reply) if callable(action) else reply

    def _fingerprint(self, arguments):
        return cleaner.scope_fingerprint(arguments["intent"]["column_scope"]["columns"])

    def profile_dataset(self, arguments):
        return {"row_count": 4, "scope_fingerprint": self._fingerprint(arguments)}

    def validate_quality(self, arguments):
        return {"passed": True, "scope_fingerprint": self._fingerprint(arguments),
                "issues": []}

    def clean_dataset(self, arguments):
        run_id = arguments["run_id"]
        if run_id in self.stored:
            return {**self.stored[run_id], "replayed": True}
        root = Path(arguments["artifact_root"]) / run_id
        root.mkdir(parents=True)
        source = Path(arguments["dataset_path"])
        with source.open(newline="") as f:
            header, *rows = list(csv.reader(f))
        kept, removed, seen = [], [], {}
        for i, row in enumerate(rows):
            if tuple(row) in seen:
                removed.append({"input_row": i, "duplicate_of": seen[tuple(row)]})
            else:
                seen[tuple(row)] = i
                kept.append((i, row))
        out = root / "cleaned.csv"
        with out.open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([header, *(r for _, r in kept)])
        row_map = root / "row_map.json"
        row_map.write_text(json.dumps({"output_to_input": [i for i, _ in kept],
                                       "removed": removed}))
        constraints = arguments["intent"]["constraints"]
        writable = "revenue" in constraints["permissions"]["write_columns"]
        blank = sum(r[header.index("revenue")] == "" for _, r in kept) if "revenue" in header else 0
        steps = [
            {"step_id": "s1", "mcp_tool": "handle_missing", "mutates_dataset": True,
             "execution_status": "executed" if writable else "skipped",
             "skip_reason": None if writable else "other", "escalated_by": []},
            {"step_id": "s2", "mcp_tool": "deduplicate", "mutates_dataset": True,
             "execution_status": "executed", "skip_reason": None, "escalated_by": []},
            {"step_id": "s3", "mcp_tool": "handle_outliers", "mutates_dataset": True,
             "execution_status": "skipped", "skip_reason": "other", "escalated_by": []},
        ]
        report = {
            "constraint_contract_version": "2", "enforced": True, "number_conversion": [],
            "permissions": constraints["permissions"],
            "blocked": [{"step_id": "s3", "mcp_tool": "handle_outliers",
                         "effect": "step_skipped", "reason": "outlier_change_not_allowed",
                         "columns": ["revenue"]}],
            "rule_results": [{
                "rule_id": r["rule_id"], "status": "checked", "rows_checked": len(kept) - blank,
                "rows_unchecked": blank, "rows_flagged": 0, "rows_repaired": 0,
                "rows_filled": 0, "rows_blank": blank,
                "flags_path": str(root / "flags.json")} for r in constraints["unit_price_rules"]]}
        reply = {
            "call_protocol_version": "1", "request_sha256": "0" * 64, "replayed": False,
            "cleaner_build": self.health["cleaner_build"],
            "planner_config_fingerprint": self.health["planner_config_fingerprint"],
            "semantic_no_change": not removed,
            "row_map": {"path": str(row_map), "sha256": sha(row_map), "kind": "rows_removed"},
            "llm_usage": dict(USAGE), "execution_contract_version": "2",
            # the real server names its input when nothing changed
            "cleaned_path": str(out if removed else source), "input_sha256": sha(source),
            "output_sha256": sha(out if removed else source),
            "needs_review": False,
            "execution_plan": {"planner_mode_used": arguments["planner_mode"], "steps": steps},
            "scope_fingerprint": self._fingerprint(arguments),
            "constraint_enforcement": report,
        }
        self.stored[run_id] = reply
        return reply


def error(error_type, **extra):
    return {"error": True, "error_type": error_type, "message": "failed at /secret/path",
            **extra}


assert shared_names.CONSTRAINT_CONTRACT_VERSION == HEALTH["constraint_contract_version"]
