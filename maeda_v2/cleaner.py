"""The `clean_data` tool: MAEDA's side of the Data Cleaner (T4).

Contracts: appendix V.1 with CC.1 (call protocol 1), J.3 (execution contract 2),
JJ.3 (constraint contract 2). One logical call is profile, clean, profile again
and validate, all with the same intent. The planner mode is fixed by the
configuration and a planning failure is reported as it is: there is no rule
fallback. A call whose reply was lost is re-sent under the same run id, which the
Cleaner's strict mode replays; nothing unknown is ever published.

The lists in `shared_names` are what replies are checked against.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from . import shared_names as names
from .budget import Budget, Prices
from .canon import canonical_json, sha256_file
from .protocol import ToolOutcome
from .transport import ToolCallError, TransportError
from .versions import VersionStore

TOOL_NAME = "clean_data"
MODES = ("force_off", "force_on", "auto")
ROLES = ("metric", "dimension", "time", "filter")
QUERY_TYPES = ("descriptive", "diagnostic", "predictive", "comparative", "exploratory")
GLOSSARY_KEYS = ("column", "meaning", "unit", "value_semantics", "notes")  # U.2
EXECUTION_STATUSES = ("executed", "skipped", "failed", "unknown")
SKIP_REASONS = ("confidence_gate", "dependency_not_met", "other")
BACKOFF_S = (1.0, 2.0, 4.0, 8.0)

# The same text for `force_on` and `auto` (2.6 (d)).
CLEAN_DATA = {"type": "function", "function": {
    "name": TOOL_NAME,
    "description": (
        "Run the data cleaner on the current version of the primary table. It may create a new "
        "version; earlier versions stay as they are. List the columns your analysis uses with "
        "their role, and the columns the cleaner may change."),
    "parameters": {
        "type": "object", "additionalProperties": False,
        "required": ["columns", "write_columns"],
        "properties": {
            "columns": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["name", "role"],
                "properties": {"name": {"type": "string"},
                               "role": {"type": "string", "enum": list(ROLES)}}}},
            "write_columns": {"type": "array", "items": {"type": "string"},
                              "description": "Subset of columns. Empty: change no value."},
            "query_type": {"type": "string", "enum": list(QUERY_TYPES)},
        }}}}


@dataclass(frozen=True)
class Settings:
    """Run configuration of the Cleaner side; nothing here is chosen by the agent."""
    planner_mode: str  # "llm" or "rule"; never switched
    planning_budget_s: float
    call_timeout_s: float
    deadline_s: float  # for re-sending a clean call whose reply was lost
    row_removal: tuple
    unit_price_rules: tuple  # sent only when their columns are all in the data
    prices: Prices  # of the planner model
    unknown_call_prompt_tokens: int  # charged, marked estimated, when usage is missing
    unknown_call_completion_tokens: int

    def __post_init__(self):
        if self.planner_mode not in ("llm", "rule"):
            raise ValueError("planner_mode must be 'llm' or 'rule'")
        if set(self.row_removal) - set(names.ROW_REMOVAL_KINDS):
            raise ValueError("unknown row removal kind")
        for rule in self.unit_price_rules:
            if set(rule) != set(names.UNIT_PRICE_RULE_KEYS):
                raise ValueError("a unit-price rule has the keys of K2 and no other")

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        return cls(**{**data, "prices": Prices(**data["prices"]),
                      "row_removal": tuple(data["row_removal"]),
                      "unit_price_rules": tuple(data["unit_price_rules"])})

    def record(self) -> dict:
        return {"planner_mode": self.planner_mode, "row_removal": list(self.row_removal),
                "unit_price_rules": list(self.unit_price_rules),
                "planning_budget_s": self.planning_budget_s}


def scope_fingerprint(columns: list) -> str:
    """Appendix U.3, computed on our side and compared with every reply."""
    payload = json.dumps(sorted(columns), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class _Stop(Exception):
    """A logical call that ends without a version."""

    def __init__(self, outcome: str, code: str, message: str, detail: str | None = None):
        super().__init__(message)
        self.outcome, self.code, self.message, self.detail = outcome, code, message, detail


class CleaningSession:
    """One run's cleaning calls. `health` is the answer checked before the first
    paid model call."""

    def __init__(self, settings: Settings, transport, *, run_uid: str, artifact_root,
                 store: VersionStore, budget: Budget, health: dict,
                 glossary: list | None = None, sleep=time.sleep, clock=time.monotonic):
        self.glossary = glossary or []
        self.settings, self.transport, self.run_uid = settings, transport, run_uid
        self.artifact_root = Path(artifact_root).resolve()
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self.store, self.budget, self.health = store, budget, health
        self.sleep, self.clock = sleep, clock
        self.seq = 0
        self._cache: dict = {}
        self._charged: set = set()

    # ------------------------------------------------------------ arguments
    def _header(self) -> list:
        path = self.store.versions_dir / f"{self.store.current['version_id']}.csv"
        with path.open(newline="", encoding="utf-8-sig") as f:
            return next(csv.reader(f), [])

    def _check_arguments(self, args: dict) -> str | None:
        if set(args) - {"columns", "write_columns", "query_type"} or \
                not {"columns", "write_columns"} <= set(args):
            return "expected columns, write_columns and optionally query_type"
        columns, write = args["columns"], args["write_columns"]
        if not isinstance(columns, list) or not columns or not all(
                isinstance(c, dict) and set(c) == {"name", "role"}
                and isinstance(c["name"], str) and c["role"] in ROLES for c in columns):
            return f"columns: a non-empty list of {{name, role}}, role one of {list(ROLES)}"
        listed = [c["name"] for c in columns]
        header = self._header()
        unknown = [n for n in listed if n not in header]
        if unknown or len(set(listed)) != len(listed):
            return f"columns must be distinct names of the table {header}; wrong: {unknown}"
        if not isinstance(write, list) or not all(isinstance(n, str) for n in write) \
                or set(write) - set(listed) or len(set(write)) != len(write):
            return "write_columns must be distinct names taken from columns"
        if args.get("query_type", "exploratory") not in QUERY_TYPES:
            return f"query_type must be one of {list(QUERY_TYPES)}"
        return None

    def intent(self, args: dict, dataset_path: str) -> dict:
        header = self._header()
        columns = [c["name"] for c in args["columns"]]
        rules = [r for r in self.settings.unit_price_rules
                 if {r["amount_column"], r["quantity_column"], *r["group_by"]} <= set(header)]
        return {
            "intent_contract_version": "1", "dataset_path": dataset_path, "detected_issues": [],
            "analysis": {
                "query_type": args.get("query_type", "exploratory"),
                "resolution_status": "full", "unresolved_mentions": [],
                "resolved_columns": [{"name": c["name"], "role": c["role"],
                                      "matched_from": c["name"], "match": "exact"}
                                     for c in args["columns"]]},
            "column_scope": {"columns": columns, "profiling": "restrict", "mutation": "advisory"},
            **self._glossary(header),
            names.CONSTRAINTS_KEY: {
                "constraint_contract_version": names.CONSTRAINT_CONTRACT_VERSION,
                "permissions": {"write_columns": list(args["write_columns"]),
                                "row_removal": list(self.settings.row_removal),
                                "schema_change": False},
                "unit_price_rules": [dict(r) for r in rules]},
        }

    def _glossary(self, header: list) -> dict:
        """The entries whose column the table has; coverage is over its columns."""
        entries = [{k: e[k] for k in GLOSSARY_KEYS if k in e}
                   for e in self.glossary if e.get("column") in header]
        covered = {e["column"] for e in entries}
        coverage = ("absent" if not covered else
                    "full" if covered >= set(header) else "partial")
        return {"glossary": entries, "glossary_coverage": coverage}

    # ---------------------------------------------------------------- calls
    def _charge(self, run_id: str, usage: dict | None, lost: bool = False) -> None:
        """Each child run id is charged once, whatever is replayed (S9)."""
        if run_id in self._charged:
            return
        s = self.settings
        if usage is None:
            if not lost or s.planner_mode != "llm":
                return
            calls_missing, prompt, completion, cached = 1, 0, 0, 0
        else:
            calls_missing = usage.get("calls_without_usage") or 0
            prompt = usage.get("prompt_tokens") or 0
            completion = usage.get("completion_tokens") or 0
            cached = usage.get("cached_prompt_tokens") or 0
            if not usage.get("calls"):
                return
        self._charged.add(run_id)
        prompt += calls_missing * s.unknown_call_prompt_tokens
        completion += calls_missing * s.unknown_call_completion_tokens
        self.budget.charge_external(prompt, cached, completion, s.prices,
                                    estimated=bool(calls_missing), source="cleaner")

    def _refused(self, reply: dict) -> _Stop:
        code, message = str(reply.get("error_type")), str(reply.get("message", ""))[:500]
        if code == names.ERR_PLANNING_FAILED:
            reason = reply.get("reason")
            reason = reason if reason in names.PLANNING_FAILED_REASONS else "unspecified"
            return _Stop("failed", code, f"the cleaner could not make a plan ({reason})")
        if code in (names.ERR_RUN_ID_IN_USE, names.ERR_PATH_NOT_ALLOWED,
                    names.ERR_INVALID_CONSTRAINTS, names.ERR_PERMISSION_VIOLATION):
            return _Stop("failed", code, f"the cleaner refused the call ({code})")
        if code == names.ERR_RUN_INCOMPLETE:
            return _Stop("unknown", code, "an earlier attempt of this call did not finish")
        # Its messages may carry host paths: they stay in the record.
        return _Stop("failed", "cleaner_error", "the cleaner failed", detail=message)

    def _call(self, tool: str, run_id: str, arguments: dict) -> dict:
        """A read-only child call: one attempt."""
        try:
            reply = self.transport.call(
                tool, {**arguments, "run_id": run_id, "artifact_root": str(self.artifact_root)},
                self.settings.call_timeout_s)
        except ToolCallError as exc:
            raise _Stop("failed", "contract_violation",
                        "the cleaner rejected the request") from exc
        except TransportError as exc:
            raise _Stop("failed", "connection", "the cleaner did not answer") from exc
        if reply.get("error"):
            raise self._refused(reply)
        return reply

    def _clean(self, run_id: str, arguments: dict) -> dict:
        """`clean_dataset`, the call with effects. A lost reply is recovered by
        sending the same request again (S2, S3, S5), until the deadline."""
        end = self.clock() + self.settings.deadline_s
        attempt = 0
        while True:
            remaining = end - self.clock()
            budget_s = self.settings.planning_budget_s if attempt == 0 else max(
                0.0, min(self.settings.planning_budget_s, remaining))
            try:
                reply = self.transport.call(
                    "clean_dataset",
                    {**arguments, "run_id": run_id, "artifact_root": str(self.artifact_root),
                     names.PLANNING_BUDGET_PARAM: budget_s},
                    self.settings.call_timeout_s)
            except ToolCallError as exc:
                raise _Stop("failed", "contract_violation",
                            "the cleaner rejected the request") from exc
            except TransportError:
                reply = None
            if reply is not None:
                if reply.get("llm_usage") is not None:
                    self._charge(run_id, reply["llm_usage"])
                if not reply.get("error"):
                    return reply
                if reply.get("error_type") != names.ERR_RUN_IN_PROGRESS:
                    raise self._refused(reply)
            wait = BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)]
            attempt += 1
            if self.clock() + wait >= end:
                self._charge(run_id, None, lost=True)
                raise _Stop("unknown", "cleaning_outcome_unknown",
                            "no answer from the cleaner in time")
            self.sleep(wait)

    # ------------------------------------------------------------- checking
    def _violation(self, what: str) -> _Stop:
        return _Stop("failed", "contract_violation", what)

    def _fingerprint(self, reply: dict, columns: list) -> None:
        if reply.get("scope_fingerprint") != scope_fingerprint(columns):
            raise self._violation("scope_fingerprint differs from the intent sent")

    def _check_reply(self, reply: dict, columns: list) -> None:
        missing = [k for k in (*names.RESPONSE_KEYS, "execution_contract_version",
                               "cleaned_path", "input_sha256", "output_sha256",
                               "execution_plan", "needs_review") if k not in reply]
        if missing:
            raise self._violation(f"the reply lacks {missing}")
        if reply["call_protocol_version"] != names.CALL_PROTOCOL_VERSION \
                or reply["execution_contract_version"] != names.EXECUTION_CONTRACT_VERSION:
            raise self._violation("unexpected contract version")
        for key in ("cleaner_build", "planner_config_fingerprint"):
            if reply[key] != self.health[key]:
                raise self._violation(f"{key} differs from health (S15)")
        plan = reply["execution_plan"]
        if plan.get("planner_mode_used") != self.settings.planner_mode:
            raise self._violation("the planner mode used is not the one configured")
        for step in plan.get("steps", []):
            if "execution_status" not in step or "skip_reason" not in step \
                    or step["execution_status"] not in EXECUTION_STATUSES \
                    or step["skip_reason"] not in (*SKIP_REASONS, None):
                raise self._violation("a step lacks a known status (H9)")
        self._fingerprint(reply, columns)

    def _check_enforcement(self, reply: dict, constraints: dict) -> dict:
        """K13: anything short of this and the version before the call stays."""
        report = reply.get(names.ENFORCEMENT_KEY)
        bad = None
        if not isinstance(report, dict) or set(names.ENFORCEMENT_KEYS) - set(report):
            bad = "no enforcement report"
        elif report["enforced"] is not True:
            bad = "permissions not enforced"
        elif report["constraint_contract_version"] != names.CONSTRAINT_CONTRACT_VERSION:
            bad = "other constraint contract version"
        elif report["permissions"] != constraints["permissions"]:
            bad = "permissions differ from those sent"
        else:
            results = {r.get("rule_id"): r for r in report["rule_results"]}
            for rule in constraints["unit_price_rules"]:
                result = results.get(rule["rule_id"])
                if result is None or set(names.RULE_RESULT_KEYS) - set(result):
                    bad = f"no complete result for rule {rule['rule_id']}"
            counted = report["number_conversion"]
            if not isinstance(counted, list) or not all(
                    isinstance(c, dict) and set(c) == set(names.NUMBER_CONVERSION_KEYS)
                    and isinstance(c["column"], str)
                    and all(type(c[k]) is int and c[k] >= 0
                            for k in names.NUMBER_CONVERSION_KEYS[1:]) for c in counted):
                bad = "malformed number_conversion"
        if bad:
            raise _Stop("failed", "cleaning_not_adopted", f"result not adopted: {bad}")
        return report

    def _artifact(self, reply: dict, run_id: str) -> Path:
        path = Path(reply["cleaned_path"]).resolve()
        # When no step changed anything the Cleaner names its input.
        sent = (self.store.versions_dir /
                f"{self.store.current['version_id']}.csv").resolve()
        unchanged = path == sent and reply["semantic_no_change"] is True
        if not unchanged and (not path.is_relative_to(self.artifact_root / run_id)
                              or path.suffix != ".csv" or not path.is_file()):
            raise self._violation("cleaned_path is not a CSV of this call")
        if sha256_file(path) != reply["output_sha256"]:
            raise self._violation("output_sha256 does not match the file")
        if reply["input_sha256"] != self.store.current["content_sha256"]:
            raise self._violation("input_sha256 is not that of the version sent")
        return path

    def _row_map(self, reply: dict) -> dict:
        """A missing or wrong row map does not stop publication; it is counted."""
        entry = reply.get("row_map")
        if not entry:
            return {"status": "none"}
        path = Path(str(entry.get("path")))
        if not path.is_file():
            return {"status": "missing", **entry}
        status = "verified" if sha256_file(path) == entry.get("sha256") else "mismatch"
        return {"status": status, **entry}

    # ----------------------------------------------------------------- tool
    def handler(self, args: dict) -> ToolOutcome:
        problem = self._check_arguments(args)
        if problem:
            return ToolOutcome(f"Error (invalid_arguments): {problem}",
                               error_code="invalid_arguments")
        self.seq += 1
        parent = names.clean_call_id(self.run_uid, self.seq)
        version = self.store.current
        dataset = str(self.store.versions_dir.resolve() / f"{version['version_id']}.csv")
        intent = self.intent(args, dataset)
        record = {"clean_call_id": parent, "input_version_id": version["version_id"],
                  "intent": intent, "cleaner_run_ids": []}
        try:
            return self._logical(parent, intent, dataset, record)
        except _Stop as stop:
            self.store.record_clean_call(clean_call_id=parent, outcome=stop.outcome,
                                         step=self.budget.steps)
            record.update(outcome=stop.outcome, message=stop.message, detail=stop.detail)
            current = self.store.current["version_id"]
            return ToolOutcome(
                f"Error ({stop.code}): {stop.message}. "
                f"Nothing was changed; the current version is still {current}.",
                error_code=stop.code, record=record)

    def _cache_key(self, intent: dict) -> str | None:
        build = self.health["cleaner_build"]
        if build.get("dirty") is not False:
            return None
        return names.cache_key(
            input_sha256=self.store.current["content_sha256"],
            input_name=f"{self.store.current['version_id']}.csv", intent=intent,
            planner_mode=self.settings.planner_mode, max_rounds=1,
            quality_contract_version=self.health["quality_contract_version"],
            cleaner_build=build,
            planner_config_fingerprint=self.health["planner_config_fingerprint"])

    def _logical(self, parent: str, intent: dict, dataset: str, record: dict) -> ToolOutcome:
        key = self._cache_key(intent)
        hit = self._cache.get(key) if key else None
        if hit is not None:
            return self._finish(parent, hit, record, cache_hit=True)
        columns = intent["column_scope"]["columns"]
        child = {op: names.child_run_id(parent, op) for op in names.CHILD_TOOLS}
        same = {"dataset_path": dataset, "intent": intent}

        record["cleaner_run_ids"].append(child["profile"])
        self._fingerprint(self._call(names.CHILD_TOOLS["profile"], child["profile"], same),
                          columns)
        record["cleaner_run_ids"].append(child["clean"])
        reply = self._clean(child["clean"], {**same, "planner_mode": self.settings.planner_mode,
                                             "max_rounds": 1})
        self._check_reply(reply, columns)
        report = self._check_enforcement(reply, intent[names.CONSTRAINTS_KEY])
        artifact = self._artifact(reply, child["clean"])
        after = {"dataset_path": str(artifact), "intent": intent}
        for op in ("reprofile", "validate"):
            record["cleaner_run_ids"].append(child[op])
            checked = self._call(names.CHILD_TOOLS[op], child[op], after)
            self._fingerprint(checked, columns)
        result = {"clean_call_id": parent, "reply": reply, "report": report,
                  "artifact": artifact, "validate": checked, "row_map": self._row_map(reply)}
        if key:
            self._cache[key] = result
        return self._finish(parent, result, record, cache_hit=False)

    def _finish(self, parent: str, result: dict, record: dict, *, cache_hit: bool) -> ToolOutcome:
        reply, report, row_map = result["reply"], result["report"], result["row_map"]
        outcome = "no_change" if reply["semantic_no_change"] is True else "published"
        before = self.store.current
        cleaner = {
            "cache_hit": cache_hit,
            "source_clean_call_id": result["clean_call_id"] if cache_hit else None,
            "cleaner_run_ids": record["cleaner_run_ids"],
            "cleaner_build": reply["cleaner_build"],
            "planner_config_fingerprint": reply["planner_config_fingerprint"],
            "execution_contract_version": reply["execution_contract_version"],
            "bytes_identical": reply["input_sha256"] == reply["output_sha256"],
            "semantic_no_change": reply["semantic_no_change"],
            "row_map_sha256": row_map.get("sha256") if row_map["status"] == "verified" else None,
        }
        self.store.record_clean_call(
            clean_call_id=parent, outcome=outcome, step=self.budget.steps,
            cleaned_path=result["artifact"] if outcome == "published" else None, cleaner=cleaner)
        record.update(outcome=outcome, cache_hit=cache_hit, row_map=row_map,
                      needs_review=reply["needs_review"],
                      execution_plan=reply["execution_plan"], constraint_enforcement=report,
                      validate=result["validate"], llm_usage=reply.get("llm_usage"))
        return ToolOutcome(render(reply, report, before, self.store.current, outcome),
                           record=json.loads(canonical_json(record)))


def render(reply: dict, report: dict, before: dict, after: dict, outcome: str) -> str:
    """What the agent is told: no host paths, no operational fields."""
    lines = []
    if outcome == "published":
        lines.append(f"New data version {after['version_id']} (from {before['version_id']}): "
                     f"rows {before['rows']} -> {after['rows']}.")
    else:
        lines.append(f"No change: the current version is still {before['version_id']}.")
    blocked: dict = {}
    for item in report["blocked"]:
        columns = ", ".join(item["columns"])
        what = "not allowed" if item["effect"] == "step_skipped" else "left out"
        blocked.setdefault(item["step_id"], []).append(
            f"{what}: {item['reason']}" + (f" [{columns}]" if columns else ""))
    lines.append("Steps:")
    for step in reply["execution_plan"].get("steps", []):
        if not step.get("mutates_dataset"):
            continue
        status = step["execution_status"]
        if status == "skipped":
            status = f"not run ({step['skip_reason']})"
        elif status == "executed" and {"impact_threshold", "nan_threshold"} & set(
                step.get("escalated_by") or []):
            status = "executed, large impact"
        notes = "; ".join(blocked.get(step.get("step_id"), []))
        lines.append(f"- {step['mcp_tool']}: {status}" + (f"; {notes}" if notes else ""))
    lines.append(f"needs_review: {'true' if reply['needs_review'] else 'false'}")
    for rule in report["rule_results"]:
        lines.append(
            f"Unit-price rule {rule['rule_id']} ({rule['status']}), this call: "
            f"{rule['rows_filled']} rows filled with an estimate (quantity x reference unit "
            f"price; estimates, not recorded values), {rule['rows_blank']} rows still blank, "
            f"{rule['rows_flagged']} rows inconsistent with the rule, "
            f"{rule['rows_repaired']} amounts repaired (the new values are inferred from the "
            "unit-price rule, not recorded values).")
    for count in report["number_conversion"]:
        lines.append(
            f"Column {count['column']}, this call: {count['converted']} cells written as text "
            f"were turned into numbers, {count['blanked']} placeholder words were blanked (some "
            f"may since have been filled), {count['unresolved']} cells could not be read as one "
            f"number and were not converted, {count['unconverted']} cells still hold a number or "
            "a placeholder written as text.")
    if outcome == "published":
        lines.append("Variables already loaded do not change; use "
                     f"load_version('{after['version_id']}').")
    return "\n".join(lines)
