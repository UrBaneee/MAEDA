"""One task, one run: the minimal ReAct loop (T2).

The caller supplies the question, a frozen input manifest, the model client and
every limit. `cleaner_mode` is one of the three arms: `force_off` has no
`clean_data` tool, `force_on` asks for it first, `auto` leaves it to the agent.
`retrieval_mode` is the same for `search_documents` and `read_chunks`, which are
offered together. Without `checks` in the config no guardrail runs and answers are recorded as
`unverified`.
"""
from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from . import (citations, cleaner, final_answer, guard, health, prompt, run_header, shared_names,
               retrieval, terminal, tools)
from .budget import Budget, Limits, Prices
from .canon import canonical_json, sha256_file, sha256_json, sha256_text
from .protocol import RunProtocol
from .registry import CLEANED_VERSION, TASK_DATA, TASK_DOC, ManifestError, materialize
from .sandbox.runner import FORMAL_IMAGE_ID, Sandbox, SandboxConfig, SandboxUnavailable
from .trace import Trace
from .transport import ToolCallError, TransportError
from .versions import VersionStore

_PACKAGE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Task:
    benchmark: str
    question_id: str
    question: str
    manifest: dict
    source_root: Path
    guidelines: str = ""
    glossary: str | None = None  # None: stated to the model as missing
    glossary_entries: list | None = None  # the same glossary as the Cleaner reads it
    arm: str = "v2"
    trial: int = 1
    transforms: dict | None = None  # named by the manifest, see registry.materialize
    empty_answer_ok: bool = False  # the task asks for "" in some case (2.7 #103)


@dataclass(frozen=True)
class RunConfig:
    model: str
    sampling_params: dict
    prices: Prices
    limits: Limits
    output_limit_chars: int
    doc_output_limit_chars: int
    inline_doc_max_chars: int
    cell_timeout_s: float
    config_frozen: bool = False
    sandbox_image_id: str = FORMAL_IMAGE_ID
    roles: dict | None = None  # `roles.record(...)`, for the header
    cleaner_mode: str = "force_off"
    cleaner: cleaner.Settings | None = None  # required unless force_off
    cleaner_transport: object = None  # has `call(tool, arguments, timeout_s)`
    retrieval_mode: str = "force_off"
    retrieval: retrieval.Settings | None = None  # required unless force_off
    retrieval_transport: object = None
    checks: guard.Checks | None = None  # the guardrail's code checks
    judge: guard.Judge | None = None  # its judge of the wording; needs `checks`


class CleanerUnhealthy(RuntimeError):
    pass


def _cleaner_health(config: RunConfig) -> dict:
    """Asked before the first paid model call (S15, K12)."""
    try:
        answer = config.cleaner_transport.call("health", {}, config.cleaner.call_timeout_s)
    except (TransportError, ToolCallError) as exc:
        raise CleanerUnhealthy(f"no health answer: {exc}") from exc
    problems = health.problems("v2", answer)
    if "quality_contract_version" not in answer:
        problems.append("missing key quality_contract_version")
    if problems:
        raise CleanerUnhealthy("; ".join(problems))
    return answer


@dataclass
class RunResult:
    directory: Path
    terminal: terminal.Terminal
    answer: dict | None
    cleaning_arm_invalid: bool = False
    guard: object = None  # for `branch.fork`


def _guard(task: Task, config: RunConfig):
    if config.checks is None:
        if config.judge is not None:
            raise ValueError("a guardrail judge needs the code checks")
        return None
    return guard.Guard(config.checks, task.question, config.judge)


def _code_identity() -> dict:
    files = sorted(p for p in _PACKAGE.rglob("*")
                   if p.is_file() and p.suffix in (".py", ".lock", "")
                   and "tests" not in p.parts and "__pycache__" not in p.parts)
    digest = sha256_json({str(p.relative_to(_PACKAGE)): sha256_file(p) for p in files})

    def git(*args):
        done = subprocess.run(["git", "-C", str(_PACKAGE), *args], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else None

    changes = git("status", "--porcelain", "--", ".")
    return {"maeda_v2_sha256": digest, "commit": git("rev-parse", "HEAD"),
            "dirty": None if changes is None else bool(changes)}


def _header(task: Task, config: RunConfig, run_uid: str, params: dict) -> dict:
    glossary = ({"status": "missing"} if task.glossary is None
                else {"status": "loaded", "sha256": sha256_text(task.glossary)})
    services = ({} if config.cleaner_mode == "force_off"
                else {"cleaner_settings": config.cleaner.record()})
    if config.retrieval_mode != "force_off":
        services["retrieval_settings"] = config.retrieval.record()
    return run_header.build(
        run_uid=run_uid, benchmark=task.benchmark, question_id=task.question_id,
        trial=task.trial, arm=task.arm, cleaner_mode=config.cleaner_mode,
        retrieval_mode=config.retrieval_mode, **services,
        config_frozen=config.config_frozen, strict_mode=True, model=config.model,
        sampling_params=params, limits=asdict(config.limits), prices=config.prices.record(),
        sandbox_image_id=config.sandbox_image_id, manifest_sha256=sha256_json(task.manifest),
        code=_code_identity(), glossary=glossary, cleaner_has_w5=False,
        system_prompt_sha256=sha256_text(prompt.system(config.checks is not None)),
        roles=config.roles or {}, step_branch=config.limits.max_steps,
        **({"empty_answer_ok": True} if task.empty_answer_ok else {}),
        **({} if config.checks is None
           else {"guardrail": guard.record(config.checks, config.judge)}))


def run_task(task: Task, config: RunConfig, client, out_root, inputs_root=None) -> RunResult:
    """`inputs_root/run_uid` receives this run's input directory (2.7 #1); it
    must not exist yet. Default: inside the run directory."""
    run_uid = shared_names.new_run_uid()
    directory = Path(out_root) / run_uid
    directory.mkdir(parents=True, exist_ok=False)
    cap = config.limits.max_output_tokens
    if config.sampling_params.get("max_tokens", cap) != cap:
        raise ValueError("max_tokens must equal limits.max_output_tokens")
    if config.cleaner_mode != "force_off" and \
            (task.glossary is None) != (task.glossary_entries is None):
        raise ValueError("the agent and the Cleaner must get the same glossary")
    if config.cleaner_mode not in cleaner.MODES:
        raise ValueError(f"cleaner_mode must be one of {cleaner.MODES}")
    if config.cleaner_mode != "force_off" and \
            (config.cleaner is None or config.cleaner_transport is None):
        raise ValueError("a run with clean_data needs cleaner settings and a transport")
    if config.retrieval_mode not in retrieval.MODES:
        raise ValueError(f"retrieval_mode must be one of {retrieval.MODES}")
    if config.retrieval_mode != "force_off" and \
            (config.retrieval is None or config.retrieval_transport is None):
        raise ValueError("a run with retrieval needs retrieval settings and a transport")
    if config.cleaner_mode == config.retrieval_mode == "force_on":
        raise ValueError("only one tool can be asked for first")
    params = {**config.sampling_params, "max_tokens": cap}
    checked = _guard(task, config)
    header = _header(task, config, run_uid, params)
    (directory / "header.json").write_text(canonical_json(header), encoding="utf-8")
    trace = Trace(directory / "trace")
    try:
        result = _run(task, config, params, client, directory, run_uid, trace,
                      Path(inputs_root or directory / "inputs"), checked)
    except (SandboxUnavailable, ManifestError, CleanerUnhealthy) as exc:
        # before the first model call
        state = terminal.resolve(environment={
            SandboxUnavailable: "sandbox_unavailable", CleanerUnhealthy: "cleaner_unhealthy",
        }.get(type(exc), "input_changed"))
        trace.write_json("result.json", {"terminal": state.as_dict(), "answer": None,
                                         "error": f"{type(exc).__name__}: {exc}"[:500]})
        result = RunResult(directory, state, None)
    scored = None if result.answer is None else final_answer.scoring_view(result.answer)
    (directory / "scoring.json").write_text(canonical_json({
        "run_uid": run_uid, "benchmark": task.benchmark, "question_id": task.question_id,
        "trial": task.trial, "arm": task.arm, "step_branch": config.limits.max_steps,
        "terminal": result.terminal.as_dict(),
        "cleaning_arm_invalid": result.cleaning_arm_invalid,
        "answer": scored}), encoding="utf-8")
    result.guard = checked
    return result


def _run(task, config, params, client, directory, run_uid, trace, inputs_root,
         checked) -> RunResult:
    bundle = materialize(task.manifest, task.source_root, inputs_root, run_uid, task.transforms)
    primary = bundle.primary
    store = None
    if primary is not None and primary.suffix == ".csv":
        store = VersionStore(bundle.versions_dir, directory / "versions.jsonl", bundle.registry)
        store.init(primary)
    if checked is not None:  # the same guard serves the branches of this run
        checked.data_files = lambda: {
            x for r in bundle.registry.listing() if r["kind"] in (TASK_DATA, CLEANED_VERSION)
            for x in (r["name"], r["resource_id"])
        } | {v["version_id"] for v in (store.versions if store else [])}
    budget = Budget(config.limits, config.prices)
    offered, handlers = [], {}
    if config.cleaner_mode != "force_off" and store is None:
        if config.cleaner_mode == "force_on":
            raise ValueError("force_on needs a primary CSV table")
    elif config.cleaner_mode != "force_off":
        answered = _cleaner_health(config)
        (directory / "cleaner_health.json").write_text(canonical_json(answered), encoding="utf-8")
        session = cleaner.CleaningSession(
            config.cleaner, config.cleaner_transport, run_uid=run_uid,
            artifact_root=directory / "cleaner", store=store, budget=budget, health=answered,
            glossary=task.glossary_entries)
        offered.append(cleaner.CLEAN_DATA)
        handlers[cleaner.TOOL_NAME] = session.handler
    if config.retrieval_mode != "force_off":
        found = retrieval.RetrievalSession(
            config.retrieval, config.retrieval_transport, run_uid=run_uid, budget=budget)
        offered += [retrieval.SEARCH_DOCUMENTS, retrieval.READ_CHUNKS]
        handlers[retrieval.SEARCH] = found.search_handler
        handlers[retrieval.READ] = found.read_handler
    sandbox_config = SandboxConfig(image_id=config.sandbox_image_id,
                                   cell_timeout_s=config.cell_timeout_s)
    with Sandbox(sandbox_config, bundle.data_dir, bundle.versions_dir) as sandbox:
        data_files = []
        for path in sorted(bundle.data_dir.iterdir()):
            if path.suffix == ".csv":
                data_files.append({"name": path.name,
                                   "profile": sandbox.profile(f"/data/{path.name}")})
            else:
                data_files.append({"name": path.name, "bytes": path.stat().st_size})
        documents = [{**item, "text": bundle.registry.read_document(item["resource_id"])}
                     for item in bundle.registry.listing() if item["kind"] == TASK_DOC]
        given = prompt.inline_documents(documents, config.inline_doc_max_chars)
        if given:  # the guard counts these as read (2.7 #106)
            trace.write_json("given_documents.json", given)
        messages = prompt.build(
            question=task.question, guidelines=task.guidelines, data_files=data_files,
            primary=primary.name if primary else None, documents=documents,
            inline_limit_chars=config.inline_doc_max_chars, glossary=task.glossary,
            checked=config.checks is not None)
        run = RunProtocol(
            model=config.model, sampling_params=params,
            tools=[tools.PYTHON, tools.READ_DOCUMENT, *offered],
            handlers={"python": tools.python_handler(sandbox),
                      "read_document": tools.read_document_handler(
                          bundle.registry, config.doc_output_limit_chars), **handlers},
            budget=budget, trace=trace,
            guardrail=None if config.checks is None
            else checked.bound(trace, budget),
            initial_messages=messages, output_limit_chars=config.output_limit_chars,
            empty_answer_ok=task.empty_answer_ok,
            first_tool=cleaner.TOOL_NAME if config.cleaner_mode == "force_on" else
            retrieval.SEARCH if config.retrieval_mode == "force_on" else None)
        while run.terminal is None:
            run.step(client)
    if bundle.registry.denials:
        trace.write_json("denials.json", bundle.registry.denials)
    if run.answer is not None:
        trace.write_json("citations.json", citations.check(trace.directory, run.answer))
    return RunResult(directory, run.terminal, run.answer, run.cleaning_arm_invalid)
