"""One task, one run: the minimal ReAct loop (T2).

The caller supplies the question, a frozen input manifest, the model client and
every limit. `clean_data` and retrieval do not exist yet, so both switches are
`force_off`. No guardrail is wired: answers are recorded as `unverified`.
"""
from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from . import citations, final_answer, prompt, run_header, shared_names, terminal, tools
from .budget import Budget, Limits, Prices
from .canon import canonical_json, sha256_file, sha256_json, sha256_text
from .protocol import RunProtocol
from .registry import TASK_DOC, ManifestError, materialize
from .sandbox.runner import FORMAL_IMAGE_ID, Sandbox, SandboxConfig, SandboxUnavailable
from .trace import Trace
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
    arm: str = "v2"
    trial: int = 1
    transforms: dict | None = None  # named by the manifest, see registry.materialize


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


@dataclass
class RunResult:
    directory: Path
    terminal: terminal.Terminal
    answer: dict | None
    cleaning_arm_invalid: bool = False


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
    return run_header.build(
        run_uid=run_uid, benchmark=task.benchmark, question_id=task.question_id,
        trial=task.trial, arm=task.arm, cleaner_mode="force_off", retrieval_mode="force_off",
        config_frozen=config.config_frozen, strict_mode=True, model=config.model,
        sampling_params=params, limits=asdict(config.limits), prices=asdict(config.prices),
        sandbox_image_id=config.sandbox_image_id, manifest_sha256=sha256_json(task.manifest),
        code=_code_identity(), glossary=glossary, cleaner_has_w5=False,
        roles=config.roles or {}, step_branch=config.limits.max_steps)


def run_task(task: Task, config: RunConfig, client, out_root, inputs_root=None) -> RunResult:
    """`inputs_root/run_uid` receives this run's input directory (2.7 #1); it
    must not exist yet. Default: inside the run directory."""
    run_uid = shared_names.new_run_uid()
    directory = Path(out_root) / run_uid
    directory.mkdir(parents=True, exist_ok=False)
    cap = config.limits.max_output_tokens
    if config.sampling_params.get("max_tokens", cap) != cap:
        raise ValueError("max_tokens must equal limits.max_output_tokens")
    params = {**config.sampling_params, "max_tokens": cap}
    header = _header(task, config, run_uid, params)
    (directory / "header.json").write_text(canonical_json(header), encoding="utf-8")
    trace = Trace(directory / "trace")
    try:
        result = _run(task, config, params, client, directory, run_uid, trace,
                      Path(inputs_root or directory / "inputs"))
    except (SandboxUnavailable, ManifestError) as exc:  # before the first model call
        state = terminal.resolve(environment="sandbox_unavailable"
                                 if isinstance(exc, SandboxUnavailable) else "input_changed")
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
    return result


def _run(task, config, params, client, directory, run_uid, trace, inputs_root) -> RunResult:
    bundle = materialize(task.manifest, task.source_root, inputs_root, run_uid, task.transforms)
    primary = bundle.primary
    if primary is not None and primary.suffix == ".csv":
        VersionStore(bundle.versions_dir, directory / "versions.jsonl",
                     bundle.registry).init(primary)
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
        messages = prompt.build(
            question=task.question, guidelines=task.guidelines, data_files=data_files,
            primary=primary.name if primary else None, documents=documents,
            inline_limit_chars=config.inline_doc_max_chars, glossary=task.glossary)
        run = RunProtocol(
            model=config.model, sampling_params=params,
            tools=[tools.PYTHON, tools.READ_DOCUMENT],
            handlers={"python": tools.python_handler(sandbox),
                      "read_document": tools.read_document_handler(
                          bundle.registry, config.doc_output_limit_chars)},
            budget=Budget(config.limits, config.prices), trace=trace,
            initial_messages=messages, output_limit_chars=config.output_limit_chars)
        while run.terminal is None:
            run.step(client)
    if bundle.registry.denials:
        trace.write_json("denials.json", bundle.registry.denials)
    if run.answer is not None:
        trace.write_json("citations.json", citations.check(trace.directory, run.answer))
    return RunResult(directory, run.terminal, run.answer, run.cleaning_arm_invalid)
