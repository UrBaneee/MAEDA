"""One locked-down container per run. There is no host execution fallback."""
from __future__ import annotations

import json
import os
import selectors
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

LABEL = "maeda_v2_sandbox"
# maeda-v2-sandbox:1, built from ./Dockerfile on the V2 machine (linux/arm64).
# A rebuild gives a new ID: change it here and rerun the isolation tests.
FORMAL_IMAGE_ID = "sha256:8cdf8539d9ec248e2a136a74dcf96f8d76d797ba11bddb7059e58fa5b25fa81a"
_DRIVER = "\n".join(Path(__file__).with_name(name).read_text(encoding="utf-8")
                    for name in ("reading.py", "driver.py"))
_MAX_REPLY_BYTES = 16_000_000


class SandboxUnavailable(Exception):
    """Docker or the pinned image is not usable: `environment_error`."""


class _Lost(Exception):
    def __init__(self, cause: str):
        super().__init__(cause)
        self.cause = cause


@dataclass(frozen=True)
class SandboxConfig:
    image_id: str  # sha256:..., checked before every start
    cell_timeout_s: float
    memory: str = "2g"
    cpus: str = "2"
    pids: int = 128
    tmp_size: str = "256m"
    shm_size: str = "16m"
    user: str = "65534:65534"
    start_timeout_s: float = 60.0


@dataclass
class CellResult:
    output: str
    total_bytes: int = 0
    capped: bool = False
    is_error: bool = False
    versions_loaded: list = field(default_factory=list)
    paths_opened: list = field(default_factory=list)  # data files, any reader
    paths_incomplete: bool = False  # the kernel dropped file events
    lost: str | None = None  # "timeout" | "oom" | "crashed": kernel rebuilt, variables gone
    error_summary: str = ""  # type and end of the exception, also when the output is cut


class Sandbox:
    def __init__(self, config: SandboxConfig, data_dir, versions_dir, docker: str = "docker"):
        self.config = config
        self.mounts = ((Path(data_dir).resolve(), "/data"),
                       (Path(versions_dir).resolve(), "/versions"))
        for host, _ in self.mounts:
            if ":" in str(host) or not host.is_dir():
                raise SandboxUnavailable(f"not a mountable directory: {host}")
        self.docker = docker
        self.name = ""
        self._proc: subprocess.Popen | None = None
        self._buffer = b""
        self._seq = 0
        self._ran_code = False

    def command(self, name: str) -> list[str]:
        c = self.config
        cmd = [self.docker, "run", "-i", "--rm", "--pull", "never", "--name", name,
               "--label", LABEL, "--network", "none", "--memory", c.memory,
               "--memory-swap", c.memory, "--cpus", c.cpus, "--pids-limit", str(c.pids),
               "--read-only", "--tmpfs", f"/tmp:rw,nosuid,nodev,size={c.tmp_size}",
               "--shm-size", c.shm_size, "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges", "--user", c.user, "-w", "/tmp",
               "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1"]
        for host, target in self.mounts:
            cmd += ["-v", f"{host}:{target}:ro"]
        return cmd + [c.image_id, "python", "-u", "-c", _DRIVER]

    def start(self) -> None:
        try:
            found = subprocess.run(
                [self.docker, "image", "inspect", self.config.image_id, "--format", "{{.Id}}"],
                capture_output=True, text=True, timeout=self.config.start_timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxUnavailable(f"docker is not usable: {exc}") from exc
        if found.returncode != 0 or found.stdout.strip() != self.config.image_id:
            raise SandboxUnavailable("the pinned sandbox image is not available")
        self.name = f"maeda2-{uuid.uuid4().hex[:12]}"
        self._buffer = b""
        self._proc = subprocess.Popen(self.command(self.name), stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            if self._read_line(self.config.start_timeout_s).get("ready") is not True:
                raise _Lost("crashed")
        except _Lost as exc:
            self.close()
            raise SandboxUnavailable(f"the sandbox did not start ({exc.cause})") from exc

    def _read_line(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        fd = self._proc.stdout.fileno()
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_READ)
            while b"\n" not in self._buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise _Lost("timeout")
                chunk = os.read(fd, 1 << 16)
                if not chunk:
                    code = self._proc.wait(timeout=30)
                    raise _Lost("oom" if code == 137 else "crashed")
                self._buffer += chunk
                if len(self._buffer) > _MAX_REPLY_BYTES:
                    raise _Lost("crashed")
        line, _, self._buffer = self._buffer.partition(b"\n")
        try:
            return json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise _Lost("crashed") from None

    def _request(self, payload: dict, timeout: float) -> dict:
        if self._proc is None:
            self.start()
        self._seq += 1
        try:
            self._proc.stdin.write((json.dumps({**payload, "id": self._seq}) + "\n").encode())
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            code = self._proc.wait(timeout=30)
            raise _Lost("oom" if code == 137 else "crashed") from None
        reply = self._read_line(timeout)
        if reply.get("id") != self._seq:
            raise _Lost("crashed")
        return reply

    def execute(self, code: str) -> CellResult:
        self._ran_code = True
        try:
            reply = self._request({"op": "exec", "code": code}, self.config.cell_timeout_s)
        except _Lost as exc:
            self.close()
            self.start()  # raises SandboxUnavailable if it cannot
            return CellResult(
                output=f"The session was lost ({exc.cause}) and restarted. All variables are "
                       "gone; load the data again.", is_error=True, lost=exc.cause)
        return CellResult(reply["output"], reply["total_bytes"], reply["capped"], reply["error"],
                          reply["versions_loaded"], reply["paths_opened"],
                          reply["paths_incomplete"],
                          error_summary=reply.get("error_summary", ""))

    def profile(self, container_path: str) -> dict:
        """Profile one mounted table. Call before any agent code has run."""
        if self._ran_code:
            raise RuntimeError("profile only a session that has not run code")
        try:
            reply = self._request({"op": "profile", "path": container_path},
                                  self.config.cell_timeout_s)
        except _Lost as exc:
            self.close()
            raise SandboxUnavailable(f"profiling failed ({exc.cause})") from exc
        if reply["error"]:
            raise SandboxUnavailable(f"profiling failed: {reply['output'][-500:]}")
        return reply["profile"]

    def close(self) -> None:
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        # Only the container this object started.
        subprocess.run([self.docker, "rm", "-f", self.name], capture_output=True, timeout=60)
        for stream in (proc.stdin, proc.stdout):
            try:
                stream.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()
