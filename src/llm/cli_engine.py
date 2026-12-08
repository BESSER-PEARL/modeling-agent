"""Assistant engines that run the user's own installed AI command-line tool.

Besides API keys (the server key and BYOK), the agent can answer through an AI
CLI the user installed and signed in to themselves, for a single local user
such as the BESSER desktop app:

* ``claude-code``: ``claude -p`` (Claude Code, headless print mode);
* ``codex``: ``codex exec`` (OpenAI Codex, non-interactive mode).

The agent never handles the user's credentials. It starts the CLI as a
subprocess with the user's own environment (``HOME``, ``CLAUDE_CONFIG_DIR``,
``CODEX_HOME`` untouched) and the CLI authenticates however the user set it
up (an API key or their own login). Nothing here reads, copies or parses a
credential file, and nothing signs anyone in.

Every call is a pure completion: no session is saved, the built-in tools,
MCP servers and slash commands are off (Claude Code), or the run is a
read-only sandbox in an empty working directory (Codex). The prompt goes on
stdin (no command-line length limit), images as Claude content blocks or
Codex ``--image`` files, structured output as JSON mode plus validation by the
caller (``LLMProvider.parse``), as for the non-OpenAI BYOK providers.

Configuration (environment, read at each call)::

    BESSER_LLM_PROVIDER      claude-code | codex (anything else: API keys as before)
    BESSER_LLM_MODEL         optional model for every call (else the CLI's default)
    BESSER_LLM_SMALL_MODEL   optional model for the small tier (routing, edits)
    BESSER_LLM_CLI_PATH      optional path of the executable (else found on PATH)
    BESSER_LLM_CLI_TIMEOUT   seconds per call (default 300)
    BESSER_ENABLE_CLAUDE_CODE_PROVIDER / BESSER_ENABLE_CODEX_PROVIDER
                             must be 1 for that engine to be used (feature flags)
    BESSER_CLI_ENV_<NAME>    passed to the CLI as <NAME> only (e.g. the user's
                             ANTHROPIC_API_KEY), never to the agent itself

Use it for one local user only: on a shared server every user's request would
run on the operator's own CLI account.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.errors import (
    EngineError,
    EngineFailed,
    EngineNotInstalled,
    EngineNotSignedIn,
    EngineRateLimited,
    EngineTimeout,
)
from common.settings import AgentSettings
from llm import cli_output
from llm.model_config import (
    MODEL_CLASSIFIER,
    MODEL_GENERATION_SMALL,
    MODEL_REASONING_EFFORT,
)
from llm.tracking import get_tracker
from utilities.image_inputs import anthropic_content

logger = logging.getLogger(__name__)

CLAUDE_CODE = "claude-code"
CODEX = "codex"
ENGINES = (CLAUDE_CODE, CODEX)


@dataclass(frozen=True)
class EngineSpec:
    """What the agent knows about one CLI: never a model name, never a credential."""

    command: str
    label: str
    enable_flag: str
    sign_in_hint: str
    install_hint: str
    efforts: tuple[str, ...]


SPECS: dict[str, EngineSpec] = {
    CLAUDE_CODE: EngineSpec(
        command="claude",
        label="Claude Code (your installed CLI)",
        enable_flag="BESSER_ENABLE_CLAUDE_CODE_PROVIDER",
        sign_in_hint=(
            "Run `claude auth login` in a terminal (or give Claude Code an API key), then send your message again."
        ),
        install_hint="Install Claude Code, or choose another assistant engine in Settings.",
        efforts=("low", "medium", "high", "xhigh", "max"),
    ),
    CODEX: EngineSpec(
        command="codex",
        label="Codex (your installed CLI)",
        enable_flag="BESSER_ENABLE_CODEX_PROVIDER",
        sign_in_hint="Run `codex login` in a terminal, then send your message again.",
        install_hint="Install Codex, or choose another assistant engine in Settings.",
        efforts=("minimal", "low", "medium", "high", "xhigh"),
    ),
}

DEFAULT_TIMEOUT_SECONDS = 300.0
FORWARD_PREFIX = "BESSER_CLI_ENV_"

# Set by a Claude Code session that started this process: a child claude
# would act as part of that session.
_HOST_SESSION_VARIABLES = (
    "CLAUDECODE",
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_HOST_SESSION_ID",
    "CLAUDE_CODE_CHILD_SESSION",
    "CLAUDE_CODE_SESSION_ATTENDED",
    "CLAUDE_CODE_MESSAGING_SOCKET",
    "CLAUDE_CODE_MESSAGING_TOKEN",
    "CLAUDE_CODE_EXECPATH",
    "CLAUDE_CODE_DESKTOP_APP_VERSION",
    "CLAUDE_EFFORT",
    "CLAUDE_PID",
    "CLAUDE_AGENT_SDK_VERSION",
    "CLAUDE_CODE_ENTRYPOINT",
    # Electron's "run as Node" switch would make an Electron app the CLI starts exit.
    "ELECTRON_RUN_AS_NODE",
)

# The agent's own secrets: the CLI is another program and needs none of them
# (the desktop app's per-launch service token and the key it hands the agent).
_AGENT_SECRETS = ("BESSER_LOCAL_TOKEN", "BESSER_DESKTOP_LLM_KEY", "BESSER_DESKTOP_LLM_PROVIDER")

# A model name as the CLIs take it (e.g. "family-name", "provider/model:tag").
# It must not start with "-", or the CLI would read it as an option.
_MODEL_RE = re.compile(r"[A-Za-z0-9][\w.:/@\[\]-]{0,99}")

# The engine is the agent's language model, not a coding agent: it gets the
# agent's own system prompt (never the CLI's default one).
_DEFAULT_SYSTEM = (
    "You are the language model behind the BESSER modeling assistant. Answer the "
    "request directly, in the format it asks for. Do not use tools."
)
_JSON_SUFFIX = "\n\nReturn ONLY valid JSON. No markdown code fences, no prose."


@dataclass(frozen=True)
class EngineConfig:
    engine: str
    executable: str
    model: str | None = None
    small_model: str | None = None
    timeout: float = DEFAULT_TIMEOUT_SECONDS

    @property
    def spec(self) -> EngineSpec:
        return SPECS[self.engine]


_warned: set[str] = set()


def _warn_once(key: str, message: str, *args: Any) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(message, *args)


def load_config(settings: AgentSettings | None = None) -> EngineConfig | None:
    """The configured engine, or None (API keys as before). An engine whose
    feature flag is off is ignored with a warning."""
    s = AgentSettings() if settings is None else settings
    engine = s.llm_provider
    if engine not in SPECS:
        return None
    spec = SPECS[engine]
    enabled = s.enable_claude_code_provider if engine == CLAUDE_CODE else s.enable_codex_provider
    if not enabled:
        _warn_once(f"flag:{engine}", "BESSER_LLM_PROVIDER=%s ignored: %s is not set", engine, spec.enable_flag)
        return None
    try:
        timeout = float(s.llm_cli_timeout or DEFAULT_TIMEOUT_SECONDS)
    except ValueError:
        timeout = DEFAULT_TIMEOUT_SECONDS
    return EngineConfig(
        engine=engine,
        executable=s.llm_cli_path or spec.command,
        model=_valid_model(s.llm_model, "BESSER_LLM_MODEL"),
        small_model=_valid_model(s.llm_small_model, "BESSER_LLM_SMALL_MODEL"),
        timeout=timeout if timeout > 0 else DEFAULT_TIMEOUT_SECONDS,
    )


def _valid_model(value: str, variable: str) -> str | None:
    """*value* when it is a plausible model name, else None (the CLI's default)."""
    if not value:
        return None
    if _MODEL_RE.fullmatch(value):
        return value
    _warn_once(f"model:{variable}", "%s ignored: not a model name (letters, digits, . : / @ [ ] - _)", variable)
    return None


# ``--setting-sources user`` keeps the user's auth settings but would also load
# their CLAUDE.md files and auto-memory, which then leak into the replies.
_CLAUDE_NO_MEMORY = {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}


def child_environment(environ: Mapping[str, str], engine: str | None = None) -> dict[str, str]:
    """The CLI's environment: the agent's own (HOME and the CLIs' config
    variables untouched), without a host Claude Code session's variables,
    plus the ``BESSER_CLI_ENV_*`` variables under their real names. Claude
    Code also gets the switches that keep the user's memory out."""
    env = {k: v for k, v in environ.items() if not k.startswith(FORWARD_PREFIX)}
    for name in (*_HOST_SESSION_VARIABLES, *_AGENT_SECRETS):
        env.pop(name, None)
    for key, value in environ.items():
        if key.startswith(FORWARD_PREFIX) and len(key) > len(FORWARD_PREFIX):
            env[key[len(FORWARD_PREFIX) :]] = value
    if engine == CLAUDE_CODE:
        env.update(_CLAUDE_NO_MEMORY)
    return env


# ---------------------------------------------------------------------------
# Subprocesses: timeout, bounded output, cancellation of the whole tree
# ---------------------------------------------------------------------------

# A CLI's answer is one model reply (plus JSONL events): far below these. A
# runaway process is stopped instead of filling the agent's memory.
MAX_STDOUT_BYTES = 16 * 1024 * 1024
MAX_STDERR_BYTES = 256 * 1024
# After a kill, how long the readers may take to see the pipes close.
_DRAIN_SECONDS = 5.0

_POSIX = os.name == "posix"

_running: set[subprocess.Popen] = set()
_running_lock = threading.Lock()


def cancel_running() -> int:
    """Stop every CLI call in flight (agent shutdown); returns how many."""
    with _running_lock:
        procs = list(_running)
    for proc in procs:
        _kill(proc)
    return len(procs)


atexit.register(cancel_running)


def _kill(proc: subprocess.Popen) -> None:
    """Kill the CLI and everything it started. Each call runs in its own
    process group (POSIX) or tree (Windows), so a helper process that still
    holds the output pipes cannot keep the call alive."""
    try:
        if _POSIX:
            os.killpg(proc.pid, signal.SIGKILL)
        else:  # pragma: no cover - Windows
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            )
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        proc.kill()
    except OSError:
        pass


class _Reader(threading.Thread):
    """Reads one pipe to EOF, keeping at most *limit* bytes; calls
    *on_overflow* once when the stream is longer."""

    def __init__(self, stream: Any, limit: int, on_overflow: Callable[[], None]) -> None:
        super().__init__(daemon=True)
        self._stream = stream
        self._limit = limit
        self._on_overflow = on_overflow
        self._chunks: list[bytes] = []
        self.size = 0
        self.overflow = False

    def run(self) -> None:
        try:
            while chunk := self._stream.read1(65536):
                kept = self._limit - self.size
                if kept > 0:
                    self._chunks.append(chunk[:kept])
                self.size += len(chunk)
                if self.size > self._limit and not self.overflow:
                    self.overflow = True
                    self._on_overflow()
        except (OSError, ValueError):
            pass

    def text(self) -> str:
        return b"".join(self._chunks).decode("utf-8", errors="replace")


@dataclass(frozen=True)
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    seconds: float


def run_cli(
    argv: Sequence[str],
    stdin_text: str,
    *,
    env: Mapping[str, str],
    cwd: str,
    timeout: float,
    label: str,
    install_hint: str = "",
    engine: str = "",
) -> RunResult:
    """Run *argv* with *stdin_text* on stdin and collect its output.

    Raises:
        EngineNotInstalled: the executable cannot be started.
        EngineTimeout: no exit within *timeout* seconds (the process tree is killed).
        EngineFailed: the output exceeded ``MAX_STDOUT_BYTES`` (the tree is killed).
    """
    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            list(argv),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=dict(env),
            start_new_session=_POSIX,
        )
    except (FileNotFoundError, PermissionError, NotADirectoryError) as exc:
        raise EngineNotInstalled(label, f"{argv[0]}: {exc}", hint=install_hint, engine=engine) from exc
    with _running_lock:
        _running.add(proc)
    out = _Reader(proc.stdout, MAX_STDOUT_BYTES, lambda: _kill(proc))
    err = _Reader(proc.stderr, MAX_STDERR_BYTES, lambda: None)  # stderr is only kept for the log
    out.start()
    err.start()
    try:
        try:
            assert proc.stdin is not None
            proc.stdin.write(stdin_text.encode("utf-8"))
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass  # the CLI exited without reading its input: its output says why
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _kill(proc)
            proc.wait()
            raise EngineTimeout(
                label,
                f"no answer within {timeout:.0f} s",
                hint="The request took too long; try again or a smaller step.",
                engine=engine,
            ) from exc
        finally:
            out.join(_DRAIN_SECONDS)
            err.join(_DRAIN_SECONDS)
    finally:
        with _running_lock:
            _running.discard(proc)
        if out.is_alive() or err.is_alive():
            # The CLI is gone but something it started still holds a pipe.
            _kill(proc)
            out.join(1.0)
            err.join(1.0)
        for reader, stream in ((out, proc.stdout), (err, proc.stderr)):
            # A reader still blocked means a process outside the group holds
            # the pipe: leave it (a daemon thread) rather than block on close.
            if stream is not None and not reader.is_alive():
                try:
                    stream.close()
                except OSError:
                    pass
    if out.overflow:
        raise EngineFailed(
            label,
            f"output exceeded {MAX_STDOUT_BYTES // (1024 * 1024)} MB; the CLI was stopped",
            hint="Try again in a moment.",
            engine=engine,
        )
    return RunResult(proc.returncode, out.text(), err.text(), time.monotonic() - started)


# ---------------------------------------------------------------------------
# The client (the shape LLMProvider uses for a BYOK client)
# ---------------------------------------------------------------------------

Runner = Callable[..., RunResult]


class CLIEngineClient:
    """One engine call site per request: the methods ``LLMProvider`` calls on a
    non-OpenAI BYOK client (``predict_raw``, ``vision``), over the CLI."""

    openai_client = None  # no Structured Outputs API: JSON mode + validation

    def __init__(
        self, config: EngineConfig, *, environ: Mapping[str, str] | None = None, runner: Runner = run_cli
    ) -> None:
        self.config = config
        self.provider = config.engine
        self._environ = os.environ if environ is None else environ
        self._runner = runner

    @property
    def label(self) -> str:
        return self.config.spec.label

    @property
    def vision_model(self) -> str:
        """Both CLIs take images; a non-empty name tells the provider so."""
        return self.config.model or self.config.engine

    def resolve_model(self, requested: str | None) -> str | None:
        """The model flag for a call requesting a ``model_config`` tier: the small
        model for the small tier when one is set, else the user's model, else
        None (the CLI's own default)."""
        tier = (requested or "").strip().lower()
        small = not tier or tier in {MODEL_GENERATION_SMALL.lower(), MODEL_CLASSIFIER.lower()}
        if small and self.config.small_model:
            return self.config.small_model
        return self.config.model

    def predict_raw(
        self,
        prompt: str,
        *,
        model: str | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        system: str | None = None,
        images: Sequence[str] = (),
        timeout: float | None = None,
    ) -> str:
        """One completion. Sampling and token caps are the CLI's own (it takes
        none); ``temperature`` and ``max_tokens`` are accepted and ignored."""
        del temperature, max_tokens, reasoning_effort
        text = prompt + _JSON_SUFFIX if json_mode else prompt
        answer = self._call(
            text, system or _DEFAULT_SYSTEM, self.resolve_model(model), images, timeout or self.config.timeout
        )
        return cli_output.extract_json(answer) if json_mode else answer

    def vision(self, prompt: str, images: Sequence[str], *, temperature: float, max_tokens: int, timeout: float) -> str:
        """The file-conversion image call (JSON mode)."""
        return self.predict_raw(
            prompt, model=self.config.model, json_mode=True, images=images, timeout=max(timeout, self.config.timeout)
        )

    # -- internals ------------------------------------------------------

    def _effort(self) -> str | None:
        effort = (MODEL_REASONING_EFFORT or "").strip().lower()
        return effort if effort in self.config.spec.efforts else None

    def _call(self, prompt: str, system: str, model: str | None, images: Sequence[str], timeout: float) -> str:
        spec = self.config.spec
        workdir = tempfile.mkdtemp(prefix="besser-engine-")
        try:
            if self.config.engine == CLAUDE_CODE:
                argv, stdin_text = self._claude_invocation(prompt, system, model, images, workdir)
            else:
                argv, stdin_text = self._codex_invocation(prompt, system, model, images, workdir)
            run = self._runner(
                argv,
                stdin_text,
                env=child_environment(self._environ, self.config.engine),
                cwd=workdir,
                timeout=timeout,
                label=spec.label,
                install_hint=spec.install_hint,
                engine=self.config.engine,
            )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        parse = cli_output.parse_claude if self.config.engine == CLAUDE_CODE else cli_output.parse_codex
        outcome = parse(run.stdout)
        logger.info("[engine] %s exit=%s %.1fs images=%d", self.config.engine, run.returncode, run.seconds, len(images))
        if outcome.text is not None and not outcome.error and run.returncode == 0:
            self._track(outcome)
            return outcome.text
        raise self._error(outcome, run)

    def _claude_invocation(self, prompt, system, model, images, workdir) -> tuple[list[str], str]:
        system_file = Path(workdir) / "system-prompt.txt"
        system_file.write_text(system, encoding="utf-8")
        argv = [
            self.config.executable,
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--tools",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--setting-sources",
            "user",
            "--no-session-persistence",
            "--system-prompt-file",
            str(system_file),
        ]
        if model:
            argv += ["--model", model]
        effort = self._effort()
        if effort:
            argv += ["--effort", effort]
        message = {"type": "user", "message": {"role": "user", "content": anthropic_content(prompt, images)}}
        return argv, json.dumps(message) + "\n"

    def _codex_invocation(self, prompt, system, model, images, workdir) -> tuple[list[str], str]:
        argv = [
            self.config.executable,
            "exec",
            "--json",
            "--color",
            "never",
            "--skip-git-repo-check",
            "--ephemeral",
            "--ignore-rules",
            "--sandbox",
            "read-only",
            "--cd",
            workdir,
            "--config",
            'web_search="disabled"',
        ]
        if model:
            argv += ["--model", model]
        effort = self._effort()
        if effort:
            argv += ["--config", f'model_reasoning_effort="{effort}"']
        argv.append("-")  # the prompt comes on stdin
        paths = cli_output.write_images(images, workdir)
        if paths:
            argv += ["--image", *paths]
        return argv, f"{system}\n\n{prompt}"

    def _error(self, outcome: cli_output.Outcome, run: RunResult) -> EngineError:
        spec = self.config.spec
        stderr = run.stderr.strip()
        detail = " | ".join(part for part in (outcome.error or f"exit status {run.returncode}", stderr[-1500:]) if part)
        kind = cli_output.classify(" ".join([outcome.error or "", outcome.error_kind or "", run.stderr[-4000:]]))
        logger.warning("[engine] %s failed (%s): %s", self.config.engine, kind or "error", detail[:500])
        engine = self.config.engine
        if kind == "auth":
            return EngineNotSignedIn(spec.label, detail, hint=spec.sign_in_hint, engine=engine)
        if kind == "rate":
            return EngineRateLimited(spec.label, detail, engine=engine)
        if kind == "missing":
            return EngineNotInstalled(spec.label, detail, hint=spec.install_hint, engine=engine)
        return EngineFailed(spec.label, detail, hint="Try again in a moment.", engine=engine)

    def _track(self, outcome: cli_output.Outcome) -> None:
        usage = outcome.usage
        if not usage:
            return
        try:
            get_tracker().record(
                prompt_tokens=usage.get("prompt", 0),
                completion_tokens=usage.get("completion", 0),
                model=outcome.model or self.config.model or self.config.engine,
                cached_prompt_tokens=usage.get("cached", 0),
                cache_write_tokens=usage.get("cache_write", 0),
                # The turn's llmUsage names the engine, not the server's provider,
                # and carries no costUsd: the engine's own plan pays, not per token.
                provider=self.config.engine,
                priced=False,
            )
        except Exception as exc:  # pragma: no cover - tracking is best effort
            logger.debug("Engine token tracking failed (best-effort): %s", exc)


def get_engine_client() -> CLIEngineClient | None:
    """The configured engine's client, or None (no engine configured)."""
    config = load_config()
    if config is None:
        return None
    if os.path.sep not in config.executable and shutil.which(config.executable) is None:
        _warn_once(
            f"missing:{config.executable}", "Assistant engine %s: %r is not on PATH", config.engine, config.executable
        )
    return CLIEngineClient(config)


def describe() -> str | None:
    """A log line naming the configured engine (never a credential), or None."""
    config = load_config()
    if config is None:
        return None
    return (
        f"Assistant engine: {config.spec.label} ({config.executable}, "
        f"model {config.model or 'CLI default'}, timeout {config.timeout:.0f} s)"
    )
