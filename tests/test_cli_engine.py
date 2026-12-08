"""The assistant engines that run the user's installed AI CLI (``llm.cli_engine``).

A fake ``claude`` / ``codex`` (a small Python script on a temporary PATH)
prints what the real CLIs print in their machine-readable modes, so these
tests cover the whole subprocess path: arguments, stdin, output parsing,
errors (not installed, not signed in, rate-limited) and timeouts.
"""

import json
import os
import stat
import sys
import textwrap
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from common.errors import (
    EngineFailed,
    EngineNotInstalled,
    EngineNotSignedIn,
    EngineRateLimited,
    EngineTimeout,
    ErrorCode,
    LLMPredictionError,
    classify_error,
    engine_fault,
    non_recoverable_cause,
)
from llm import byok_config, cli_engine, cli_output
from llm.provider import LLMProvider

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="fake CLIs are POSIX scripts")

# What Claude Code 2.x prints with -p --output-format stream-json --verbose.
CLAUDE_SUCCESS = [
    {"type": "system", "subtype": "init", "tools": [], "mcp_servers": [], "apiKeySource": "none"},
    {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "ANSWER"}]}},
    {"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "result": "ANSWER",
     "usage": {"input_tokens": 12, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 50,
               "output_tokens": 7},
     "modelUsage": {"a-model": {"inputTokens": 12, "outputTokens": 7}}, "total_cost_usd": 0.01},
]
CLAUDE_NOT_SIGNED_IN = [
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "Not logged in · Please run /login"}]},
     "error": "authentication_failed", "is_api_error_message": True},
    {"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in · Please run /login",
     "terminal_reason": "api_error", "api_error_status": None},
]
CLAUDE_RATE_LIMITED = [
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "You've hit your usage limit"}]},
     "error": "rate_limit"},
    {"type": "result", "subtype": "success", "is_error": True, "result": "You've hit your usage limit",
     "api_error_status": 429},
]
# What codex exec --json prints.
CODEX_SUCCESS = [
    {"type": "thread.started", "thread_id": "t"},
    {"type": "turn.started"},
    {"type": "item.completed", "item": {"id": "item_0", "type": "reasoning", "text": "thinking"}},
    {"type": "item.completed", "item": {"id": "item_1", "type": "agent_message", "text": "ANSWER"}},
    {"type": "turn.completed", "usage": {"input_tokens": 30, "cached_input_tokens": 10, "output_tokens": 5}},
]
CODEX_NOT_SIGNED_IN = [
    {"type": "thread.started", "thread_id": "t"},
    {"type": "turn.started"},
    {"type": "error", "message": "Reconnecting... 2/5 (unexpected status 401 Unauthorized: Missing bearer or "
                                 "basic authentication in header)"},
    {"type": "turn.failed", "error": {"message": "unexpected status 401 Unauthorized: Missing bearer or basic "
                                                 "authentication in header"}},
]
CODEX_RATE_LIMITED = [
    {"type": "turn.started"},
    {"type": "turn.failed", "error": {"message": "You've hit your usage limit. Try again later."}},
]

FAKE_CLI = textwrap.dedent('''\
    #!{python}
    import json, os, sys, time
    record = os.environ.get("FAKE_RECORD")
    stdin = sys.stdin.read()
    if record:
        with open(record, "w") as f:
            json.dump({{"argv": sys.argv[1:], "stdin": stdin, "cwd": os.getcwd(),
                        "files": sorted(os.listdir(".")),
                        "env": {{k: v for k, v in os.environ.items() if k.startswith(("FAKE_", "CLAUDECODE",
                               "ANTHROPIC", "OPENAI", "BESSER_CLI_ENV", "HOME", "CLAUDE_CONFIG_DIR",
                               "CLAUDE_CODE_DISABLE"))}}}}, f)
    mode = os.environ.get("FAKE_MODE", "ok")
    if mode == "sleep":
        time.sleep(30)
    if mode == "grandchild":
        # A helper that inherits the output pipes and outlives the CLI.
        import subprocess
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        with open(os.environ["FAKE_CHILD_PID"], "w") as f:
            f.write(str(child.pid))
        time.sleep(30)
    if mode == "flood":
        chunk = "x" * 65536
        while True:
            sys.stdout.write(chunk)
    if mode == "crash":
        sys.stderr.write("segfault-ish failure\\n")
        sys.exit(3)
    lines = json.loads(os.environ["FAKE_OUTPUT"])
    text = os.environ.get("FAKE_TEXT")
    for line in lines:
        if text is not None:
            if line.get("type") == "result" and not line.get("is_error"):
                line["result"] = text
            item = line.get("item") or {{}}
            if item.get("type") == "agent_message":
                item["text"] = text
        print(json.dumps(line))
    sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
''')


@pytest.fixture
def fake_bin(tmp_path, monkeypatch):
    """A directory with fake ``claude`` and ``codex`` on PATH (only it)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("claude", "codex"):
        path = bin_dir / name
        path.write_text(FAKE_CLI.format(python=sys.executable))
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("FAKE_RECORD", str(tmp_path / "record.json"))
    for name in ("BESSER_LLM_MODEL", "BESSER_LLM_SMALL_MODEL", "BESSER_LLM_CLI_PATH", "BESSER_LLM_CLI_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    return SimpleNamespace(dir=bin_dir, record=tmp_path / "record.json")


def _engine(monkeypatch, engine, output, *, exit_code=0, flag=True):
    monkeypatch.setenv("BESSER_LLM_PROVIDER", engine)
    monkeypatch.setenv("BESSER_ENABLE_CLAUDE_CODE_PROVIDER", "1" if flag else "0")
    monkeypatch.setenv("BESSER_ENABLE_CODEX_PROVIDER", "1" if flag else "0")
    monkeypatch.setenv("FAKE_OUTPUT", json.dumps(output))
    monkeypatch.setenv("FAKE_EXIT", str(exit_code))


def _recorded(fake_bin):
    return json.loads(fake_bin.record.read_text())


class _NoServer:
    """A server LLM that must not be called while an engine is configured."""

    name = "server-model"
    client = None

    def predict(self, prompt, parameters=None):
        raise AssertionError("the server LLM was called")


# ---------------------------------------------------------------------------
# Configuration and feature flags
# ---------------------------------------------------------------------------

def test_no_engine_configured_by_default(monkeypatch):
    monkeypatch.delenv("BESSER_LLM_PROVIDER", raising=False)
    assert cli_engine.load_config() is None
    assert cli_engine.get_engine_client() is None


@pytest.mark.parametrize("engine", cli_engine.ENGINES)
def test_an_engine_needs_its_feature_flag(fake_bin, monkeypatch, engine):
    _engine(monkeypatch, engine, CLAUDE_SUCCESS, flag=False)
    assert cli_engine.load_config() is None
    monkeypatch.setenv(cli_engine.SPECS[engine].enable_flag, "1")
    config = cli_engine.load_config()
    assert config is not None and config.engine == engine and config.executable == cli_engine.SPECS[engine].command


def test_config_reads_model_path_and_timeout(fake_bin, monkeypatch):
    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    monkeypatch.setenv("BESSER_LLM_MODEL", " my-model ")
    monkeypatch.setenv("BESSER_LLM_SMALL_MODEL", "my-small")
    monkeypatch.setenv("BESSER_LLM_CLI_PATH", "/opt/x/claude")
    monkeypatch.setenv("BESSER_LLM_CLI_TIMEOUT", "12")
    config = cli_engine.load_config()
    assert (config.model, config.small_model, config.executable, config.timeout) == (
        "my-model", "my-small", "/opt/x/claude", 12.0)
    monkeypatch.setenv("BESSER_LLM_CLI_TIMEOUT", "soon")
    assert cli_engine.load_config().timeout == cli_engine.DEFAULT_TIMEOUT_SECONDS


def test_small_tier_uses_the_small_model(fake_bin, monkeypatch):
    from llm.model_config import MODEL_CLASSIFIER, MODEL_GENERATION_LARGE

    _engine(monkeypatch, "codex", CODEX_SUCCESS)
    monkeypatch.setenv("BESSER_LLM_MODEL", "big")
    monkeypatch.setenv("BESSER_LLM_SMALL_MODEL", "small")
    client = cli_engine.get_engine_client()
    assert client.resolve_model(MODEL_CLASSIFIER) == "small"
    assert client.resolve_model(None) == "small"
    if MODEL_GENERATION_LARGE.lower() != MODEL_CLASSIFIER.lower():
        assert client.resolve_model(MODEL_GENERATION_LARGE) == "big"


def test_child_environment_keeps_home_drops_host_session_and_forwards_keys():
    env = cli_engine.child_environment({
        "HOME": "/home/u", "CLAUDE_CONFIG_DIR": "/home/u/.cfg", "CODEX_HOME": "/home/u/.codex",
        "CLAUDECODE": "1", "CLAUDE_CODE_SESSION_ID": "s", "ELECTRON_RUN_AS_NODE": "1",
        "BESSER_LOCAL_TOKEN": "t" * 64, "BESSER_DESKTOP_LLM_KEY": "k", "BESSER_DESKTOP_LLM_PROVIDER": "openai",
        "BESSER_CLI_ENV_ANTHROPIC_API_KEY": "user-key", "BESSER_CLI_ENV_": "x", "PATH": "/bin",
    })
    assert env == {"HOME": "/home/u", "CLAUDE_CONFIG_DIR": "/home/u/.cfg", "CODEX_HOME": "/home/u/.codex",
                   "ANTHROPIC_API_KEY": "user-key", "PATH": "/bin"}


def test_child_environment_keeps_the_users_memory_out_of_claude_code_only():
    # Live: a reply ended with a section of the user's own ~/.claude/CLAUDE.md.
    environ = {"HOME": "/home/u", "BESSER_CLI_ENV_CLAUDE_CODE_DISABLE_CLAUDE_MDS": "0"}
    env = cli_engine.child_environment(environ, "claude-code")
    assert env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    assert cli_engine.child_environment({"HOME": "/home/u"}, "codex") == {"HOME": "/home/u"}


# ---------------------------------------------------------------------------
# Claude Code
# ---------------------------------------------------------------------------

def test_claude_completion_round_trip(fake_bin, monkeypatch):
    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    monkeypatch.setenv("BESSER_LLM_MODEL", "my-model")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("BESSER_CLI_ENV_ANTHROPIC_API_KEY", "user-key")
    text = LLMProvider(_NoServer()).complete("Describe a library")
    assert text == "ANSWER"
    rec = _recorded(fake_bin)
    argv = rec["argv"]
    assert argv[0] == "-p"
    for flag in ("--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands", "--verbose"):
        assert flag in argv
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--input-format") + 1] == "stream-json"
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    assert argv[argv.index("--model") + 1] == "my-model"
    assert "system-prompt.txt" in rec["files"]  # the system prompt goes in a file, not argv
    message = json.loads(rec["stdin"])
    assert message["type"] == "user" and message["message"]["content"] == "Describe a library"
    assert "CLAUDECODE" not in rec["env"] and rec["env"]["ANTHROPIC_API_KEY"] == "user-key"
    assert rec["env"]["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == rec["env"]["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    assert not any(k.startswith("BESSER_CLI_ENV") for k in rec["env"])
    assert not os.path.exists(rec["cwd"])  # the scratch directory is removed


@pytest.mark.parametrize("engine", ["claude-code", "codex"])
@pytest.mark.parametrize("answer", [
    'Here is the JSON:\n```json\n{"name": "Library", "tags": ["a"]}\n```\nLet me know!',
    'Sure. {"name": "Library", "tags": ["a"]} That is all.',
    '```\n{"name": "Library", "tags": ["a"]}\n```',
])
def test_structured_parse_survives_prose_around_the_json(fake_bin, monkeypatch, engine, answer):
    """The CLIs are agents and sometimes wrap the JSON in prose: the
    structured path (LLMProvider.parse over JSON mode) still validates it."""

    class Answer(BaseModel):
        name: str
        tags: list[str]

    _engine(monkeypatch, engine, CLAUDE_SUCCESS if engine == "claude-code" else CODEX_SUCCESS)
    monkeypatch.setenv("FAKE_TEXT", answer)
    result = LLMProvider(_NoServer()).parse([{"role": "user", "content": "make it"}], Answer)
    assert result == Answer(name="Library", tags=["a"])


@pytest.mark.parametrize("text, expected", [
    ('{"a": 1}', '{"a": 1}'),
    ("[1, 2]", "[1, 2]"),
    ('note {not json} then {"a": {"b": [1]}} end', '{"a": {"b": [1]}}'),
    ("no json at all", "no json at all"),
    ("{" * 5000, "{" * 5000),  # bounded scan, no hang
])
def test_extract_json(text, expected):
    assert cli_output.extract_json(text) == expected


def test_claude_json_mode_and_structured_parse(fake_bin, monkeypatch):
    class Answer(BaseModel):
        name: str

    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    monkeypatch.setenv("FAKE_TEXT", '```json\n{"name": "Library"}\n```')
    provider = LLMProvider(_NoServer())
    assert not provider.supports_structured_outputs()
    result = provider.parse(
        [{"role": "system", "content": "SYSTEM RULES"}, {"role": "user", "content": "make it"}], Answer)
    assert result == Answer(name="Library")
    rec = _recorded(fake_bin)
    user_text = json.loads(rec["stdin"])["message"]["content"]
    assert "make it" in user_text and "Return ONLY valid JSON" in user_text
    assert "SYSTEM RULES" not in user_text  # the system part goes to --system-prompt-file


def test_claude_images_become_content_blocks(fake_bin, monkeypatch):
    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    monkeypatch.setenv("FAKE_TEXT", '{"ok": true}')
    out = LLMProvider(_NoServer()).vision("convert", ["data:image/png;base64,iVBORw0KGgo="], timeout=5)
    assert json.loads(out) == {"ok": True}
    content = json.loads(_recorded(fake_bin)["stdin"])["message"]["content"]
    assert content[0] == {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                       "data": "iVBORw0KGgo="}}
    assert content[-1]["type"] == "text"


def test_claude_stream_is_one_chunk(fake_bin, monkeypatch):
    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    assert list(LLMProvider(_NoServer()).stream("hi", system_prompt="Be brief")) == ["ANSWER"]


def test_claude_records_usage(fake_bin, monkeypatch):
    calls = []
    monkeypatch.setattr(cli_engine, "get_tracker", lambda: SimpleNamespace(record=lambda **kw: calls.append(kw)))
    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    cli_engine.get_engine_client().predict_raw("x")
    assert calls == [{"prompt_tokens": 162, "completion_tokens": 7, "model": "a-model",
                      "cached_prompt_tokens": 50, "cache_write_tokens": 100, "provider": "claude-code",
                      "priced": False}]


@pytest.mark.parametrize("engine, output", [("claude-code", CLAUDE_SUCCESS), ("codex", CODEX_SUCCESS)])
def test_the_turns_llm_usage_names_the_engine(fake_bin, monkeypatch, engine, output):
    from llm.tracking import turn_usage

    _engine(monkeypatch, engine, output)
    turn_usage.begin_turn("event")
    try:
        LLMProvider(_NoServer()).complete("Describe a library")
        snapshot = turn_usage.current_turn().snapshot()
    finally:
        turn_usage.end_turn()
    assert snapshot is not None and snapshot["provider"] == engine
    # Tokens are reported, a cost is not: the engine's own plan pays (protocol 2.4).
    assert snapshot["inputTokens"] > 0 and "cachedTokens" in snapshot
    assert "costUsd" not in snapshot


def test_model_for_names_the_engine_and_its_model(fake_bin, monkeypatch):
    from llm.model_config import MODEL_CLASSIFIER, MODEL_GENERATION_SMALL

    _engine(monkeypatch, "codex", CODEX_SUCCESS)
    provider = LLMProvider(_NoServer())
    assert provider.model_for(MODEL_GENERATION_SMALL) == ("codex", "codex")
    monkeypatch.setenv("BESSER_LLM_SMALL_MODEL", "small")
    assert provider.model_for(MODEL_CLASSIFIER) == ("codex", "small")


def test_claude_not_signed_in(fake_bin, monkeypatch):
    _engine(monkeypatch, "claude-code", CLAUDE_NOT_SIGNED_IN, exit_code=1)
    with pytest.raises(EngineNotSignedIn) as info:
        LLMProvider(_NoServer()).complete("hi")
    assert "claude auth login" in info.value.user_message()
    assert classify_error(info.value) == ErrorCode.AUTH_ERROR
    assert non_recoverable_cause(LLMPredictionError("wrapped").with_traceback(None)) is None


def test_claude_rate_limited(fake_bin, monkeypatch):
    _engine(monkeypatch, "claude-code", CLAUDE_RATE_LIMITED, exit_code=1)
    with pytest.raises(EngineRateLimited) as info:
        cli_engine.get_engine_client().predict_raw("hi")
    assert classify_error(info.value) == ErrorCode.RATE_LIMIT


def test_a_crash_without_output_is_a_generic_failure(fake_bin, monkeypatch):
    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    monkeypatch.setenv("FAKE_MODE", "crash")
    with pytest.raises(EngineFailed) as info:
        cli_engine.get_engine_client().predict_raw("hi")
    assert "segfault-ish" in info.value.detail
    assert engine_fault(info.value) is None  # retryable, not a user fault


def test_not_installed(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    with pytest.raises(EngineNotInstalled) as info:
        LLMProvider(_NoServer()).complete("hi")
    assert "not found on this computer" in info.value.user_message()


def test_timeout_kills_the_cli(fake_bin, monkeypatch):
    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    monkeypatch.setenv("FAKE_MODE", "sleep")
    monkeypatch.setenv("BESSER_LLM_CLI_TIMEOUT", "1")
    with pytest.raises(EngineTimeout):
        cli_engine.get_engine_client().predict_raw("hi")
    assert classify_error(EngineTimeout("x", "y")) == ErrorCode.TIMEOUT
    assert cli_engine._running == set()


def test_timeout_kills_the_whole_process_tree(fake_bin, monkeypatch, tmp_path):
    """A helper the CLI started keeps the output pipes open: the call still
    ends at the timeout, and the helper is gone too."""
    import time

    _engine(monkeypatch, "codex", CODEX_SUCCESS)
    pid_file = tmp_path / "child.pid"
    monkeypatch.setenv("FAKE_MODE", "grandchild")
    monkeypatch.setenv("FAKE_CHILD_PID", str(pid_file))
    monkeypatch.setenv("BESSER_LLM_CLI_TIMEOUT", "2")
    started = time.monotonic()
    with pytest.raises(EngineTimeout):
        cli_engine.get_engine_client().predict_raw("hi")
    assert time.monotonic() - started < 10
    child = int(pid_file.read_text())
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        # A zombie still answers kill(0); it is dead when its state is Z.
        try:
            with open(f"/proc/{child}/stat") as f:
                if f.read().split(")")[-1].split()[0] == "Z":
                    break
        except OSError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the CLI's helper process survived the timeout")


def test_runaway_output_is_stopped(fake_bin, monkeypatch):
    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    monkeypatch.setenv("FAKE_MODE", "flood")
    monkeypatch.setattr(cli_engine, "MAX_STDOUT_BYTES", 1024 * 1024)
    with pytest.raises(EngineFailed) as info:
        cli_engine.get_engine_client().predict_raw("hi")
    assert "output exceeded" in info.value.detail
    assert cli_engine._running == set()


@pytest.mark.parametrize("model, kept", [
    ("family-name", True), ("provider/model:tag", True), ("m[1m]", True), ("a.b_c@2", True),
    ("-x", False), ("--dangerously-skip-permissions", False), ("a b", False), ("x" * 101, False),
])
def test_model_names_that_look_like_options_are_ignored(fake_bin, monkeypatch, model, kept):
    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    monkeypatch.setenv("BESSER_LLM_MODEL", model)
    monkeypatch.setenv("BESSER_LLM_SMALL_MODEL", model)
    config = cli_engine.load_config()
    assert config.model == (model if kept else None)
    assert config.small_model == (model if kept else None)
    cli_engine.get_engine_client().predict_raw("hi")
    argv = _recorded(fake_bin)["argv"]
    assert (model in argv) is kept


def test_cancel_running_stops_calls_in_flight(fake_bin, monkeypatch):
    import threading

    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    monkeypatch.setenv("FAKE_MODE", "sleep")
    errors = []

    def call():
        try:
            cli_engine.get_engine_client().predict_raw("hi")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=call)
    thread.start()
    for _ in range(100):
        if cli_engine._running:
            break
        threading.Event().wait(0.05)
    assert cli_engine.cancel_running() == 1
    thread.join(10)
    assert not thread.is_alive() and isinstance(errors[0], EngineFailed)


# ---------------------------------------------------------------------------
# Codex
# ---------------------------------------------------------------------------

def test_codex_completion_round_trip(fake_bin, monkeypatch):
    _engine(monkeypatch, "codex", CODEX_SUCCESS)
    monkeypatch.setenv("BESSER_LLM_MODEL", "my-model")
    text = LLMProvider(_NoServer()).complete("Describe a library", json_mode=False)
    assert text == "ANSWER"
    rec = _recorded(fake_bin)
    argv = rec["argv"]
    assert argv[:2] == ["exec", "--json"]
    for flag in ("--ephemeral", "--skip-git-repo-check", "--ignore-rules"):
        assert flag in argv
    assert argv[argv.index("--sandbox") + 1] == "read-only"
    assert argv[argv.index("--model") + 1] == "my-model"
    assert argv[-1] == "-"  # the prompt is read from stdin
    assert rec["stdin"].endswith("Describe a library")


def test_codex_images_are_files(fake_bin, monkeypatch):
    _engine(monkeypatch, "codex", CODEX_SUCCESS)
    monkeypatch.setenv("FAKE_TEXT", "{}")
    LLMProvider(_NoServer()).vision("convert", ["data:image/jpeg;base64,/9j/4AAQ"], timeout=5)
    rec = _recorded(fake_bin)
    argv = rec["argv"]
    assert argv[argv.index("--image") + 1].endswith("image-0.jpg")
    assert "image-0.jpg" in rec["files"]


def test_codex_not_signed_in(fake_bin, monkeypatch):
    _engine(monkeypatch, "codex", CODEX_NOT_SIGNED_IN, exit_code=1)
    with pytest.raises(EngineNotSignedIn) as info:
        LLMProvider(_NoServer()).complete("hi")
    assert "codex login" in info.value.user_message()


def test_codex_rate_limited(fake_bin, monkeypatch):
    _engine(monkeypatch, "codex", CODEX_RATE_LIMITED, exit_code=1)
    with pytest.raises(EngineRateLimited):
        cli_engine.get_engine_client().predict_raw("hi")


# ---------------------------------------------------------------------------
# Precedence and user-facing replies
# ---------------------------------------------------------------------------

def test_a_request_key_wins_over_the_engine(fake_bin, monkeypatch):
    _engine(monkeypatch, "claude-code", CLAUDE_SUCCESS)
    calls = []

    class FakeBYOK:
        provider = "mistral"
        openai_client = None
        vision_model = None

        def predict_raw(self, prompt, **kwargs):
            calls.append(prompt)
            return "from-key"

    from llm import byok

    monkeypatch.setattr(byok, "get_active_client", lambda: FakeBYOK())
    assert LLMProvider(_NoServer()).complete("hi") == "from-key"
    assert not fake_bin.record.exists()


def test_engine_faults_reach_the_user_reply(fake_bin, monkeypatch):
    from conversation.session_helpers import user_key_reply

    token = byok_config.current_byok.set(None)
    try:
        reply = user_key_reply(LLMPredictionError("wrapped").with_traceback(None))
        assert reply is None
        signed_out = EngineNotSignedIn(cli_engine.SPECS["codex"].label, "401",
                                       hint=cli_engine.SPECS["codex"].sign_in_hint)
        try:
            raise LLMPredictionError("LLM call failed (non-retryable)") from signed_out
        except LLMPredictionError as wrapped:
            reply = user_key_reply(wrapped)
            assert non_recoverable_cause(wrapped) is signed_out
        assert reply["errorCode"] == "auth_error" and "codex login" in reply["message"]
        assert reply["retryable"] is False
        assert reply["engineStatus"] == "needs-sign-in" and "engine" not in reply
        limited = user_key_reply(EngineRateLimited("Claude Code (your installed CLI)", engine="claude-code"))
        assert limited["errorCode"] == "rate_limit" and limited["retryable"] is True
        assert limited["engineStatus"] == "rate-limited" and limited["engine"] == "claude-code"
    finally:
        byok_config.current_byok.reset(token)


@pytest.mark.parametrize("engine", ["claude-code", "codex"])
def test_engine_errors_carry_a_machine_readable_status(fake_bin, monkeypatch, tmp_path, engine):
    """Every user-actionable engine fault reaches the editor as an agent_error
    with engineStatus + engine, valid against the wire contract."""
    from conversation.session_helpers import user_key_reply
    from protocol.wire import OUTBOUND_ADAPTER

    outputs = {"claude-code": (CLAUDE_NOT_SIGNED_IN, CLAUDE_RATE_LIMITED),
               "codex": (CODEX_NOT_SIGNED_IN, CODEX_RATE_LIMITED)}[engine]
    seen = {}
    for lines in outputs:
        _engine(monkeypatch, engine, lines, exit_code=1)
        with pytest.raises(LLMPredictionError) as info:
            LLMProvider(_NoServer()).complete("hi")
        reply = user_key_reply(info.value)
        seen[reply["engineStatus"]] = reply
    monkeypatch.setenv("BESSER_LLM_CLI_PATH", str(tmp_path / "nowhere" / engine))
    with pytest.raises(LLMPredictionError) as info:
        LLMProvider(_NoServer()).complete("hi")
    reply = user_key_reply(info.value)
    seen[reply["engineStatus"]] = reply
    assert set(seen) == {"needs-sign-in", "rate-limited", "not-installed"}
    for reply in seen.values():
        assert reply["engine"] == engine
        OUTBOUND_ADAPTER.validate_python(reply)


def test_engine_vocabulary_matches_the_wire_contract():
    from typing import get_args

    from common import errors
    from protocol import wire

    assert set(get_args(wire.EngineName)) == set(cli_engine.ENGINES)
    statuses = {cls.status for cls in (errors.EngineNotInstalled, errors.EngineNotSignedIn,
                                       errors.EngineRateLimited)}
    assert set(get_args(wire.EngineStatus)) == statuses
    assert errors.EngineTimeout.status is None and errors.EngineFailed.status is None


# ---------------------------------------------------------------------------
# Output parsing (pure)
# ---------------------------------------------------------------------------

def test_parse_claude_single_json_object():
    single = json.dumps(CLAUDE_SUCCESS[-1])
    assert cli_output.parse_claude(single).text == "ANSWER"
    assert cli_output.parse_claude("not json\n").error == "no result from Claude Code"


def test_parse_codex_ignores_noise_and_takes_the_last_message():
    lines = ["WARNING: proceeding", *map(json.dumps, CODEX_SUCCESS)]
    outcome = cli_output.parse_codex("\n".join(lines))
    assert outcome.text == "ANSWER" and outcome.usage == {"prompt": 30, "completion": 5, "cached": 10}
    assert cli_output.parse_codex("").error == "no answer from Codex"


@pytest.mark.parametrize("text, kind", [
    ("Not logged in · Please run /login", "auth"),
    ("authentication_failed", "auth"),
    ("unexpected status 401 Unauthorized", "auth"),
    ("Invalid API key · Fix external API key", "auth"),
    ("rate_limit", "rate"),
    ("You've hit your usage limit", "rate"),
    ("unexpected status 429 Too Many Requests", "rate"),
    ("Overloaded", None),
    # Bare numbers inside other text are not status codes.
    ("wrote /tmp/x4010/out.json in 1401 ms", None),
    ("processed 14290 tokens", None),
])
def test_classify(text, kind):
    assert cli_output.classify(text) == kind


def test_write_images_skips_bad_data(tmp_path):
    paths = cli_output.write_images(["data:image/png;base64,iVBORw0KGgo=", "data:image/png;base64,@@@"],
                                    str(tmp_path))
    assert [os.path.basename(p) for p in paths] == ["image-0.png"]


def test_write_images_skips_urls_and_empty_data(tmp_path):
    paths = cli_output.write_images(["https://example.org/a.png", "data:image/png;base64,",
                                     "image/png;base64,iVBORw0KGgo=", "data:image/jpeg;base64,/9j/4AAQ"],
                                    str(tmp_path))
    assert [os.path.basename(p) for p in paths] == ["image-3.jpg"]
    assert all(os.path.getsize(p) > 0 for p in paths)
