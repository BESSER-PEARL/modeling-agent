"""Environment configuration of the modeling agent.

Every variable the agent reads is declared once on :class:`AgentSettings` with
its default and meaning. ``AgentSettings()`` reads the environment when it is
built: module-level values build it at import (a reloaded module re-reads
them), the others at each use, so a change reaches the next call.

A variable whose old reading raised on a bad value is kept as text and parsed
where it is used, so it still fails there and never stops the other settings
from loading.
"""

from __future__ import annotations

import math
from typing import Annotated

from pydantic import BeforeValidator, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _one_of(*words: str):
    """True when the stripped, lower-cased value is one of *words*."""
    return BeforeValidator(lambda value: str(value).strip().lower() in words)


def _stripped_or(default: str):
    """The stripped value, or *default* when that is blank."""
    return BeforeValidator(lambda value: str(value).strip() or default)


def _non_negative_or(default: float):
    """The value as a finite number of at least 0, or *default* when it is not one."""

    def parse(value):
        try:
            number = float(str(value).strip())
        except ValueError:
            return default
        return number if math.isfinite(number) and number >= 0 else default

    return BeforeValidator(parse)


def _cap(variable: str, default: float, description: str):
    return Field(default=default, validation_alias=variable, description=description)


def _model(tier: str, default: str, description: str):
    return Field(default=default, validation_alias=f"BESSER_AGENT_MODEL_{tier}", description=description)


class AgentSettings(BaseSettings):
    """The modeling agent's environment variables (all optional)."""

    # Defaults are final values, not raw text, so they are not parsed again.
    # No protected namespace: the model tiers are named ``model_*``.
    model_config = SettingsConfigDict(
        case_sensitive=True, extra="ignore", validate_default=False, protected_namespaces=()
    )

    # -- Container config.yaml (rendered by app.container_config) ---------------
    openai_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias="OPENAI_API_KEY",
        description="Server OpenAI key, written to config.yaml as nlp.openai.api_key.",
    )
    ws_origin: Annotated[str, BeforeValidator(lambda v: v or "https://editor.besser-pearl.org")] = Field(
        default="https://editor.besser-pearl.org",
        validation_alias="BESSER_AGENT_WS_ORIGIN",
        description="First allowed browser origin in config.yaml (blank: the default).",
    )
    ws_origin_alt: Annotated[str, BeforeValidator(lambda v: v or "https://experimental.besser-pearl.org")] = Field(
        default="https://experimental.besser-pearl.org",
        validation_alias="BESSER_AGENT_WS_ORIGIN_ALT",
        description="Second allowed browser origin in config.yaml (blank: the default).",
    )

    # -- Model tiers (read at import by llm.model_config; blank is the default) ---
    model_classifier: Annotated[str, _stripped_or("gpt-6-luna")] = _model(
        "CLASSIFIER", "gpt-6-luna", "Unified classifier, planner, repair, summaries, help."
    )
    model_generation_large: Annotated[str, _stripped_or("gpt-5-mini")] = _model(
        "GENERATION_LARGE", "gpt-5-mini", "Complete-system generation of the larger diagram types."
    )
    model_generation_gui: Annotated[str, _stripped_or("gpt-6-sol")] = _model(
        "GENERATION_GUI", "gpt-6-sol", "GUI complete-system generation."
    )
    model_generation_small: Annotated[str, _stripped_or("gpt-6-luna")] = _model(
        "GENERATION_SMALL", "gpt-6-luna", "Single-element and modification calls."
    )
    model_reasoning: Annotated[str, _stripped_or("gpt-5-mini")] = _model(
        "REASONING", "gpt-5-mini", "Free-text reasoning pass of two-pass generation."
    )
    model_vision: Annotated[str, _stripped_or("gpt-4o")] = _model("VISION", "gpt-4o", "File-conversion vision calls.")
    model_embeddings: Annotated[str, _stripped_or("text-embedding-3-small")] = _model(
        "EMBEDDINGS", "text-embedding-3-small", "RAG embeddings."
    )
    model_reasoning_effort: Annotated[str, _stripped_or("low")] = _model(
        "REASONING_EFFORT", "low", "reasoning_effort sent to reasoning models."
    )

    # -- LLM routing and cost ------------------------------------------------------
    model_catalog: Annotated[str, BeforeValidator(lambda v: str(v).strip())] = Field(
        default="",
        validation_alias="BESSER_MODEL_CATALOG",
        description="Path to the deployment's model catalog; read once per process.",
    )
    allow_custom_base_url: Annotated[bool, _one_of("1", "true", "yes", "on")] = Field(
        default=False,
        validation_alias="BESSER_AGENT_ALLOW_CUSTOM_BASE_URL",
        description="Let a BYOK request name its own API base URL (1, true, yes, on). Read per request.",
    )
    openai_base_url: Annotated[str | None, BeforeValidator(lambda v: v or None)] = Field(
        default=None,
        validation_alias="OPENAI_BASE_URL",
        description="Endpoint of the shared OpenAI client, for per-route pricing (blank: none). Read per call.",
    )
    # Text: float() at import, as before, so a malformed value fails there.
    cost_log_interval: str = Field(
        default="600",
        validation_alias="BESSER_AGENT_COST_LOG_INTERVAL",
        description="Seconds between the token/cost INFO lines (blank or 0: off). Read at import.",
    )

    # -- Chat caps on the server key (llm.tracking.usage_caps; read per message) --
    # A value that is not a number of at least 0 reads as the default; 0 turns that cap off.
    chat_cap_window_seconds: Annotated[float, _non_negative_or(3600.0)] = _cap(
        "BESSER_AGENT_CHAT_CAP_WINDOW_SECONDS", 3600.0, "Rolling window of the chat caps, in seconds."
    )
    chat_cap_calls_per_connection: Annotated[float, _non_negative_or(1200.0)] = _cap(
        "BESSER_AGENT_CHAT_CAP_CALLS_PER_CONNECTION",
        1200.0,
        "Server-key LLM calls one connection (the ?user_id= session) may make per window.",
    )
    chat_cap_usd_per_connection: Annotated[float, _non_negative_or(10.0)] = _cap(
        "BESSER_AGENT_CHAT_CAP_USD_PER_CONNECTION",
        10.0,
        "Estimated server-key spend, in USD, one connection may make per window.",
    )
    chat_cap_calls_per_address: Annotated[float, _non_negative_or(6000.0)] = _cap(
        "BESSER_AGENT_CHAT_CAP_CALLS_PER_ADDRESS",
        6000.0,
        "Server-key LLM calls of all connections from one client address per window "
        "(applied only when BESSER_TRUSTED_PROXIES is set).",
    )
    chat_cap_usd_per_address: Annotated[float, _non_negative_or(60.0)] = _cap(
        "BESSER_AGENT_CHAT_CAP_USD_PER_ADDRESS",
        60.0,
        "Estimated server-key spend, in USD, of all connections from one client address per window "
        "(applied only when BESSER_TRUSTED_PROXIES is set).",
    )
    trusted_proxies: str = Field(
        default="",
        validation_alias="BESSER_TRUSTED_PROXIES",
        description="Comma-separated IPs or CIDRs of the proxies whose X-Forwarded-For names the client "
        "(blank: none, and the per-address cap is off).",
    )

    # -- Features and diagnostics ----------------------------------------------
    compact_spec: Annotated[bool, BeforeValidator(lambda v: v != "0")] = Field(
        default=True,
        validation_alias="BESSER_AGENT_COMPACT_SPEC",
        description="Compact class-diagram spec schema; off only for exactly '0'. Read at import.",
    )
    backend_url: str = Field(
        default="http://localhost:3001",
        validation_alias="BESSER_BACKEND_URL",
        description="BESSER backend base URL for the opt-in study telemetry. Read per event.",
    )
    local_token: SecretStr = Field(
        default=SecretStr(""),
        validation_alias="BESSER_LOCAL_TOKEN",
        description="Desktop app's per-launch token: required on the WebSocket handshake (?token=) and "
        "/health, sent to the backend as X-BESSER-Local-Token (blank: no check). Read per connection.",
    )
    desktop_llm_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias="BESSER_DESKTOP_LLM_KEY",
        description="Desktop app only: the user's LLM key (app.desktop_key; removed from the environment at "
        "startup, never written to config.yaml). Read at startup.",
    )
    desktop_llm_provider: Annotated[str, BeforeValidator(lambda v: str(v).strip().lower())] = Field(
        default="",
        validation_alias="BESSER_DESKTOP_LLM_PROVIDER",
        description="Provider of BESSER_DESKTOP_LLM_KEY: openai (blank) or another BYOK provider. Read at startup.",
    )
    log_prompts: Annotated[bool, _one_of("1", "true", "yes")] = Field(
        default=False,
        validation_alias="LOG_PROMPTS",
        description="Log full LLM prompts at INFO (1, true, yes). Read at import.",
    )

    # -- Assistant engine: the user's installed AI CLI (llm.cli_engine) ----------
    llm_provider: Annotated[str, BeforeValidator(lambda v: str(v).strip().lower())] = Field(
        default="",
        validation_alias="BESSER_LLM_PROVIDER",
        description="claude-code or codex: answer through that installed CLI (else API keys). Read per call.",
    )
    llm_model: Annotated[str, BeforeValidator(lambda v: str(v).strip())] = Field(
        default="",
        validation_alias="BESSER_LLM_MODEL",
        description="Model the CLI engine uses for every call (blank: the CLI's default). Read per call.",
    )
    llm_small_model: Annotated[str, BeforeValidator(lambda v: str(v).strip())] = Field(
        default="",
        validation_alias="BESSER_LLM_SMALL_MODEL",
        description="Model the CLI engine uses for routing and edits (blank: BESSER_LLM_MODEL). Read per call.",
    )
    llm_cli_path: Annotated[str, BeforeValidator(lambda v: str(v).strip())] = Field(
        default="",
        validation_alias="BESSER_LLM_CLI_PATH",
        description="Path of the CLI engine's executable (blank: claude / codex on PATH). Read per call.",
    )
    # Text: parsed where it is used (a bad value falls back to 300).
    llm_cli_timeout: str = Field(
        default="300",
        validation_alias="BESSER_LLM_CLI_TIMEOUT",
        description="Seconds a CLI engine call may take before it is stopped. Read per call.",
    )
    enable_claude_code_provider: Annotated[bool, _one_of("1", "true", "yes", "on")] = Field(
        default=False,
        validation_alias="BESSER_ENABLE_CLAUDE_CODE_PROVIDER",
        description="Feature flag: allow the claude-code engine (1, true, yes, on). Read per call.",
    )
    enable_codex_provider: Annotated[bool, _one_of("1", "true", "yes", "on")] = Field(
        default=False,
        validation_alias="BESSER_ENABLE_CODEX_PROVIDER",
        description="Feature flag: allow the codex engine (1, true, yes, on). Read per call.",
    )
