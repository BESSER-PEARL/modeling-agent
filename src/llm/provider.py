"""
LLM Provider
------------
The agent's one door to the model SDKs. Every LLM call outside BAF's own
RAG / intent classification goes through :class:`LLMProvider`:

* ``complete`` — free text or JSON mode, optionally with images,
* ``parse`` — one structured-output attempt into a Pydantic model,
* ``stream`` — a reply as text chunks,
* ``vision`` — the file-conversion image / PDF call.

Every method resolves the request's BYOK key first
(``byok.get_active_client``) and otherwise uses the shared client of the
wrapped BAF ``LLMOpenAI`` instance, whose network calls ``app.agent_setup``
patches with ``llm.retry`` (BYOK clients use the SDK's own retries). Sampling
parameters come from ``model_config``, usage goes to the token tracker with
the model actually called, and refusals raise ``ModelRefusal``.

Usage::

    from llm import LLMProvider

    provider = LLMProvider(gpt)
    text = provider.complete(prompt, model=MODEL_GENERATION_SMALL)
    result = provider.parse(messages, schema=MyPydanticModel)
"""

import contextlib
import functools
import json
import logging
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Type

from openai import LengthFinishReasonError
from pydantic import BaseModel

from common.agent_config import (
    LLM_MAX_TOKENS_LARGE,
    LLM_MAX_TOKENS_TEXT,
    LLM_TEMPERATURE,
    LLM_TEXT_TEMPERATURE,
)
from common.errors import (
    ImagesNotSupported,
    LLMPredictionError,
    OutputTruncated,
    raise_if_openai_refusal,
)
from llm import byok, tracking
from llm.byok_config import current_byok, get_current
from llm.model_config import (
    MODEL_CLASSIFIER,
    MODEL_VISION,
    reasoning_effort_for,
    sampling_params,
    supports_custom_temperature,
)
from llm.tracking import call_site, current_call_site, usage_caps
from utilities.image_inputs import openai_content
from utilities.json_repair import validate_llm_json

logger = logging.getLogger(__name__)

# Vision replies are whole diagram specs.
_VISION_MAX_TOKENS = 8192
_VISION_TEMPERATURE = 0.1


def _vision_params(model: str) -> Dict[str, Any]:
    """Token cap and sampling for a vision *model*: older models (gpt-4o,
    gpt-4.1) take ``max_tokens``, reasoning models ``max_completion_tokens``."""
    cap = "max_tokens" if supports_custom_temperature(model) else "max_completion_tokens"
    return {cap: _VISION_MAX_TOKENS, **sampling_params(model, _VISION_TEMPERATURE)}


def _image_capable(byok_client: Optional["byok.BYOKClient"], images: Sequence[str]):
    """*byok_client*, or None when it must not get *images*: its provider has no
    image-capable model (Nebius, a gateway, a custom endpoint), so the call
    runs on the server key."""
    if byok_client is not None and images and byok_client.vision_model is None:
        logger.warning(
            "Images: no image-capable %s model for the user's key; using the server key",
            byok_client.provider,
        )
        return None
    return byok_client


@contextlib.contextmanager
def _on_server_key(in_place_of_user_key: bool):
    """Run a call the server key makes in place of the user's: its usage is not
    counted on their provider, and its errors are marked as the server's."""
    if not in_place_of_user_key:
        yield
        return
    # Charged to the turn's chat-cap accounts, so not made past a cap.
    cap_refusal = usage_caps.fallback_refusal()
    token = current_byok.set(None)
    try:
        if cap_refusal is not None:
            raise usage_caps.RateLimitError(cap_refusal["message"])
        yield
    except Exception as exc:
        exc.server_key_fallback = True
        raise
    finally:
        current_byok.reset(token)


def _named(operation: str):
    """Log a method's LLM calls as *operation* unless the caller named them
    (``llm.tracking.call_site``)."""
    def decorate(method):
        @functools.wraps(method)
        def named(*args, **kwargs):
            with call_site(operation):
                return method(*args, **kwargs)
        return named
    return decorate


def _rejects_images(exc: Exception) -> bool:
    """Whether *exc* is a provider's HTTP 400 about the image input. The SDK
    error text carries the provider's message and code, which name the image
    (OpenAI ``invalid_image*`` / "image_url is only supported by certain
    models", Anthropic "image exceeds 5 MB maximum"); a context-length or
    parameter 400 does not."""
    return getattr(exc, "status_code", None) == 400 and "image" in str(exc).lower()


class LLMProvider:
    """The call machinery over one BAF ``LLMOpenAI`` instance (or a test
    double exposing ``predict`` and optionally an OpenAI-shaped ``client``)."""

    def __init__(self, llm_instance: Any, model_name: Optional[str] = None) -> None:
        self._llm = llm_instance
        self._model = model_name or getattr(llm_instance, "name", MODEL_CLASSIFIER)
        self.tracker = tracking.get_tracker()

    @property
    def client(self) -> Any:
        """The shared OpenAI SDK client of the wrapped instance, or None."""
        return getattr(self._llm, 'client', None)

    @property
    def model_name(self) -> str:
        return self._model

    def _record(
        self, usage: Any, model: str, started: Optional[float] = None, finish_reason: Optional[str] = None,
    ) -> None:
        """Record a completion's real usage (best effort); *started* is the
        call's ``time.monotonic()`` start, for its duration."""
        if usage is None:
            return
        try:
            self.tracker.record_from_usage(
                usage, model=model, finish_reason=finish_reason,
                seconds=None if started is None else time.monotonic() - started,
            )
        except Exception as exc:
            logger.debug(f"Token tracking failed (best-effort): {exc}")

    def _create(self, client: Any, kwargs: Dict[str, Any]) -> str:
        """One ``chat.completions.create`` call: track, check refusal, return the text.
        Raises ``OutputTruncated`` when a JSON-mode reply stopped at the token cap."""
        started = time.monotonic()
        completion = client.chat.completions.create(**kwargs)
        finish_reason = getattr(completion.choices[0], "finish_reason", None) if completion.choices else None
        self._record(getattr(completion, "usage", None), kwargs["model"], started, finish_reason)
        if not completion.choices:
            return ""
        raise_if_openai_refusal(completion.choices[0])
        if "response_format" in kwargs and finish_reason == "length":
            raise OutputTruncated(f"JSON reply truncated at the completion cap ({kwargs['model']})")
        return completion.choices[0].message.content or ""

    # ------------------------------------------------------------------
    # Text and JSON
    # ------------------------------------------------------------------

    def _predict(self, prompt: str, **kwargs) -> str:
        """``predict`` of an instance without a client (a test double); it
        exposes no usage, so the tokens are estimated."""
        started = time.monotonic()
        response = self._llm.predict(prompt, **kwargs)
        self.tracker.record_estimate(prompt, response, model=self._model, seconds=time.monotonic() - started)
        return response

    @_named("complete")
    def complete(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        json_mode: bool = False,
        temperature: float = LLM_TEMPERATURE,
        max_tokens: Optional[int] = None,
        images: Sequence[str] = (),
        system: Optional[str] = None,
    ) -> str:
        """One free-text (or JSON-mode) call, returning the text.

        ``model`` is a ``model_config`` tier; without one the server call
        uses the instance's model. ``images`` are data URLs sent with the
        prompt, routed as in :meth:`vision` (the server key when the user's
        cannot read them).
        ``system`` is a static instruction prefix: a system message, and a
        cached system block on an Anthropic key.
        """
        user_client = byok.get_active_client()
        byok_client = _image_capable(user_client, images)
        if byok_client is not None:
            return byok_client.predict_raw(
                prompt,
                model=model,
                json_mode=json_mode,
                temperature=temperature,
                reasoning_effort=reasoning_effort_for(model) if model else None,
                max_tokens=max_tokens,
                system=system,
                images=images,
            )
        with _on_server_key(user_client is not None):
            client = self.client
            if client is not None and hasattr(client, 'chat'):
                model = model or self._model
                messages = [{"role": "system", "content": system}] if system else []
                messages.append({"role": "user", "content": openai_content(prompt, images)})
                kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "max_completion_tokens": max_tokens or LLM_MAX_TOKENS_LARGE,
                    **sampling_params(model, temperature),
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                return self._create(client, kwargs)
            if images:
                raise LLMPredictionError("This LLM client cannot send images")
            if system:
                prompt = f"{system}\n\n{prompt}"
            return self._predict(prompt)

    @_named("vision")
    def vision(self, prompt: str, images: Sequence[str], *, timeout: float) -> str:
        """The file-conversion vision call (JSON mode).

        A user's key runs it on ``BYOKClient.vision_model`` (the ``vision``
        rule of the BYOK tier table): the official OpenAI endpoint gets the
        request as is, other providers go through their own client. A key
        that cannot read images (Nebius, a gateway, a custom endpoint) leaves
        the call to the server key and ``MODEL_VISION``.

        Raises:
            ImagesNotSupported: the provider rejected the image input (an
                HTTP 400 about the image); other errors propagate as is.
        """
        user_client = byok.get_active_client()
        byok_client = _image_capable(user_client, images)
        model = byok_client.vision_model if byok_client is not None else MODEL_VISION
        try:
            if byok_client is not None and byok_client.openai_client is None:
                return byok_client.vision(
                    prompt, images, temperature=_VISION_TEMPERATURE,
                    max_tokens=_VISION_MAX_TOKENS, timeout=timeout,
                )
            client = byok_client.openai_client if byok_client is not None else self.client
            if client is None:
                raise LLMPredictionError("No LLM client is available for vision")
            with _on_server_key(user_client is not None and byok_client is None):
                return self._create(client, {
                    "model": model,
                    "messages": [{"role": "user", "content": openai_content(prompt, images)}],
                    "response_format": {"type": "json_object"},
                    **_vision_params(model),
                    "timeout": timeout,
                })
        except Exception as exc:
            if _rejects_images(exc):
                raise ImagesNotSupported(model, str(exc)) from exc
            raise

    # ------------------------------------------------------------------
    # Structured outputs
    # ------------------------------------------------------------------

    def supports_structured_outputs(self) -> bool:
        """Whether :meth:`parse` uses the OpenAI Structured Outputs API (else JSON mode)."""
        byok_client = byok.get_active_client()
        if byok_client is not None:
            return byok_client.openai_client is not None
        client = self.client
        return client is not None and hasattr(client, 'beta') and hasattr(client.beta, 'chat')

    def model_for(self, model: Optional[str] = None) -> Tuple[str, str]:
        """``(provider, model)`` a call requesting the tier *model* runs on: the
        user's key's provider and the model it maps the tier to (their chosen
        model, else the provider's tier default), else the server's OpenAI model."""
        requested = model or self._model
        cfg = get_current()
        if cfg is None:
            return "openai", requested
        return cfg.provider, byok.resolve_model(cfg.provider, requested, cfg.model)

    @_named("parse")
    def parse(
        self,
        messages: List[Dict[str, Any]],
        schema: Type[BaseModel],
        *,
        temperature: float = 0.2,
        max_tokens: int = 8192,
        model: Optional[str] = None,
    ) -> BaseModel:
        """One structured-output attempt, validated into *schema*.

        OpenAI's Structured Outputs API when available; otherwise JSON mode
        plus validation (the schema rides in the prompt).

        Raises:
            OutputTruncated: the reply hit ``max_tokens``.
            ModelRefusal: the model declined.
            LLMPredictionError: the reply parsed to nothing.
            ValueError: the reply had no choices.
        """
        effective_model = model or self._model
        # BYOK: a user who saved a key pays for this call too.
        byok_client = byok.get_active_client()
        if byok_client is not None:
            client = byok_client.openai_client
            if client is None:
                # Anthropic / Mistral / custom endpoint: JSON mode + validation.
                # Static system prompt + schema form the prefix (a cached
                # system block on Anthropic), ahead of the per-message content.
                system = "\n".join(m["content"] for m in messages if m["role"] == "system")
                system += (
                    "\n\nReturn ONLY a JSON object matching this JSON schema:\n"
                    + json.dumps(schema.model_json_schema())
                )
                prompt = "\n".join(m["content"] for m in messages if m["role"] != "system")
                raw = byok_client.predict_raw(
                    prompt, model=effective_model, json_mode=True,
                    temperature=temperature, max_tokens=max_tokens, system=system,
                )
                return validate_llm_json(schema, byok._strip_code_fences(raw))
            effective_model = self.model_for(model)[1]
        else:
            client = self.client
        if client is None or not hasattr(client, 'beta'):
            prompt = "\n".join(m["content"] for m in messages)
            return validate_llm_json(schema, self._predict(prompt))

        parse_kwargs: Dict[str, Any] = {
            "model": effective_model,
            "messages": messages,
            "response_format": schema,
            "max_completion_tokens": max_tokens,
            **sampling_params(effective_model, temperature),
        }
        started = time.monotonic()
        try:
            completion = client.beta.chat.completions.parse(**parse_kwargs)
        except LengthFinishReasonError as exc:
            # A truncated parse is still billed.
            self._record(exc.completion.usage, effective_model, started, "length")
            raise OutputTruncated(
                f"Structured output truncated at max_tokens={max_tokens}"
            ) from exc

        self._record(
            getattr(completion, 'usage', None), effective_model, started,
            completion.choices[0].finish_reason if completion.choices else None,
        )

        if not completion.choices:
            raise ValueError("LLM returned no choices (possible content filter)")

        raise_if_openai_refusal(completion.choices[0])
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise LLMPredictionError("LLM returned empty structured output")
        return parsed

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def stream(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        model: Optional[str] = None,
        temperature: float = LLM_TEXT_TEMPERATURE,
        max_tokens: int = LLM_MAX_TOKENS_TEXT,
    ) -> Iterator[str]:
        """A reply as text chunks.

        The request is sent before this returns, so a failed call raises
        here, not mid-iteration. An Anthropic key's reply (another chunk
        shape) and a client-less instance come as one chunk. Iteration raises
        ``ModelRefusal`` at the end when the model declined.
        """
        # Named now: the usage is recorded when the caller finishes reading.
        site = current_call_site() or "stream"
        started = time.monotonic()
        byok_client = byok.get_active_client()
        if byok_client is not None:
            with call_site(site):
                streamed = byok_client.stream(
                    f"{system_prompt}\n\n{prompt}" if system_prompt else prompt,
                    model=model, temperature=temperature, max_tokens=max_tokens,
                )
                if streamed is not None:
                    return self._stream_chunks(*streamed, site=site, started=started)
                text = byok_client.predict_raw(
                    prompt,
                    model=model,
                    json_mode=False,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    system=system_prompt or None,
                )
            return iter([text] if text else [])
        client = self.client
        if client is None or not hasattr(client, 'chat'):
            with call_site(site):
                response = self._predict(prompt)
            return iter([response if isinstance(response, str) else str(response)])

        effective_model = model or self._model
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        events = client.chat.completions.create(
            model=effective_model,
            messages=messages,
            max_completion_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            **sampling_params(effective_model, temperature),
        )
        return self._stream_chunks(events, effective_model, site=site, started=started)

    def _stream_chunks(self, events: Any, model: str, *, site: str, started: float) -> Iterator[str]:
        usage = None
        refusal = ""
        finish_reason = None
        produced = False
        try:
            for event in events:
                if getattr(event, 'usage', None) is not None:
                    usage = event.usage
                if not event.choices:
                    continue
                finish_reason = getattr(event.choices[0], 'finish_reason', None) or finish_reason
                delta = event.choices[0].delta
                delta_refusal = getattr(delta, 'refusal', None)
                if isinstance(delta_refusal, str):
                    refusal += delta_refusal
                content = getattr(delta, 'content', None)
                if content:
                    produced = True
                    yield content
        finally:
            with call_site(site):
                self._record(usage, model, started, finish_reason)
        if not produced:
            raise_if_openai_refusal({"message": {"refusal": refusal}, "finish_reason": finish_reason})


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_provider: Optional[LLMProvider] = None
_provider_lock = threading.Lock()


def get_provider(
    llm_instance: Any = None,
    model_name: str = MODEL_CLASSIFIER,
) -> Optional[LLMProvider]:
    """Get or create the global LLMProvider singleton (the shared ``gpt``).

    On first call, pass the LLM instance to initialize.  Subsequent calls
    return the existing provider.
    """
    global _provider
    if _provider is not None:
        return _provider
    if llm_instance is None:
        return None
    with _provider_lock:
        if _provider is None:
            _provider = LLMProvider(llm_instance, model_name)
    return _provider
