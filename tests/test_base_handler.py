"""Tests for BaseDiagramHandler utilities -- JSON cleaning, validation, error classification."""
import pytest
import json

from diagram_handlers.core.base_handler import (
    validate_spec, LLMPredictionError,
    SINGLE_CLASS_REQUIRED, SINGLE_CLASS_OPTIONAL,
    SYSTEM_CLASS_REQUIRED, SYSTEM_CLASS_OPTIONAL,
    MODIFICATION_REQUIRED, MODIFICATION_INNER_REQUIRED,
    BaseDiagramHandler,
)
from common.errors import classify_error


# ---------------------------------------------------------------------------
# Concrete test handler subclass
# ---------------------------------------------------------------------------

class _TestHandler(BaseDiagramHandler):
    def get_diagram_type(self):
        return "TestDiagram"

    def get_system_prompt(self):
        return "Test prompt"

    def _build_single_element(self, *a, **kw):
        return {}

    def _build_system(self, *a, **kw):
        return {}

    def generate_fallback_element(self, *a):
        return {}

    def generate_fallback_system(self):
        return {}


class _FakeLLM:
    """Minimal LLM stub with a .predict() method."""
    def __init__(self, response="{}"):
        self.response = response

    def predict(self, prompt):
        return self.response


@pytest.fixture
def handler():
    return _TestHandler(_FakeLLM())


# =========================================================================
# 1-5. validate_spec
# =========================================================================

class TestValidateSpec:
    def test_valid_single_class(self):
        errors = validate_spec({"className": "User"}, SINGLE_CLASS_REQUIRED)
        assert errors == []

    def test_missing_required_key(self):
        errors = validate_spec({}, SINGLE_CLASS_REQUIRED)
        assert len(errors) == 1
        assert "className" in errors[0]
        assert "missing" in errors[0].lower()

    def test_wrong_type(self):
        errors = validate_spec({"className": 123}, SINGLE_CLASS_REQUIRED)
        assert len(errors) == 1
        assert "str" in errors[0]
        assert "int" in errors[0]

    def test_optional_keys_accepted(self):
        spec = {"className": "User", "attributes": [], "methods": []}
        errors = validate_spec(spec, SINGLE_CLASS_REQUIRED, SINGLE_CLASS_OPTIONAL)
        assert errors == []

    def test_optional_key_wrong_type(self):
        spec = {"className": "User", "attributes": "not_a_list"}
        errors = validate_spec(spec, SINGLE_CLASS_REQUIRED, SINGLE_CLASS_OPTIONAL)
        assert len(errors) == 1
        assert "attributes" in errors[0]

    def test_not_a_dict(self):
        errors = validate_spec("string", SINGLE_CLASS_REQUIRED)
        assert len(errors) == 1
        assert "JSON object" in errors[0]

    def test_system_class_required(self):
        errors = validate_spec({"classes": []}, SYSTEM_CLASS_REQUIRED)
        assert errors == []

    def test_system_class_missing(self):
        errors = validate_spec({}, SYSTEM_CLASS_REQUIRED)
        assert any("classes" in e for e in errors)


# =========================================================================
# 11-13. clean_json_response
# =========================================================================

class TestCleanJsonResponse:
    def test_strips_json_fences(self, handler):
        raw = '```json\n{"key": "value"}\n```'
        assert handler.clean_json_response(raw) == '{"key": "value"}'

    def test_leading_prose_before_json(self, handler):
        raw = 'Here is the result:\n{"key": "value"}'
        result = handler.clean_json_response(raw)
        assert result == '{"key": "value"}'

    def test_python_fences(self, handler):
        raw = '```python\n{"className": "User"}\n```'
        # ```python is handled by the generic ``` strip (starts with ```)
        result = handler.clean_json_response(raw)
        assert '"className"' in result
        parsed = json.loads(result)
        assert parsed["className"] == "User"

    def test_plain_json(self, handler):
        raw = '{"a": 1}'
        assert handler.clean_json_response(raw) == '{"a": 1}'

    def test_array_response(self, handler):
        raw = 'Some text [1, 2, 3]'
        result = handler.clean_json_response(raw)
        assert result == '[1, 2, 3]'


# =========================================================================
# 14-15. parse_json_safely
# =========================================================================

class TestParseJsonSafely:
    def test_valid_json(self, handler):
        result = handler.parse_json_safely('{"key": "value"}')
        assert result == {"key": "value"}

    def test_invalid_json_returns_none(self, handler):
        result = handler.parse_json_safely('not json at all')
        assert result is None

    def test_json_array(self, handler):
        result = handler.parse_json_safely('[1, 2, 3]')
        assert result == [1, 2, 3]


# =========================================================================
# 16-17. _error_response
# =========================================================================

class TestErrorResponse:
    def test_known_error_code(self, handler):
        resp = handler._error_response("parse_error")
        assert resp["error"] is True
        assert resp["errorCode"] == "parse_error"
        assert resp["retryable"] is True
        assert resp["diagramType"] == "TestDiagram"
        assert "suggestedRecovery" in resp

    def test_unknown_string_falls_back(self, handler):
        resp = handler._error_response("Something unexpected happened")
        assert resp["errorCode"] == "generation_error"
        assert resp["message"] == "Something unexpected happened"

    def test_explicit_code_keyword(self, handler):
        resp = handler._error_response("custom msg", code="timeout")
        assert resp["errorCode"] == "timeout"
        assert resp["message"] == "custom msg"

    def test_retryable_override(self, handler):
        resp = handler._error_response("llm_failure", retryable=False)
        assert resp["retryable"] is False

    def test_details_appended(self, handler):
        resp = handler._error_response("parse_error", "extra context")
        assert "extra context" in resp["message"]


# =========================================================================
# 18. _classify_error
# =========================================================================

class TestClassifyError:
    """Tests for the unified classify_error() from the errors module.

    The classification logic was previously on BaseDiagramHandler._classify_error
    and is now in errors.classify_error.
    """

    def test_timeout(self, handler):
        assert classify_error(Exception("request timed out")).value == "timeout"

    def test_timeout_keyword(self, handler):
        assert classify_error(Exception("timeout exceeded")).value == "timeout"

    def test_json_parse(self, handler):
        assert classify_error(Exception("json decode error")).value == "parse_error"

    def test_parse_keyword(self, handler):
        assert classify_error(Exception("could not parse response")).value == "parse_error"

    def test_validation_error(self, handler):
        assert classify_error(Exception("validation failed")).value == "validation_error"

    def test_schema_keyword(self, handler):
        assert classify_error(Exception("schema mismatch")).value == "validation_error"

    def test_llm_prediction_error(self, handler):
        assert classify_error(LLMPredictionError("boom")).value == "llm_failure"

    def test_generic_exception(self, handler):
        assert classify_error(Exception("something else")).value == "unknown"


# =========================================================================
# 19-21. validate_modification_spec
# =========================================================================

class TestValidateModificationSpec:
    def test_valid_single_modification(self, handler):
        spec = {
            "modification": {
                "action": "modify_class",
                "target": {"className": "User"},
                "changes": {"name": "Admin"},
            }
        }
        result = handler.validate_modification_spec(spec)
        assert result is spec

    def test_valid_batch_modifications(self, handler):
        spec = {
            "modifications": [
                {"action": "add_attribute", "target": {"className": "User"}},
                {"action": "remove_method", "target": {"className": "Order"}},
            ]
        }
        result = handler.validate_modification_spec(spec)
        assert result is spec

    def test_missing_inner_keys_raises(self, handler):
        spec = {
            "modification": {
                "action": "modify_class",
                # "target" is missing
            }
        }
        with pytest.raises(ValueError, match="target"):
            handler.validate_modification_spec(spec)

    def test_missing_modification_key_raises(self, handler):
        spec = {"something_else": True}
        with pytest.raises(ValueError, match="missing"):
            handler.validate_modification_spec(spec)

    def test_batch_with_invalid_inner_keeps_valid(self, handler):
        """Skip-bad-keep-good: a batch with one valid + one invalid entry
        should drop the invalid one, keep the valid one, and surface the
        skip via ``_skipped_modifications``. The user gets a partial
        result instead of a fabricated 'modify_class against Unknown'
        fallback that hides the failure entirely.
        """
        spec = {
            "modifications": [
                {"action": "ok", "target": {"className": "X"}},
                {"target": {"className": "Y"}},  # missing "action"
            ]
        }
        result = handler.validate_modification_spec(spec)
        assert result is spec
        assert len(result["modifications"]) == 1
        assert result["modifications"][0]["target"]["className"] == "X"
        assert "_skipped_modifications" in result
        assert len(result["_skipped_modifications"]) == 1
        skipped = result["_skipped_modifications"][0]
        assert skipped["index"] == 1
        assert "action" in skipped["reason"]

    def test_batch_with_all_invalid_inner_raises(self, handler):
        """When *every* batch entry is invalid there's nothing to apply,
        so historical behaviour (raise) still applies — the outer
        fallback path then surfaces the failure to the user.
        """
        spec = {
            "modifications": [
                {"target": {"className": "X"}},  # missing "action"
                {"target": {"className": "Y"}},  # missing "action"
            ]
        }
        with pytest.raises(ValueError, match="All 2 modification entries"):
            handler.validate_modification_spec(spec)


# =========================================================================
# 22. extract_name_from_request
# =========================================================================

class TestExtractNameFromRequest:
    def test_create_direct(self, handler):
        """'create User' extracts 'User'."""
        assert handler.extract_name_from_request("create User") == "User"

    def test_add_with_article_and_classifier(self, handler):
        """'add a class Order' -- 'a' is in skip list, so loop continues;
        no other trigger word matches -> returns default."""
        result = handler.extract_name_from_request("add a class Order")
        # The method skips 'a' but doesn't look past the immediate next word
        # when it's in the skip list; returns default.
        assert isinstance(result, str)

    def test_make_direct(self, handler):
        """'make Product' extracts 'Product'."""
        assert handler.extract_name_from_request("make Product") == "Product"

    def test_generate_with_following_word(self, handler):
        """'generate Employee record' -- next_word 'Employee' not in skip list,
        i+2 exists, returns words[i+2].capitalize() = 'Record'."""
        assert handler.extract_name_from_request("generate Employee record") == "Record"

    def test_no_trigger_returns_default(self, handler):
        """No trigger word -> returns 'New' (default)."""
        assert handler.extract_name_from_request("please do something") == "New"

    def test_custom_default(self, handler):
        assert handler.extract_name_from_request("nothing here", default="Fallback") == "Fallback"

    def test_new_keyword(self, handler):
        """'new Item' extracts 'Item'."""
        assert handler.extract_name_from_request("new Item") == "Item"


# =========================================================================
# Transport failures are retried once, by the client
# =========================================================================

def test_an_upstream_outage_costs_one_round_of_client_retries(monkeypatch):
    """During a 503 outage one two-pass generation made 16 HTTP calls and slept
    about 24 s: the handler retried, and fell back to a single pass, on top of
    the shared client's own retries."""
    from types import SimpleNamespace

    import httpx
    import openai

    from diagram_handlers.types.state_machine_handler import StateMachineHandler
    from llm import retry
    from schemas.state_machine import SystemStateMachineSpec

    calls = []
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    def outage(**_kwargs):
        calls.append(1)
        raise openai.InternalServerError("upstream 503", response=httpx.Response(503, request=request), body=None)

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=outage)),
        beta=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=outage))),
    )
    retry.patch_openai_client_for_retry(client, label="test")
    monkeypatch.setattr("time.sleep", lambda _s: None)
    handler = StateMachineHandler(SimpleNamespace(name="gpt-x", client=client, predict=lambda *a, **k: outage()))

    with pytest.raises(LLMPredictionError):
        handler.predict_two_pass_structured(
            "x" * 300, "SYS", "REASON", SystemStateMachineSpec,
            raw_request="x" * 300, model="gpt-x", reasoning_model="gpt-x",
        )

    assert len(calls) == retry.MAX_ATTEMPTS


def test_a_transport_failure_of_a_structured_call_is_not_retried_by_the_handler(monkeypatch):
    """The structured call retried a timeout the client had already retried."""
    from types import SimpleNamespace

    import httpx
    import openai

    from schemas.state_machine import SystemStateMachineSpec

    calls = []

    def timeout(**_kwargs):
        calls.append(1)
        raise openai.APITimeoutError(request=httpx.Request("POST", "https://api.openai.com/v1"))

    client = SimpleNamespace(beta=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=timeout))))
    monkeypatch.setattr("time.sleep", lambda _s: None)
    handler = _TestHandler(SimpleNamespace(name="gpt-x", client=client))

    with pytest.raises(LLMPredictionError):
        handler.predict_structured("make it", SystemStateMachineSpec, max_retries=1)

    assert len(calls) == 1


def test_a_class_diagram_during_an_outage_builds_no_stub_classes(monkeypatch):
    """During a 503 outage a class diagram went on to the per-class fallback:
    one more failing call per class, then name-only stub classes the reply
    blamed on a malformed answer."""
    from types import SimpleNamespace

    import httpx
    import openai

    from diagram_handlers.types.class_diagram_handler import ClassDiagramHandler
    from llm import retry

    calls = []
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    def outage(*_args, **_kwargs):
        calls.append(1)
        raise openai.InternalServerError("upstream 503", response=httpx.Response(503, request=request), body=None)

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=outage)),
        beta=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=outage))),
    )
    retry.patch_openai_client_for_retry(client, label="test")
    monkeypatch.setattr("time.sleep", lambda _s: None)
    # BAF's predict() goes through the same patched create.
    llm = SimpleNamespace(name="gpt-x", client=client, predict=lambda *a, **k: client.chat.completions.create())
    request_text = "Create a library system with members, books, loans, and authors"

    reply = ClassDiagramHandler(llm).generate_complete_system(request_text, raw_request=request_text)

    assert reply["action"] == "assistant_message"
    assert "systemSpec" not in reply
    assert len(calls) == retry.MAX_ATTEMPTS
