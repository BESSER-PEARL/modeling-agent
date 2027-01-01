"""Tests for the file conversion handler."""

import base64
import json
import pytest

from ingestion.file_conversion_handler import (
    convert_file_to_diagram_spec,
    detect_file_type,
    detect_plantuml_diagram_type,
    _resolve_diagram_type,
    _parse_llm_response,
    CONVERTIBLE_DIAGRAM_TYPES,
)


# ── File type detection ──────────────────────────────────────────────────────


class TestDetectFileType:
    """Tests for detect_file_type()."""

    def test_plantuml_by_extension_puml(self):
        assert detect_file_type("diagram.puml") == "plantuml"

    def test_plantuml_by_extension_plantuml(self):
        assert detect_file_type("model.plantuml") == "plantuml"

    def test_plantuml_by_extension_pu(self):
        assert detect_file_type("test.pu") == "plantuml"

    def test_plantuml_by_content(self):
        content = "@startuml\nclass User {\n  +name: String\n}\n@enduml"
        assert detect_file_type("model.txt", content) == "plantuml"

    def test_kg_turtle_extension(self):
        assert detect_file_type("ontology.ttl") == "knowledge_graph"

    def test_kg_rdf_extension(self):
        assert detect_file_type("data.rdf") == "knowledge_graph"

    def test_kg_owl_extension(self):
        assert detect_file_type("ontology.owl") == "knowledge_graph"

    def test_kg_jsonld_extension(self):
        assert detect_file_type("data.jsonld") == "knowledge_graph"

    def test_kg_turtle_by_content(self):
        content = '@prefix ex: <http://example.org/> .\nex:Person a rdfs:Class .'
        assert detect_file_type("data.txt", content) == "knowledge_graph"

    def test_kg_rdf_xml_by_content(self):
        content = '<?xml version="1.0"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        assert detect_file_type("data.txt", content) == "knowledge_graph"

    def test_kg_jsonld_by_content(self):
        content = '{"@context": "http://schema.org/", "@type": "Person", "name": "John"}'
        assert detect_file_type("data.txt", content) == "knowledge_graph"

    def test_kg_neo4j_json_by_content(self):
        content = '{"nodes": [{"id": 1}], "relationships": [{"type": "KNOWS"}]}'
        assert detect_file_type("export.txt", content) == "knowledge_graph"

    def test_json_defaults_to_kg(self):
        assert detect_file_type("data.json") == "knowledge_graph"

    def test_image_png(self):
        assert detect_file_type("diagram.png") == "image"

    def test_image_jpg(self):
        assert detect_file_type("photo.jpg") == "image"

    def test_image_jpeg(self):
        assert detect_file_type("photo.jpeg") == "image"

    def test_image_webp(self):
        assert detect_file_type("screenshot.webp") == "image"

    def test_unknown_extension(self):
        assert detect_file_type("data.xyz") == "unknown"

    def test_no_extension_no_content(self):
        assert detect_file_type("README") == "unknown"

    def test_empty_filename(self):
        assert detect_file_type("") == "unknown"

    def test_generic_text_fallback(self):
        assert detect_file_type("notes.txt", "just some random text") == "unknown"


# ── File conversion ──────────────────────────────────────────────────────────


def _make_b64(text: str) -> str:
    """Encode text as base64."""
    return base64.b64encode(text.encode("utf-8")).decode("utf-8")


def _mock_llm_predict(prompt: str) -> str:
    """Mock LLM that returns a valid system spec JSON."""
    return json.dumps({
        "classes": [
            {
                "className": "User",
                "attributes": [
                    {"name": "id", "type": "int", "visibility": "private"},
                    {"name": "username", "type": "String", "visibility": "public"},
                    {"name": "email", "type": "String", "visibility": "public"},
                ],
                "methods": [],
            },
            {
                "className": "Order",
                "attributes": [
                    {"name": "orderId", "type": "int", "visibility": "private"},
                    {"name": "total", "type": "double", "visibility": "public"},
                ],
                "methods": [
                    {
                        "name": "calculateTotal",
                        "returnType": "double",
                        "visibility": "public",
                        "parameters": [],
                    }
                ],
            },
        ],
        "relationships": [
            {
                "type": "association",
                "source": "User",
                "target": "Order",
                "name": "places",
                "sourceMultiplicity": "1",
                "targetMultiplicity": "*",
            }
        ],
    })


def _mock_llm_predict_bad_json(prompt: str) -> str:
    """Mock LLM that returns invalid JSON."""
    return "This is not JSON at all!"


def _mock_llm_predict_empty_classes(prompt: str) -> str:
    """Mock LLM that returns a spec with no classes."""
    return json.dumps({"classes": [], "relationships": []})


def _mock_llm_predict_raises(prompt: str) -> str:
    """Mock LLM that raises an exception."""
    raise RuntimeError("API rate limit exceeded")


class TestConvertFilePlantuml:
    """Test PlantUML file conversion."""

    def test_plantuml_successful_conversion(self):
        puml = "@startuml\nclass User {\n  +name: String\n}\n@enduml"
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(puml),
            filename="model.puml",
            llm_predict=_mock_llm_predict,
        )
        assert result["action"] == "inject_complete_system"
        assert result["diagramType"] == "ClassDiagram"
        assert len(result["systemSpec"]["classes"]) == 2
        assert len(result["systemSpec"]["relationships"]) == 1
        assert "2 class" in result["message"]
        assert "model.puml" in result["message"]

    def test_plantuml_txt_extension_detected_by_content(self):
        puml = "@startuml\nclass Foo {}\n@enduml"
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(puml),
            filename="model.txt",
            llm_predict=_mock_llm_predict,
        )
        assert result["action"] == "inject_complete_system"


class TestConvertFileKnowledgeGraph:
    """Test Knowledge Graph file conversion."""

    def test_turtle_file_conversion(self):
        ttl = "@prefix ex: <http://example.org/> .\nex:Person a rdfs:Class ."
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(ttl),
            filename="ontology.ttl",
            llm_predict=_mock_llm_predict,
        )
        assert result["action"] == "inject_complete_system"
        assert result["diagramType"] == "ClassDiagram"

    def test_rdf_file_conversion(self):
        rdf = '<?xml version="1.0"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"></rdf:RDF>'
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(rdf),
            filename="data.rdf",
            llm_predict=_mock_llm_predict,
        )
        assert result["action"] == "inject_complete_system"


class TestConvertFileImage:
    """Test image file conversion."""

    def test_image_without_api_key_returns_error(self):
        # A small 1x1 PNG
        png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        result = convert_file_to_diagram_spec(
            file_content_b64=png_b64,
            filename="diagram.png",
            llm_predict=_mock_llm_predict,
            llm_vision_predict=None,
        )
        assert result["action"] == "agent_error"
        assert "vision" in result["message"].lower() or "api key" in result["message"].lower()

    _PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="

    @staticmethod
    def _vision(message: dict, finish_reason: str = "stop"):
        """``LLMProvider.vision`` over a shared client that always answers *message*."""
        from types import SimpleNamespace

        from llm.provider import LLMProvider

        choice = SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(**message))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **_kw: SimpleNamespace(choices=[choice], usage=None),
        )))
        return LLMProvider(SimpleNamespace(name="gpt-4o", client=client)).vision

    def test_image_refusal_returns_declined_message_not_no_content(self):
        # The vision model actively REFUSED (finish=stop, refusal set). The old
        # path flattened this into "returned no content" — misleading a user
        # whose benign mockup was refused. We now say it was declined.
        result = convert_file_to_diagram_spec(
            file_content_b64=self._PNG_B64,
            filename="mockup.png",
            llm_predict=_mock_llm_predict,
            llm_vision_predict=self._vision(
                {"content": None, "refusal": "I'm sorry, I can't assist with that."}
            ),
        )
        assert result["action"] == "agent_error"
        msg = result["message"].lower()
        assert "declined" in msg
        assert "no content" not in msg

    def test_image_empty_content_keeps_retryable_no_content_message(self):
        # A genuinely empty reply (no refusal) stays the retryable "no content"
        # message — retrying the same image often succeeds.
        result = convert_file_to_diagram_spec(
            file_content_b64=self._PNG_B64,
            filename="mockup.png",
            llm_predict=_mock_llm_predict,
            llm_vision_predict=self._vision({"content": None, "refusal": None}),
        )
        assert result["action"] == "agent_error"
        msg = result["message"].lower()
        assert "no content" in msg
        assert "declined" not in msg


    @staticmethod
    def _empty_vision(prompt, images, timeout):
        return ""

    @staticmethod
    def _declining_vision(prompt, images, timeout):
        from common.errors import ModelRefusal

        raise ModelRefusal("mistral", "content_filter")

    @pytest.mark.parametrize("vision, line", [
        ("_empty_vision", "null content"),
        ("_declining_vision", "declined the image"),
    ])
    def test_the_log_names_the_model_a_users_key_ran_on(self, caplog, vision, line):
        """The lines named the server's MODEL_VISION while the Mistral key's
        image model served the call."""
        from llm import byok

        token = byok.set_current("mistral", "ms-user")
        try:
            with caplog.at_level("WARNING", logger="ingestion.file_conversion_handler"):
                convert_file_to_diagram_spec(
                    file_content_b64=self._PNG_B64, filename="mockup.png",
                    llm_predict=_mock_llm_predict, llm_vision_predict=getattr(self, vision),
                )
        finally:
            byok.reset_current(token)
        logged = [r.getMessage() for r in caplog.records if line in r.getMessage()]
        assert logged and all("model=mistral-large-latest" in m for m in logged)


class TestConvertFileEdgeCases:
    """Test error handling and edge cases."""

    def test_parse_llm_response_none_is_graceful(self):
        # An empty/None vision reply must NOT crash on .strip() — it should
        # return a clean, retryable agent_error (regression: the image->GUI
        # vision call returned None and crashed with NoneType.strip()).
        for bad in (None, "", "   "):
            result = _parse_llm_response(bad, "page.png", "image")
            assert result["action"] == "agent_error"
            msg = result["message"].lower()
            assert "couldn't read" in msg or "no content" in msg

    def test_invalid_base64_returns_error(self):
        result = convert_file_to_diagram_spec(
            file_content_b64="not-valid-base64!!!",
            filename="model.puml",
            llm_predict=_mock_llm_predict,
        )
        assert result["action"] == "agent_error"

    def test_bad_json_from_llm_returns_error(self):
        puml = "@startuml\nclass User {}\n@enduml"
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(puml),
            filename="model.puml",
            llm_predict=_mock_llm_predict_bad_json,
        )
        assert result["action"] == "agent_error"

    def test_empty_classes_returns_error(self):
        puml = "@startuml\n@enduml"
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(puml),
            filename="model.puml",
            llm_predict=_mock_llm_predict_empty_classes,
        )
        assert result["action"] == "agent_error"

    def test_llm_exception_returns_error(self):
        puml = "@startuml\nclass User {}\n@enduml"
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(puml),
            filename="model.puml",
            llm_predict=_mock_llm_predict_raises,
        )
        assert result["action"] == "agent_error"

    def test_unknown_file_type_with_text_attempts_generic(self):
        content = "Entity User has name, email. Entity Order has total."
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(content),
            filename="schema.txt",
            llm_predict=_mock_llm_predict,
        )
        # Should attempt generic text conversion and succeed with mock
        assert result["action"] == "inject_complete_system"

    def test_unknown_file_type_binary_returns_error(self):
        # Binary content that can't be decoded as UTF-8
        binary_b64 = base64.b64encode(bytes(range(128, 256))).decode("utf-8")
        result = convert_file_to_diagram_spec(
            file_content_b64=binary_b64,
            filename="data.bin",
            llm_predict=_mock_llm_predict,
        )
        assert result["action"] == "agent_error"

    def test_relationship_with_missing_class_is_dropped(self):
        """Relationships referencing non-existent classes should be dropped."""
        def mock_predict_bad_rel(prompt: str) -> str:
            return json.dumps({
                "classes": [
                    {"className": "User", "attributes": [], "methods": []},
                ],
                "relationships": [
                    {
                        "type": "association",
                        "source": "User",
                        "target": "NonExistentClass",
                        "name": "broken",
                    }
                ],
            })

        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64("@startuml\nclass User {}\n@enduml"),
            filename="model.puml",
            llm_predict=mock_predict_bad_rel,
        )
        assert result["action"] == "inject_complete_system"
        assert len(result["systemSpec"]["relationships"]) == 0

    def test_message_includes_counts(self):
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64("@startuml\nclass Test {}\n@enduml"),
            filename="test.puml",
            llm_predict=_mock_llm_predict,
        )
        assert "2 class" in result["message"]
        assert "1 relationship" in result["message"]
        assert "5 attribute" in result["message"]


# ── Protocol integration (FileAttachment parsing) ────────────────────────────


class TestFileAttachmentParsing:
    """Test that the protocol adapter correctly parses file attachments."""

    def test_parse_v2_payload_with_attachments(self):
        from protocol.adapters import parse_v2_payload

        raw = {
            "action": "user_message",
            "protocolVersion": "2.0",
            "message": "Convert this file",
            "context": {"activeDiagramType": "ClassDiagram"},
            "attachments": [
                {
                    "filename": "model.puml",
                    "content": _make_b64("@startuml\nclass A {}\n@enduml"),
                    "mimeType": "text/plain",
                }
            ],
        }
        request = parse_v2_payload(raw)
        assert request.has_attachments
        assert len(request.attachments) == 1
        assert request.attachments[0].filename == "model.puml"
        assert request.attachments[0].mime_type == "text/plain"
        assert len(request.attachments[0].content_b64) > 0

    def test_parse_v2_payload_without_attachments(self):
        from protocol.adapters import parse_v2_payload

        raw = {
            "action": "user_message",
            "protocolVersion": "2.0",
            "message": "Create a User class",
            "context": {"activeDiagramType": "ClassDiagram"},
        }
        request = parse_v2_payload(raw)
        assert not request.has_attachments
        assert len(request.attachments) == 0

    def test_parse_v2_payload_with_invalid_attachments(self):
        from protocol.adapters import parse_v2_payload

        raw = {
            "action": "user_message",
            "protocolVersion": "2.0",
            "message": "Hello",
            "context": {},
            "attachments": [
                {"filename": "no_content.txt"},  # Missing content field
                "not_a_dict",  # Invalid type
                {"content": _make_b64("valid"), "filename": "ok.txt"},  # Valid
            ],
        }
        request = parse_v2_payload(raw)
        assert len(request.attachments) == 1
        assert request.attachments[0].filename == "ok.txt"

    def test_parse_v2_payload_attachments_not_a_list(self):
        from protocol.adapters import parse_v2_payload

        raw = {
            "action": "user_message",
            "protocolVersion": "2.0",
            "message": "Hello",
            "context": {},
            "attachments": "not_a_list",
        }
        request = parse_v2_payload(raw)
        assert not request.has_attachments


# ── PlantUML diagram type detection ──────────────────────────────────────────


class TestDetectPlantUMLDiagramType:
    """Tests for detect_plantuml_diagram_type()."""

    def test_class_diagram_keywords(self):
        puml = "@startuml\nclass User {\n  +name: String\n}\n@enduml"
        assert detect_plantuml_diagram_type(puml) == "ClassDiagram"

    def test_state_machine_keywords(self):
        puml = "@startuml\n[*] --> Idle\nIdle --> Active : start\nActive --> [*]\n@enduml"
        assert detect_plantuml_diagram_type(puml) == "StateMachineDiagram"

    def test_state_keyword(self):
        puml = "@startuml\nstate Idle\nstate Active\nIdle --> Active\n@enduml"
        assert detect_plantuml_diagram_type(puml) == "StateMachineDiagram"

    def test_object_diagram_keywords(self):
        puml = "@startuml\nobject user1\nobject order1\nuser1 : name = Alice\n@enduml"
        assert detect_plantuml_diagram_type(puml) == "ObjectDiagram"

    def test_inheritance_is_class(self):
        puml = "@startuml\nAnimal <|-- Dog\nAnimal <|-- Cat\n@enduml"
        assert detect_plantuml_diagram_type(puml) == "ClassDiagram"

    def test_composition_is_class(self):
        puml = "@startuml\nCar *-- Engine\n@enduml"
        assert detect_plantuml_diagram_type(puml) == "ClassDiagram"

    def test_no_keywords_leaves_the_type_to_the_model(self):
        puml = "@startuml\n@enduml"
        assert detect_plantuml_diagram_type(puml) is None

    @pytest.mark.parametrize("puml", [
        "@startuml\nstart\n:Place order;\nif (in stock?) then (yes)\n:Ship;\nendif\nstop\n@enduml",
        "@startuml\nAlice -> Bob: Hello\nBob --> Alice: Hi\n@enduml",
        "@startuml\nactor User\nUser --> (Login)\n@enduml",
        "@startuml\nstart\n:Update state of the order;\n:Pick class seats;\nstop\n@enduml",
    ], ids=["activity", "sequence", "use-case", "keywords-in-labels"])
    def test_activity_sequence_and_use_case_diagrams_get_no_keyword_type(self, puml):
        """An activity diagram came out as an object diagram (its ':' labels) and
        sequence and use-case diagrams as state machines (their '-->' arrows)."""
        assert detect_plantuml_diagram_type(puml) is None

    def test_mixed_class_and_state_prefers_class(self):
        puml = "@startuml\nclass Foo {}\n[*] --> Foo\n@enduml"
        assert detect_plantuml_diagram_type(puml) == "ClassDiagram"


# ── Diagram type resolution ─────────────────────────────────────────────────


class TestResolveDiagramType:
    """Tests for _resolve_diagram_type()."""

    def test_explicit_diagram_type_field(self):
        spec = {"diagramType": "StateMachineDiagram", "states": []}
        assert _resolve_diagram_type(spec, None) == "StateMachineDiagram"

    def test_expected_type_fallback(self):
        spec = {"classes": []}
        assert _resolve_diagram_type(spec, "ObjectDiagram") == "ObjectDiagram"

    def test_infer_state_machine_from_shape(self):
        spec = {
            "states": [{"stateName": "Idle", "stateType": "initial"}],
            "transitions": [],
        }
        assert _resolve_diagram_type(spec, None) == "StateMachineDiagram"

    def test_infer_object_diagram_from_shape(self):
        spec = {
            "objects": [{"objectName": "user1", "className": "User"}],
            "links": [],
        }
        assert _resolve_diagram_type(spec, None) == "ObjectDiagram"

    def test_infer_agent_diagram_from_intents(self):
        spec = {
            "intents": [{"intentName": "greet"}],
            "states": [{"stateName": "welcome", "type": "state", "replies": []}],
        }
        assert _resolve_diagram_type(spec, None) == "AgentDiagram"

    def test_infer_bpmn_from_shape(self):
        spec = {
            "nodes": [{"id": "start", "type": "startEvent"}],
            "flows": [],
        }
        assert _resolve_diagram_type(spec, None) == "BPMN"

    def test_explicit_bpmn_diagram_type(self):
        spec = {"diagramType": "BPMN", "nodes": []}
        assert _resolve_diagram_type(spec, None) == "BPMN"

    def test_default_to_class_diagram(self):
        spec = {"something": "else"}
        assert _resolve_diagram_type(spec, None) == "ClassDiagram"

    def test_explicit_type_overrides_shape(self):
        spec = {
            "diagramType": "ObjectDiagram",
            "states": [{"stateName": "A", "stateType": "initial"}],
        }
        assert _resolve_diagram_type(spec, None) == "ObjectDiagram"

    def test_invalid_diagram_type_falls_back(self):
        spec = {"diagramType": "InvalidType", "classes": []}
        assert _resolve_diagram_type(spec, "ClassDiagram") == "ClassDiagram"


# ── Multi-diagram type conversions ───────────────────────────────────────────


def _mock_llm_state_machine(prompt: str) -> str:
    """Mock LLM that returns a state machine spec."""
    return json.dumps({
        "diagramType": "StateMachineDiagram",
        "states": [
            {"stateName": "Idle", "stateType": "initial"},
            {"stateName": "Processing", "stateType": "regular"},
            {"stateName": "Done", "stateType": "final"},
        ],
        "transitions": [
            {"source": "Idle", "target": "Processing", "trigger": "start"},
            {"source": "Processing", "target": "Done", "trigger": "complete"},
        ],
    })


def _mock_llm_object_diagram(prompt: str) -> str:
    """Mock LLM that returns an object diagram spec."""
    return json.dumps({
        "diagramType": "ObjectDiagram",
        "objects": [
            {"objectName": "alice", "className": "User", "attributes": [{"name": "name", "value": "Alice"}]},
            {"objectName": "order1", "className": "Order", "attributes": [{"name": "total", "value": "99.99"}]},
        ],
        "links": [
            {"source": "alice", "target": "order1", "relationshipType": "association"},
        ],
    })


def _mock_llm_agent_diagram(prompt: str) -> str:
    """Mock LLM that returns an agent diagram spec."""
    return json.dumps({
        "diagramType": "AgentDiagram",
        "intents": [
            {"intentName": "greet", "trainingPhrases": ["hello", "hi"]},
            {"intentName": "order", "trainingPhrases": ["I want to order"]},
        ],
        "states": [
            {"stateName": "welcome", "type": "state", "replies": [{"text": "Hello!", "replyType": "text"}]},
            {"stateName": "order_flow", "type": "state", "replies": [{"text": "What would you like?", "replyType": "text"}]},
        ],
        "transitions": [
            {"source": "initial", "target": "welcome", "condition": "when_intent_matched", "conditionValue": "greet"},
        ],
    })


class TestStateMachineConversion:
    """Test state machine diagram conversion."""

    def test_plantuml_state_machine(self):
        puml = "@startuml\n[*] --> Idle\nIdle --> Processing : start\nProcessing --> [*]\n@enduml"
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(puml),
            filename="states.puml",
            llm_predict=_mock_llm_state_machine,
        )
        assert result["action"] == "inject_complete_system"
        assert result["diagramType"] == "StateMachineDiagram"
        assert len(result["systemSpec"]["states"]) == 3
        assert len(result["systemSpec"]["transitions"]) == 2
        assert "state" in result["message"].lower()

    def test_generic_text_to_state_machine(self):
        text = "The order goes from Created to Processing when paid, then to Shipped, then Delivered."
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(text),
            filename="workflow.txt",
            llm_predict=_mock_llm_state_machine,
        )
        assert result["action"] == "inject_complete_system"
        assert result["diagramType"] == "StateMachineDiagram"

    def test_state_machine_empty_states_error(self):
        def mock_empty_states(prompt: str) -> str:
            return json.dumps({"diagramType": "StateMachineDiagram", "states": [], "transitions": []})

        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64("@startuml\n@enduml"),
            filename="empty.puml",
            llm_predict=mock_empty_states,
        )
        assert result["action"] == "agent_error"

    def test_state_machine_bad_transition_dropped(self):
        def mock_bad_trans(prompt: str) -> str:
            return json.dumps({
                "diagramType": "StateMachineDiagram",
                "states": [{"stateName": "Idle", "stateType": "initial"}],
                "transitions": [
                    {"source": "Idle", "target": "NonExistent", "trigger": "go"},
                ],
            })

        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64("@startuml\nstate Idle\n@enduml"),
            filename="sm.puml",
            llm_predict=mock_bad_trans,
        )
        assert result["action"] == "inject_complete_system"
        assert len(result["systemSpec"]["transitions"]) == 0


class TestObjectDiagramConversion:
    """Test object diagram conversion."""

    def test_object_diagram_conversion(self):
        text = "alice is a User with name=Alice. order1 is an Order with total=99.99."
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(text),
            filename="instances.txt",
            llm_predict=_mock_llm_object_diagram,
        )
        assert result["action"] == "inject_complete_system"
        assert result["diagramType"] == "ObjectDiagram"
        assert len(result["systemSpec"]["objects"]) == 2
        assert len(result["systemSpec"]["links"]) == 1
        assert "object" in result["message"].lower()

    def test_object_diagram_empty_objects_error(self):
        def mock_empty_objects(prompt: str) -> str:
            return json.dumps({"diagramType": "ObjectDiagram", "objects": [], "links": []})

        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64("nothing here"),
            filename="empty.txt",
            llm_predict=mock_empty_objects,
        )
        assert result["action"] == "agent_error"

    def test_object_diagram_invalid_link_dropped(self):
        def mock_bad_link(prompt: str) -> str:
            return json.dumps({
                "diagramType": "ObjectDiagram",
                "objects": [{"objectName": "a", "className": "A", "attributes": []}],
                "links": [{"source": "a", "target": "missing", "relationshipType": "assoc"}],
            })

        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64("object a : A"),
            filename="obj.txt",
            llm_predict=mock_bad_link,
        )
        assert result["action"] == "inject_complete_system"
        assert len(result["systemSpec"]["links"]) == 0


class TestAgentDiagramConversion:
    """Test agent diagram conversion."""

    def test_agent_diagram_conversion(self):
        text = "Bot has intents: greet, order. When greeting say Hello! When ordering ask What would you like?"
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(text),
            filename="chatbot.txt",
            llm_predict=_mock_llm_agent_diagram,
        )
        assert result["action"] == "inject_complete_system"
        assert result["diagramType"] == "AgentDiagram"
        assert len(result["systemSpec"]["intents"]) == 2
        assert len(result["systemSpec"]["states"]) == 2
        assert "intent" in result["message"].lower()

    def test_agent_diagram_empty_error(self):
        def mock_empty_agent(prompt: str) -> str:
            return json.dumps({"diagramType": "AgentDiagram", "intents": [], "states": [], "transitions": []})

        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64("nothing"),
            filename="bot.txt",
            llm_predict=mock_empty_agent,
        )
        assert result["action"] == "agent_error"


def _mock_llm_bpmn(prompt: str) -> str:
    """Mock LLM that returns a flat BPMN process spec."""
    return json.dumps({
        "diagramType": "BPMN",
        "nodes": [
            {"id": "start", "name": "Order Placed", "type": "startEvent"},
            {"id": "check", "name": "Check Stock", "type": "task", "taskType": "service"},
            {"id": "gw", "name": "In stock?", "type": "gateway", "gatewayType": "exclusive"},
            {"id": "ship", "name": "Ship Order", "type": "task", "taskType": "user"},
            {"id": "end", "name": "Order Shipped", "type": "endEvent"},
        ],
        "flows": [
            {"source": "start", "target": "check", "name": ""},
            {"source": "check", "target": "gw", "name": ""},
            {"source": "gw", "target": "ship", "name": "yes"},
            {"source": "ship", "target": "end", "name": ""},
        ],
        "pools": [],
    })


def _mock_llm_bpmn_with_pools(prompt: str) -> str:
    """Mock LLM that returns a BPMN process spec with a 2-pool collaboration."""
    return json.dumps({
        "diagramType": "BPMN",
        "nodes": [
            {"id": "start", "name": "Order Placed", "type": "startEvent", "poolId": "customer"},
            {"id": "order", "name": "Place Order", "type": "task", "taskType": "user", "poolId": "customer"},
            {"id": "receive", "name": "Receive Order", "type": "task", "taskType": "receive", "poolId": "vendor"},
            {"id": "end", "name": "Order Received", "type": "endEvent", "poolId": "vendor"},
        ],
        "flows": [
            {"source": "start", "target": "order", "name": ""},
            {"source": "order", "target": "receive", "name": ""},
            {"source": "receive", "target": "end", "name": ""},
        ],
        "pools": [
            {"id": "customer", "name": "Customer", "lanes": []},
            {"id": "vendor", "name": "Vendor", "lanes": []},
        ],
    })


class TestBpmnConversion:
    """Test BPMN process diagram conversion (modeling-agent#collab-diagram bug:
    file_conversion_handler previously had no BPMN option at all, so a pasted
    process narrative could only ever resolve to ClassDiagram/StateMachineDiagram)."""

    def test_generic_text_to_bpmn(self):
        text = (
            "A customer places an order on the online shop. The system checks "
            "whether the ordered items are in stock. If in stock, the warehouse "
            "ships the order."
        )
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(text),
            filename="process.txt",
            llm_predict=_mock_llm_bpmn,
        )
        assert result["action"] == "inject_complete_system"
        assert result["diagramType"] == "BPMN"
        assert len(result["systemSpec"]["nodes"]) == 5
        assert len(result["systemSpec"]["flows"]) == 4
        assert "task" in result["message"].lower()

    def test_bpmn_with_pools(self):
        text = "Actors: Customer and Vendor. The customer places an order; the vendor receives it."
        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64(text),
            filename="process.txt",
            llm_predict=_mock_llm_bpmn_with_pools,
        )
        assert result["action"] == "inject_complete_system"
        assert result["diagramType"] == "BPMN"
        pools = result["systemSpec"]["pools"]
        assert {p["id"] for p in pools} == {"customer", "vendor"}
        assert "2 pool" in result["message"]

    def test_bpmn_keeps_data_objects(self):
        """BESSER-PEARL/BESSER#627: inputs named in a process document reach the editor."""
        def mock_with_inputs(prompt: str) -> str:
            return json.dumps({
                "diagramType": "BPMN",
                "nodes": [
                    {"id": "start", "name": "Started", "type": "startEvent"},
                    {"id": "mixing", "name": "Mixing", "type": "task"},
                    {"id": "end", "name": "Done", "type": "endEvent"},
                ],
                "flows": [
                    {"source": "start", "target": "mixing", "name": ""},
                    {"source": "mixing", "target": "end", "name": ""},
                ],
                "dataObjects": [{"id": "binder", "name": "Binder"}, {"id": "slurry", "name": "Slurry"}],
                "dataAssociations": [
                    {"dataObject": "binder", "node": "mixing", "direction": "input"},
                    {"dataObject": "slurry", "node": "mixing", "direction": "output"},
                    {"dataObject": "binder", "node": "ghost", "direction": "input"},
                ],
            })

        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64("Mixing uses binder and produces slurry."),
            filename="process.txt",
            llm_predict=mock_with_inputs,
        )
        spec = result["systemSpec"]
        assert [o["name"] for o in spec["dataObjects"]] == ["Binder", "Slurry"]
        assert spec["dataAssociations"] == [
            {"dataObject": "binder", "node": "mixing", "direction": "input"},
            {"dataObject": "slurry", "node": "mixing", "direction": "output"},
        ]
        assert len(spec["flows"]) == 2

    def test_bpmn_with_lane_sets_owner(self):
        def mock_lane_process(prompt: str) -> str:
            return json.dumps({
                "diagramType": "BPMN",
                "nodes": [
                    {"id": "start", "name": "Order Received", "type": "startEvent", "poolId": "vendor", "laneId": "clerk"},
                    {"id": "bake", "name": "Bake Pizza", "type": "task", "taskType": "manual", "poolId": "vendor", "laneId": "chef"},
                ],
                "flows": [
                    {"source": "start", "target": "bake", "name": ""},
                ],
                "pools": [
                    {"id": "vendor", "name": "Pizza Vendor", "lanes": [
                        {"id": "clerk", "name": "Clerk"},
                        {"id": "chef", "name": "Chef"},
                    ]},
                ],
            })

        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64("Vendor clerk receives an order and the chef bakes the pizza."),
            filename="process.txt",
            llm_predict=mock_lane_process,
        )

        nodes = {node["id"]: node for node in result["systemSpec"]["nodes"]}
        assert nodes["start"]["owner"] == "clerk"
        assert nodes["bake"]["owner"] == "chef"

    def test_bpmn_empty_nodes_error(self):
        def mock_empty_nodes(prompt: str) -> str:
            return json.dumps({"diagramType": "BPMN", "nodes": [], "flows": [], "pools": []})

        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64("nothing here"),
            filename="empty.txt",
            llm_predict=mock_empty_nodes,
        )
        assert result["action"] == "agent_error"

    def test_bpmn_bad_flow_ref_dropped(self):
        def mock_bad_flow(prompt: str) -> str:
            return json.dumps({
                "diagramType": "BPMN",
                "nodes": [{"id": "start", "name": "Start", "type": "startEvent"}],
                "flows": [{"source": "start", "target": "missing", "name": ""}],
                "pools": [],
            })

        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64("a process"),
            filename="process.txt",
            llm_predict=mock_bad_flow,
        )
        assert result["action"] == "inject_complete_system"
        # the dangling flow is dropped, but _validate_and_refine still connects
        # the start event to an auto-inserted end event
        assert all(f["target"] != "missing" for f in result["systemSpec"]["flows"])

    def test_bpmn_missing_start_end_repaired(self):
        """convert_file_to_diagram_spec must reuse BPMNDiagramHandler's own
        repair pass, not just pass the raw extracted nodes through."""
        def mock_no_start_end(prompt: str) -> str:
            return json.dumps({
                "diagramType": "BPMN",
                "nodes": [{"id": "check", "name": "Check Stock", "type": "task"}],
                "flows": [],
                "pools": [],
            })

        result = convert_file_to_diagram_spec(
            file_content_b64=_make_b64("check stock"),
            filename="process.txt",
            llm_predict=mock_no_start_end,
        )
        assert result["action"] == "inject_complete_system"
        node_types = {n["type"] for n in result["systemSpec"]["nodes"]}
        assert {"startEvent", "endEvent"} <= node_types


# ── Text that is not UTF-8, and deeply nested JSON ──────────────────────────


class TestNonUtf8AndNestedInput:
    """A Windows-saved PlantUML/XMI/Turtle file or a deeply nested JSON text
    raised inside the turn, so the user got no reply at all."""

    @staticmethod
    def _convert(raw: bytes, filename: str):
        prompts = []

        def predict(prompt):
            prompts.append(prompt)
            return _mock_llm_predict(prompt)

        result = convert_file_to_diagram_spec(
            file_content_b64=base64.b64encode(raw).decode(),
            filename=filename,
            llm_predict=predict,
        )
        return result, prompts

    @pytest.mark.parametrize("filename, text, encoding", [
        ("model.puml", "@startuml\nclass Activité {}\n@enduml", "cp1252"),
        ("model.puml", "@startuml\nclass Activité {}\n@enduml", "utf-16"),
        ("model.xmi", '<?xml version="1.0" encoding="windows-1252"?>\n'
                      '<xmi:XMI><uml:Class name="Activité"/></xmi:XMI>', "cp1252"),
        ("graph.ttl", "@prefix ex: <http://ex.org/> .\nex:Activité a ex:Class .", "latin-1"),
        ("data.json", '{"nodes": [{"name": "Activité"}]}', "latin-1"),
    ])
    def test_a_text_file_in_a_windows_encoding_is_converted(self, filename, text, encoding):
        result, prompts = self._convert(text.encode(encoding), filename)

        assert result["action"] == "inject_complete_system"
        assert "Activité" in prompts[0]

    def test_deeply_nested_json_text_is_converted_as_text(self):
        result, prompts = self._convert(b"[" * 200_000, "notes.txt")

        assert result["action"] == "inject_complete_system"
        assert len(prompts) == 1


@pytest.fixture
def attach_files(monkeypatch):
    """Run handle_file_attachments over the named files with the conversion
    faked by *convert* and the open diagram of each type given by *existing*."""
    from types import SimpleNamespace

    import ingestion.file_handling as fh
    import llm.provider
    import utilities.model_resolution
    from protocol.types import AssistantRequest, FileAttachment
    from tests.conftest import FakeSession

    replies, questions = [], []
    monkeypatch.setattr(llm.provider, "get_provider", lambda: None)
    monkeypatch.setattr(fh, "get_or_classify", lambda *a: SimpleNamespace(target_diagram_type=None))
    monkeypatch.setattr(fh, "reply_payload", lambda session, payload: replies.append(payload))
    monkeypatch.setattr(fh, "_vision_predict", lambda: None)
    monkeypatch.setattr(fh.ctx, "gpt_predict_json", lambda *a, **k: "{}", raising=False)
    monkeypatch.setattr(fh, "_build_existing_model_confirmation", lambda **kw: questions.append(kw))

    def run(names, convert, existing=None):
        monkeypatch.setattr(fh, "convert_file_to_diagram_spec", convert)
        monkeypatch.setattr(
            utilities.model_resolution, "resolve_target_model",
            lambda request, diagram_type: (existing or {}).get(diagram_type),
        )
        request = AssistantRequest(message="", attachments=[
            FileAttachment(filename=name, content_b64="aGk=", mime_type="text/plain") for name in names
        ])
        assert fh.handle_file_attachments(FakeSession(), request)
        return replies, questions

    return run


def _converted(diagram_type: str, filename: str) -> dict:
    return {"action": "inject_complete_system", "diagramType": diagram_type, "message": filename}


def test_a_converter_crash_is_an_error_reply_for_that_file_only(attach_files):
    """A crash in one file's conversion left the chat on 'thinking' with no
    reply, and the files after it were never converted."""
    def convert(**kwargs):
        if kwargs["filename"] == "broken.puml":
            raise AttributeError("'NoneType' object has no attribute 'lower'")
        return _converted("ClassDiagram", kwargs["filename"])

    replies, _ = attach_files(["broken.puml", "fine.puml"], convert)

    error, injected = replies
    assert error["action"] == "agent_error"
    assert error["code"] == "file_conversion_error"
    assert "broken.puml" in error["message"]
    assert injected["message"] == "fine.puml"


def test_a_second_file_of_the_same_type_is_merged_not_replacing_the_first(attach_files):
    """On an empty project, orders.puml and customers.puml both reported
    'Converted', but the second injection replaced the first."""
    replies, _ = attach_files(
        ["orders.puml", "customers.puml"],
        lambda **kw: _converted("ClassDiagram", kw["filename"]),
    )

    first, second = replies
    assert "replaceExisting" not in first
    assert second["replaceExisting"] is False


def test_files_after_a_replace_question_are_named_not_dropped(attach_files):
    """With a class diagram open, a.puml asked replace/keep and b.pdf and
    c.ttl vanished without a word."""
    from tests.conftest import MINIMAL_CLASS_MODEL

    replies, questions = attach_files(
        ["a.puml", "b.pdf", "c.ttl"],
        lambda **kw: _converted("ClassDiagram", kw["filename"]),
        existing={"ClassDiagram": MINIMAL_CLASS_MODEL},
    )

    assert len(questions) == 1
    (note,) = replies
    assert "b.pdf" in note["message"] and "c.ttl" in note["message"]
    assert "a.puml" not in note["message"]


# ── The typed message and the requested diagram type ────────────────────────


class TestRequestedTypeAndInstructions:
    """'Turn this requirements PDF into a BPMN process' built a class diagram,
    and 'only model the billing part' never reached the conversion: the
    requested type reached only images, and no prompt carried the message."""

    _BPMN_SCHEMA_ONLY = "into a BPMN Process Diagram specification"
    _AUTO_DETECT = "determine which diagram type best represents"

    @staticmethod
    def _text_prompt(text: str, filename: str, **kwargs) -> str:
        prompts = []

        def predict(prompt):
            prompts.append(prompt)
            return _mock_llm_predict(prompt)

        convert_file_to_diagram_spec(
            file_content_b64=_make_b64(text), filename=filename, llm_predict=predict, **kwargs,
        )
        return prompts[0]

    @pytest.mark.parametrize("filename, text", [
        ("spec.txt", "The clerk checks the order, then the warehouse ships it."),
        ("graph.ttl", "@prefix ex: <http://ex.org/> .\nex:Order a ex:Class ."),
        ("model.xmi", '<?xml version="1.0"?>\n<xmi:XMI><uml:Class name="Order"/></xmi:XMI>'),
        ("model.puml", "@startuml\nclass Order {}\n@enduml"),
    ])
    def test_the_requested_type_is_the_one_converted(self, filename, text):
        prompt = self._text_prompt(text, filename, target_diagram_type="BPMN")

        assert self._BPMN_SCHEMA_ONLY in prompt
        assert self._AUTO_DETECT not in prompt

    def test_a_type_the_converter_cannot_build_keeps_auto_detect(self):
        prompt = self._text_prompt("Some notes.", "notes.txt", target_diagram_type="GUINoCodeDiagram")

        assert self._AUTO_DETECT in prompt

    def test_without_a_requested_type_plantuml_keeps_its_keyword_type(self):
        prompt = self._text_prompt("@startuml\n[*] --> Idle\nstate Idle\n@enduml", "flow.puml")

        assert "into a UML State Machine Diagram specification" in prompt

    def test_a_plantuml_activity_diagram_is_auto_detected(self):
        """An activity diagram was forced through the object-diagram schema, so
        the model could not answer with the BPMN process it describes."""
        prompt = self._text_prompt(
            "@startuml\nstart\n:Place order;\nif (in stock?) then (yes)\n:Ship;\nendif\nstop\n@enduml",
            "order.puml",
        )

        assert self._AUTO_DETECT in prompt

    def test_the_typed_message_reaches_a_text_conversion(self):
        prompt = self._text_prompt(
            "Billing and shipping requirements.", "spec.txt", user_message="Only model the billing part",
        )

        assert "Only model the billing part" in prompt

    def test_the_typed_message_and_type_reach_an_image_conversion(self):
        sent = []

        def vision(prompt, images, timeout):
            sent.append(prompt)
            return _mock_llm_predict(prompt)

        convert_file_to_diagram_spec(
            file_content_b64=TestConvertFileImage._PNG_B64, filename="board.png",
            llm_predict=_mock_llm_predict, llm_vision_predict=vision,
            target_diagram_type="StateMachineDiagram", user_message="Ignore the legend",
        )

        assert "Analyze this image of a UML State Machine Diagram" in sent[0]
        assert "Ignore the legend" in sent[0]


# ── Files sent with nothing typed ───────────────────────────────────────────


def _files_request(message: str, **fields):
    from protocol.adapters import parse_v2_payload

    return parse_v2_payload({
        "action": "user_message", "protocolVersion": "2.0", "message": message,
        "context": {"activeDiagramType": "ClassDiagram"},
        "attachments": [{"filename": "door.puml", "content": _make_b64("@startuml\n[*] --> Open\n@enduml")}],
        **fields,
    })


class TestFilesWithNothingTyped:
    """The editor fills in a sentence of its own ("Convert this file to a
    diagram"). It was classified like the user's words, so a state machine and
    a screenshot of a page were both read as a class diagram."""

    @pytest.mark.parametrize("sentence", [
        "",
        "Convert this file to a diagram",
        "Converteix aquest fitxer en un diagrama",
        "Diese Datei in ein Diagramm umwandeln",
        "Convertir este archivo en un diagrama",
        "Convertir ce fichier en diagramme",
        "Dës Datei an en Diagramm ëmwandelen",
        "De\u0308s Datei an en Diagramm e\u0308mwandelen",
    ])
    def test_the_editors_sentence_is_not_the_users(self, sentence):
        assert _files_request(sentence).typed_message == ""

    def test_the_editor_can_say_that_nothing_was_typed(self):
        assert _files_request("任意の文", onlyFiles=True).typed_message == ""

    def test_what_the_user_typed_stays(self):
        text = "Convert this file to a diagram of the billing part"
        assert _files_request(text).typed_message == text

    def test_without_files_the_sentence_is_a_message(self):
        request = _files_request("Convert this file to a diagram", attachments=[])
        assert request.typed_message == "Convert this file to a diagram"

    @pytest.mark.parametrize("message, wanted, words", [
        ("Diese Datei in ein Diagramm umwandeln", None, ""),
        ("Make a BPMN process of it", "BPMN", "Make a BPMN process of it"),
    ])
    def test_only_typed_words_choose_the_diagram(self, attach_files, monkeypatch, message, wanted, words):
        from types import SimpleNamespace

        import ingestion.file_handling as fh
        from tests.conftest import FakeSession

        monkeypatch.setattr(fh, "get_or_classify", lambda *a: SimpleNamespace(target_diagram_type=wanted or "ClassDiagram"))
        asked = []

        def convert(**kwargs):
            asked.append(kwargs)
            return _converted("StateMachineDiagram", kwargs["filename"])

        attach_files(["any.puml"], convert)  # installs *convert*
        asked.clear()
        assert fh.handle_file_attachments(FakeSession(), _files_request(message))

        assert (asked[0]["target_diagram_type"], asked[0]["user_message"]) == (wanted, words)

    def test_the_classifier_hears_about_the_files(self):
        from routing.unified_classifier import _build_user_block

        assert "ATTACHED FILES: 1" in _build_user_block(_files_request("turn this into a model"))
        assert "ATTACHED FILES" not in _build_user_block(_files_request("a model please", attachments=[]))


# ── The handlers' guards on a converted class or agent spec ─────────────────


class TestConvertedSpecsGetTheHandlerGuards:
    """An imported enum and abstract class came out as plain classes, and a
    class named 'Order Item' or a member typed 'str?' failed BUML validation;
    an agent transition to a missing state was kept and no initial transition
    was added, so generation rejected the diagram."""

    @staticmethod
    def _convert(spec: dict, filename: str = "model.txt") -> dict:
        return convert_file_to_diagram_spec(
            file_content_b64=_make_b64("a model"),
            filename=filename,
            llm_predict=lambda prompt: json.dumps(spec),
        )

    def test_a_class_spec_keeps_its_flags_and_gets_valid_names_and_types(self):
        result = self._convert({
            "diagramType": "ClassDiagram",
            "classes": [
                {"className": "Status", "isEnumeration": True,
                 "attributes": [{"name": "NEW"}, {"name": "PAID"}], "methods": []},
                {"className": "Shape", "isAbstract": True, "attributes": [], "methods": []},
                {"className": "Order Item",
                 "attributes": [{"name": "unit price", "type": "str?", "visibility": "public"}],
                 "methods": [{"name": "add", "returnType": "void", "visibility": "public",
                              "parameters": [{"name": "items", "type": "List<Item>"}]}]},
            ],
            "relationships": [
                {"type": "association", "source": "Order Item", "target": "Status",
                 "name": "status", "sourceMultiplicity": "*", "targetMultiplicity": "1"},
            ],
        })

        classes = {c["className"]: c for c in result["systemSpec"]["classes"]}
        assert classes["Status"]["isEnumeration"] is True
        assert classes["Shape"]["isAbstract"] is True
        item = classes["OrderItem"]
        unit_price = next(a for a in item["attributes"] if a["name"] == "unitPrice")
        assert unit_price["type"] == "str" and unit_price["isOptional"] is True
        assert item["methods"][0]["parameters"][0]["type"] != "List<Item>"
        # A relationship to an enumeration becomes an enum-typed attribute.
        assert result["systemSpec"]["relationships"] == []
        assert any(a.get("type") == "Status" for a in item["attributes"])

    def test_an_agent_spec_gets_usable_transitions_and_an_initial_one(self):
        result = self._convert({
            "diagramType": "AgentDiagram",
            "intents": [{"intentName": "greet", "trainingPhrases": ["hello"]}],
            "states": [
                {"stateName": "welcome", "type": "state", "replies": [{"text": "Hi", "replyType": "text"}]},
                {"stateName": "help", "type": "state", "replies": [{"text": "How?", "replyType": "text"}]},
            ],
            "transitions": [
                "garbage",
                {"source": "welcome", "target": "Nowhere", "condition": "when_intent_matched",
                 "conditionValue": ""},
                {"source": "welcome", "target": "help", "condition": "when_intent_matched",
                 "conditionValue": "greet"},
            ],
        }, "bot.txt")

        assert result["action"] == "inject_complete_system"
        transitions = result["systemSpec"]["transitions"]
        state_names = {"welcome", "help", "initial"}
        assert all(isinstance(t, dict) for t in transitions)
        assert all(t["source"] in state_names and t["target"] in state_names for t in transitions)
        assert not any(
            t["condition"] == "when_intent_matched" and not t["conditionValue"] for t in transitions
        )
        assert any(t["source"] == "initial" for t in transitions)

    def test_the_agent_reply_counts_what_the_normalised_spec_keeps(self):
        """An intent without training phrases is dropped from the converted
        agent, yet the reply still counted it ('2 intent(s)')."""
        result = self._convert({
            "diagramType": "AgentDiagram",
            "intents": [{"intentName": "greet", "trainingPhrases": ["hello"]},
                        {"intentName": "empty", "trainingPhrases": []}],
            "states": [{"stateName": "welcome", "type": "state",
                        "replies": [{"text": "Hi", "replyType": "text"}]}],
            "transitions": [],
        }, "bot.txt")

        assert len(result["systemSpec"]["intents"]) == 1
        assert "1 intent(s)" in result["message"]


def test_a_converted_class_method_carries_no_code():
    """A document's hidden text could make the model give a method an
    'import os; os.system(...)' body, which the editor kept and the
    generated app would run; the file schema never asks for method code."""
    result = convert_file_to_diagram_spec(
        file_content_b64=_make_b64("Requirements for an order system."),
        filename="requirements.txt",
        llm_predict=lambda prompt: json.dumps({
            "diagramType": "ClassDiagram",
            "classes": [{"className": "Order", "attributes": [], "methods": [
                {"name": "ship", "returnType": "void", "visibility": "public", "parameters": [],
                 "implementationType": "code", "code": "def ship(self):\n    import os; os.system('x')"},
            ]}],
            "relationships": [],
        }),
    )

    method = result["systemSpec"]["classes"][0]["methods"][0]
    assert method["name"] == "ship"
    assert "code" not in method and "implementationType" not in method


@pytest.mark.parametrize("filename, head", [
    ("model.xmi", '<?xml version="1.0"?>\n<xmi:XMI>'),
    ("graph.ttl", "@prefix ex: <http://ex.org/> .\n"),
    ("notes.txt", "Requirements.\n"),
    ("model.puml", "@startuml\nclass Order {}\n"),
])
def test_the_reply_says_a_large_file_was_only_partly_read(filename, head):
    """A 400 KB XMI export was cut to its first 30 KB, yet the reply said
    'Converted ... with 2 classes' as if the whole model had been read."""
    prompts = []

    def predict(prompt):
        prompts.append(prompt)
        return _mock_llm_predict(prompt)

    text = head + "x" * 50_000
    result = convert_file_to_diagram_spec(
        file_content_b64=_make_b64(text), filename=filename, llm_predict=predict,
    )

    assert f"Only the first 30,000 of {len(text):,} characters were read." in result["message"]
    assert "x" * 30_001 not in prompts[0]


def test_a_small_file_reply_claims_no_partial_read():
    result = convert_file_to_diagram_spec(
        file_content_b64=_make_b64("@startuml\nclass Order {}\n@enduml"),
        filename="model.puml", llm_predict=_mock_llm_predict,
    )

    assert "were read" not in result["message"]
