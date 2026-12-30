"""Every prompt in src/prompts/ is pinned by a hash of its rendered text.

A wording change is fine when it is meant: update the hash below in the same
commit (the failure prints the new one). What this catches is the unmeant
change: an edit that slips into a prompt while moving or refactoring code, or a
system prompt that stops being byte-identical (the provider's prompt cache
keys on an exact prefix). Constants are hashed as they are; functions are
rendered with the fixed sample values below, then once per other value in
VARIANTS for each parameter they take, so every branch a parameter selects is
pinned too.
"""
import ast
import hashlib
import importlib
import inspect
import json
import pkgutil
from pathlib import Path

import prompts
from ingestion.file_conversion_handler import CONVERTIBLE_DIAGRAM_TYPES

SAMPLES = {
    "user_request": "a library with books, members and loans",
    "full_name": "ana/library",
    "recap": "**Recent work**\n- `add a search bar`",
    "request": "an AI support desk",
    "link": "transition",
    "field": "target.transitionName",
    "remove_all": True,
    "wanted": "- LoanStatus (referenced by Loan.status)",
    "pairs": "- AmphibiousCar: Car, Boat",
    "request_text": "Loans are active, returned or overdue.",
    "requirements": [{"id": "R1", "kind": "uniqueness", "text": "A book is identified by its ISBN"}],
    "algorithm_section": "KNOWN ALGORITHMS",
    "class_block": "\n\nCLASS BLOCK",
    "domain": "finance",
    "exemplars_block": "<!-- hero -->\n<section class='ds-hero'>X</section>",
    "interactions_block": "INTERACTIONS",
    "mockup_block": "\n\nMOCKUP",
    "class_metadata_text": "- Class \"Book\" (id: c1): title",
    "data_model_step": "1. DATA MODEL\n",
    "chart_rule": "CHART RULE.",
    "outline": "- Home: hero, table",
    "sources": "## Home / hero\n<section class='ds-hero'><h1>Welcome</h1></section>",
    "focus": "The user has the page \"Home\" open.",
    "class_metadata": [{"id": "c1", "name": "Book", "attributes": [], "methods": []}],
    "has_classes": True,
    "image_count": 2,
    "user_message": "what can you do?",
    "message": "how do I model a loan?",
    "diagram_info": {"name": "Object Diagram", "description": "instances of classes"},
    "history_block": "User: hi\nAssistant: hello",
    "guide": "GUIDE",
    "full_summary": "ClassDiagram: Book, Member",
    "user_guide_block": "\n\nGUIDE BLOCK",
    "history_section": "HISTORY\n\n",
    "question": "what is a lifeline?",
    "context_summary": "CONTEXT",
    "intent_hint": "\nUser intent classified as: modeling_intent",
    "detected_targets_hint": "ClassDiagram",
    "generation_hint": "\nDetected generation request: web_app",
    "generator_prerequisites": "{\"web_app\": [\"ClassDiagram\"]}",
    "source_label": "PlantUML diagram",
    "target_diagram_type": "BPMN",
    "diagram_type": "AgentDiagram",
    "detect_mockup": True,
    "mockup_type": "GUINoCodeDiagram",
    "language": "French",
    "instructions": "Rails 7 with PostgreSQL.",
    "original": "A hotel app with rooms and bookings.",
    "previous": "A hotel app with rooms and bookings.",
    "starting_point": "Build the whole application from the current model.",
    "has_request": True,
    "text": "A hotel app with rooms and bookings.",
    "point": "Build the whole application from the current model.",
    "spec": "Loans are active, returned or overdue.",
    "transcript": "user: hi\nassistant: hello",
    "applied": ['{"action": "add_attribute", "target": {"className": "Book"}, "changes": {"name": "isbn"}}'],
    "wrong": ["There is no class **Loan** in the diagram, so I did not link **Loan** and **Book**; it has to be added first."],
    "trace_record": "Recording: on\nOUT-OF-DATE TRACE LINKS (source -> target):\n- Book -> sql_alchemy.py:108-140",
}

# The other values a parameter takes in a branch: the flags off, one image,
# no classes, and every diagram type the converter accepts
# plus one it does not.
_DIAGRAM_TYPES = sorted(CONVERTIBLE_DIAGRAM_TYPES) + ["UnknownDiagram"]
VARIANTS = {
    "remove_all": [False],
    "has_classes": [False],
    "detect_mockup": [False],
    "image_count": [1],
    "class_metadata": [[]],
    "diagram_type": _DIAGRAM_TYPES,
    "target_diagram_type": _DIAGRAM_TYPES,
    "full_summary": [""],
    "starting_point": [""],
    "has_request": [False],
    "point": [""],
}

EXPECTED = {
    "gui.DATA_PARTS_RULE": "48952c7e125aaf98",
    "agent_diagram.AGENT_ACTIONS_BLOCK": "3ace08ebd44d6a48",
    "agent_diagram.AGENT_RULES_BLOCK": "40e2610d8bf1570d",
    "agent_diagram.COMPLETE_SYSTEM_PROMPT": "0091e541ef3b35f4",
    "agent_diagram.MODIFY_SYSTEM_PROMPT_AGENT": "2617e4df7060f479",
    "agent_diagram.REPLY_TYPES_PROMPT": "8b26eeeac123f367",
    "agent_diagram.SYSTEM_PROMPT": "b35c9f6ef3661568",
    "bpmn.AGENTIC_DESIGN_RULES": "500af272e724a0ae",
    "bpmn.AGENTIC_MODIFY_RULES": "f7dc623c2f7e7042",
    "bpmn.AGENT_DIAGRAM_REF_RULE": "bde3b211af5dd496",
    "bpmn.MODIFY_SYSTEM_PROMPT_AGENTIC_BPMN": "5eb1a0707735a3dc",
    "bpmn.MODIFY_SYSTEM_PROMPT_BPMN": "4cbe6f8b7b380382",
    "bpmn.SYSTEM_PROMPT": "35a8b05e2d7681a8",
    "bpmn.agentic_reasoning_prompt": "e7cd6498e2bedfdf",
    "bpmn.reasoning_prompt": "3c3a57dbda476202",
    "class_diagram.CHANGE_CONSTRAINT_RULE": "3e3d9ce12f61a273",
    "class_diagram.UNIQUE_RULE": "9d3de5de017b694a",
    "class_diagram.CLASS_ACTIONS_BLOCK": "163d8bccee75e3a5",
    "class_diagram.CLASS_EXAMPLES_BLOCK": "897f1cd5a1b996ac",
    "class_diagram.CLASS_KEY_RULES_BLOCK": "b19703ee5da1530e",
    "class_diagram.CLASS_MODEL_NOTATION": "bc542683ea424c85",
    "class_diagram.COMPACT_EDIT_ENCODING_RULES": "57626438bf6d4624",
    "class_diagram.DIGITS_RULE": "2ec48899f693d66b",
    "class_diagram.DIGITS_RULE_GENERATION": "dd353aca2e1a2af1",
    "class_diagram.MODIFY_SYSTEM_PROMPT_CLASS_COMPACT": "4047082d9a220d8e",
    "class_diagram.correction_request": "be0bc3114c8b13ad",
    "class_diagram.ENUMERATION_RECOVERY_SYSTEM_PROMPT": "e97ad44fb611a1e0",
    "class_diagram.MODIFY_SYSTEM_PROMPT_CLASS": "1a94f523255619d1",
    "class_diagram.SYSTEM_GENERATION_PROMPT": "a849a8500d2047ec",
    "class_diagram.SYSTEM_PROMPT": "995c6b3ab6d183d1",
    "class_diagram.MAX_LENGTH_RULE": "de94702bf30bdf6d",
    "class_diagram.MAX_LENGTH_RULE_GENERATION": "65ca21c1139ff15c",
    "class_diagram.VALUE_RANGE_RULE": "dd3f0de1ef1f97a1",
    "class_diagram.VALUE_RANGE_RULE_GENERATION": "b6a6f4a0aee66cd5",
    "class_diagram.SEVERAL_PARENTS_SYSTEM_PROMPT": "7a830ae2cb8e63d8",
    "class_diagram.enumeration_recovery_prompt": "448eb48877bbbbc8",
    "class_diagram.reasoning_prompt": "f765046c8caf7a4a",
    "class_diagram.requirements_block": "fbbaf9fc0d8d91ef",
    "class_diagram.several_parents_prompt": "655d8793929d9857",
    "classifier.SYSTEM_PROMPT": "9b04293abc33dfd5",
    "component_diagram.MODIFY_SYSTEM_PROMPT_COMPONENT": "fe4dd2c42056f455",
    "component_diagram.SYSTEM_PROMPT": "ffa8c535ee8689d1",
    "component_diagram.reasoning_prompt": "f97a36ba245af4cd",
    "conversation_memory.summary_prompt": "041305a671ac2b6a",
    "deployment_diagram.MODIFY_SYSTEM_PROMPT_DEPLOYMENT": "2345db85917712da",
    "deployment_diagram.SYSTEM_PROMPT": "c02291f851d758d0",
    "deployment_diagram.reasoning_prompt": "53784dd17449d526",
    "describe_model.history_section": "f980800abbebefec",
    "describe_model.qa_prompt": "d316e3ecf54f18c7",
    "describe_model.qa_prompt[full_summary='']": "4ba3fc01734f9a2b",
    "describe_model.repo_recap_section": "d5744268cb9c3cdb",
    "describe_model.user_guide_block": "93891995a77c7844",
    "fallback.fallback_prompt": "0fecfc2efa666a71",
    "file_conversion.AGENT_DIAGRAM_SCHEMA": "4c6b86696b05ba8c",
    "file_conversion.ALL_SCHEMAS": "195937e37d3af91e",
    "file_conversion.BPMN_SCHEMA": "d1c16e3b099c8681",
    "file_conversion.CLASS_DIAGRAM_SCHEMA": "f2f05734742ecebd",
    "file_conversion.OBJECT_DIAGRAM_SCHEMA": "52796f60d791a274",
    "file_conversion.STATE_MACHINE_SCHEMA": "61a2534edf726b0a",
    "file_conversion.XMI_NOTE": "fda1d38660b4e15c",
    "file_conversion.auto_detect_image_prompt": "dd5fd3e53785e1d6",
    "file_conversion.auto_detect_image_prompt[detect_mockup=False]": "087ce7cf83b23b28",
    "file_conversion.auto_detect_prompt": "96d7528eccc9cf45",
    "file_conversion.conversion_prompt": "505fc7660c096fe4",
    "file_conversion.conversion_prompt[target_diagram_type='AgentDiagram']": "f20037eb3b44e329",
    "file_conversion.conversion_prompt[target_diagram_type='ClassDiagram']": "15843cc3d635bbb7",
    "file_conversion.conversion_prompt[target_diagram_type='ObjectDiagram']": "2f0da03105f3ebee",
    "file_conversion.conversion_prompt[target_diagram_type='StateMachineDiagram']": "2a12a0a76055c4f7",
    "file_conversion.conversion_prompt[target_diagram_type='UnknownDiagram']": "d34be63b572c3d71",
    "file_conversion.diagram_type_label": "8d6aa53cd2c610c1",
    "file_conversion.diagram_type_label[diagram_type='BPMN']": "80db2063cec80600",
    "file_conversion.diagram_type_label[diagram_type='ClassDiagram']": "ae250bacc4711880",
    "file_conversion.diagram_type_label[diagram_type='ObjectDiagram']": "a0be3ffa20f38f0e",
    "file_conversion.diagram_type_label[diagram_type='StateMachineDiagram']": "dc918b27628b31ac",
    "file_conversion.diagram_type_label[diagram_type='UnknownDiagram']": "53b4636667ac9215",
    "file_conversion.image_prompt": "6bd3f1f4fc25ffa3",
    "file_conversion.image_prompt[target_diagram_type='AgentDiagram']": "b985bbdbe7071863",
    "file_conversion.image_prompt[target_diagram_type='ClassDiagram']": "56e5fd02514d626a",
    "file_conversion.image_prompt[target_diagram_type='ObjectDiagram']": "e207b8cb24a8e296",
    "file_conversion.image_prompt[target_diagram_type='StateMachineDiagram']": "956c19833e7c3801",
    "file_conversion.image_prompt[target_diagram_type='UnknownDiagram']": "5f5521c42ef0d8ad",
    "file_conversion.user_instructions": "52e99feb391acf73",
    "fragments.ARCHITECTURE_MODIFY_SHARED_RULES": "4ec1d2929d989843",
    "fragments.CHANGES_FIELD_RULE": "1eb461fcf1feea0f",
    "fragments.DELETE_CLASS_CASCADE_RULE": "5c09b1e0038b27f8",
    "fragments.ENUM_RULES_BLOCK": "8a1111b57bc4ab4b",
    "fragments.EXACT_NAMES_RULE": "59c83821f08f199f",
    "fragments.MODIFY_CRITICAL_BLOCK": "ce388cf75d234124",
    "fragments.MULTI_MOD_ARRAY_RULE": "13342726b4ec060c",
    "fragments.NAMING_PASCAL_RULE": "c0a47a840ca8b60d",
    "fragments.OCL_CONSTRAINT_BLOCK": "750f1c767c19f37a",
    "fragments.OCL_ENUM_VALUE_RULE": "07294851b6ae021e",
    "fragments.OCL_EXAMPLES_BLOCK": "e9c348fe5a7ba4d3",
    "fragments.POSITION_DISCLAIMER": "8efeeaa50cad2558",
    "fragments.REMOVE_ELEMENT_RULE": "f696d66607dc6838",
    "fragments.RENAME_CASCADES_RULE": "fe0dcd858e01bdd7",
    "fragments.WHOLE_PART_DIRECTION_RULE": "de268fda5c8910bc",
    "fragments.same_ends_rule": "de579ec320326d22",
    "fragments.same_ends_rule[remove_all=False]": "38c4e6a8f1d0fc97",
    "gui.CHART_RULE": "e5bac2afc7075015",
    "gui.CHART_RULE_FOR_CLASSES": "fd57c31e287c8ce3",
    "gui.DATA_MODEL_STEP": "033f9d7024a9501b",
    "gui.MOCKUP_REASONING_ADDENDUM": "c2b3920b4a068408",
    "gui.STATIC_COPY_RULES": "4019aade6153d808",
    "gui.SVG_THUMB_HINT": "d940d49684416059",
    "gui.TABLE_COLUMNS_RULE": "31f690a204953d53",
    "gui.TABLE_EDITABLE_RULE": "28a1fb57dfd47915",
    "gui.complete_system_prompt": "967145b82f9b7633",
    "gui.data_model_step_for_classes": "0133afd5b613e683",
    "gui.interactions_block": "97c1ce9405b049f7",
    "gui.interactions_block[has_classes=False]": "e1e2c436da10d965",
    "gui.mockup_block": "f4152cebd1b87112",
    "gui.mockup_block[image_count=1]": "85c7b09e5ed65311",
    "gui.UNDO_GUI_REPLY": "213683b24e01a04f",
    "gui.modification_prompt": "764025224fc6703a",
    "gui.modification_prompt[class_metadata=[]]": "abb31e0e9dc4b403",
    "gui.modification_request": "5e8c41ee52624ac2",
    "gui.reasoning_prompt": "9209345b96765cc7",
    "gui.system_prompt": "973ddb6fc8296eff",
    "model_operations.spec_block": "85d83868c96c8225",
    "modeling_help.bpmn_help_prompt": "de20638276c22ae7",
    "modeling_help.component_help_prompt": "0f86e5917482ee53",
    "modeling_help.deployment_help_prompt": "3a9b8db9e055945b",
    "modeling_help.generic_help_prompt": "d01f0bb88e5fc262",
    "modeling_help.quantum_help_prompt": "c2b9098dd56fb132",
    "modeling_help.user_profile_help_prompt": "778fe549dc55b130",
    "object_diagram.COMPLETE_SYSTEM_PROMPT": "6b584eb1bd50c0d4",
    "object_diagram.MODIFY_SYSTEM_PROMPT_OBJECT": "9309fad5f18ad522",
    "object_diagram.SYSTEM_PROMPT": "18cb50aeee26cd21",
    "quantum_circuit.ALGORITHM_TEMPLATES": "0e180461b0b5ccc5",
    "quantum_circuit.ALGORITHM_TEMPLATES_HEADER": "51ca332ee414e5a8",
    "quantum_circuit.MODIFY_SYSTEM_PROMPT": "0e40d6fdf65776e8",
    "quantum_circuit.SYSTEM_PROMPT": "7b749245192dac74",
    "quantum_circuit.complete_system_prompt": "05f176f69f2407fb",
    "reply_language.translation_prompt": "879d43f4fee00665",
    "requirements.EXTRACTION_SYSTEM_PROMPT": "f830e23bdcce1410",
    "requirements.extraction_prompt": "4219e38f7613cd95",
    "spec_driven.LATER_REQUEST_MARKER": "b230d17af5ce4b1b",
    "spec_driven.VERBATIM_MARKER": "c817bfe347d5cb1e",
    "spec_driven.framed_instructions": "83c70a0d32023cd1",
    "spec_driven.framed_instructions[starting_point='']": "a9d67d58a1379d49",
    "spec_driven.starting_point": "b57af01a47d87ff3",
    "spec_driven.starting_point[has_request=False]": "ecf41105b4773dba",
    "spec_driven.with_later_request": "ff2af5995fa04b7d",
    "spec_driven.with_starting_point": "af4c4c0d7e07b7f8",
    "spec_driven.with_starting_point[point='']": "2b802abdb6d976f9",
    "state_machine.MODIFY_SYSTEM_PROMPT_STATE_MACHINE": "2b8c9b12b6d3d3b6",
    "state_machine.SYSTEM_GENERATION_PROMPT": "acf22b03c16b0b65",
    "state_machine.SYSTEM_PROMPT": "1a9c0817932ef035",
    "state_machine.reasoning_prompt": "e5137fe7402ad8f2",
    "traceability.SYSTEM_PROMPT": "36625e303ad04056",
    "traceability.SUMMARY_CUT_NOTE": "b64c0d6655638593",
    "traceability.history_section": "8109e79da690b772",
    "traceability.trace_qa_prompt": "65371e201295e21f",
    "traceability.trace_qa_prompt[full_summary='']": "6b7dcf5d2f54e1b4",
    "uml_rag.RAG_PROMPT": "04bd76f9d5ab9d35",
    "uml_rag.error_fallback_prompt": "39bbd9c99a1b51e1",
    "uml_rag.fallback_prompt": "f684f006348a7001",
    "user_profile.MODIFY_SYSTEM_PROMPT_USER": "ce01c0dbf2742362",
    "user_profile.SYSTEM_GENERATION_PROMPT": "1805e5caad8d2382",
    "user_profile.SYSTEM_PROMPT": "1e6299a4d89f38da",
}


def _defined_names(module) -> list:
    """Top-level names the module itself assigns or defines (not imports)."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    names = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names += [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.FunctionDef):
            names.append(node.name)
    return [n for n in names if not n.startswith("_")]


def _rendered() -> dict:
    out = {}
    for info in pkgutil.iter_modules(prompts.__path__):
        module = importlib.import_module(f"prompts.{info.name}")
        for name in _defined_names(module):
            value = getattr(module, name)
            if not callable(value):
                out[f"{info.name}.{name}"] = _hash(value)
                continue
            sample = {p: SAMPLES[p] for p in inspect.signature(value).parameters}
            out[f"{info.name}.{name}"] = _hash(value(**sample))
            for param in sample:
                for variant in VARIANTS.get(param, []):
                    if variant != SAMPLES[param]:
                        out[f"{info.name}.{name}[{param}={variant!r}]"] = _hash(value(**{**sample, param: variant}))
    return out


def _hash(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def test_every_prompt_matches_its_pinned_hash():
    rendered = _rendered()
    changed = {k: v for k, v in rendered.items() if EXPECTED.get(k) != v}
    assert not changed, (
        "These prompts changed (or are new). If that was intended, pin the new hashes:\n"
        + "\n".join(f'    "{k}": "{v}",' for k, v in sorted(changed.items()))
    )
    assert set(EXPECTED) == set(rendered), f"pinned but gone: {sorted(set(EXPECTED) - set(rendered))}"

