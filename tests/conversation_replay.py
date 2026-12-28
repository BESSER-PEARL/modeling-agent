"""Plays a recorded conversation through the whole agent without a model.

A recording (``tests/fixtures/conversations/*.json``) holds, per message, what the editor sent (with the project as it
was then) and the raw answers the model gave. Here the real code runs between the two: parsing, routing by the state
machine's own transitions, planning, prompts, the OpenAI SDK, the diagram handlers. Only the HTTP answers are recorded.
"""

import json
from types import SimpleNamespace
from typing import Any, Dict, List

import httpx
from openai import OpenAI

from tests.conftest import FakeSession

MODEL = "recorded-model"


class _State:
    def __init__(self, name: str) -> None:
        self.name = name
        self.body = None
        self.transitions: List[tuple] = []

    def set_body(self, body) -> None:
        self.body = body

    def when_event(self, _event):
        condition: Dict[str, Any] = {}

        def with_condition(function, params=None):
            condition.update(function=function, params=params)
            return SimpleNamespace(go_to=go_to)

        def go_to(state) -> None:
            self.transitions.append((condition["function"], condition["params"], state))

        return SimpleNamespace(with_condition=with_condition)


class ReplayedAgent:
    """The agent with one session, whose model gives the recorded *answers* of the current message in order."""

    def __init__(self, monkeypatch) -> None:
        import app.state_bodies as state_bodies
        import llm.provider as provider
        from conversation import agent_context as ctx
        from diagram_handlers.registry.factory import DiagramHandlerFactory
        from llm.provider import LLMProvider

        self.answers: List[Dict[str, Any]] = []
        self.prompts: List[Dict[str, Any]] = []
        client = OpenAI(api_key="none", base_url="http://recorded.invalid/v1", max_retries=0,
                        http_client=httpx.Client(transport=httpx.MockTransport(self._answer)))
        llm = SimpleNamespace(client=client, name=MODEL)
        shared = LLMProvider(llm, model_name=MODEL)
        monkeypatch.setattr(provider, "_provider", shared)
        monkeypatch.setattr(ctx, "gpt", llm)
        monkeypatch.setattr(ctx, "gpt_text", llm)
        monkeypatch.setattr(ctx, "gpt_predict_json", lambda prompt, model=None: shared.complete(prompt, model=model, json_mode=True))
        monkeypatch.setattr(ctx, "diagram_factory", DiagramHandlerFactory(llm))

        names = ("greetings", "create_complete_system", "modify_model", "modeling_help", "describe_model", "uml_rag",
                 "generation", "decline", "out_of_scope", "meta_question", "trace_question")
        states = {name: _State(name) for name in names}
        state_bodies.register_all(agent=SimpleNamespace(set_global_fallback_body=lambda body: None), states=states)
        self.state = states["greetings"]
        self.session = FakeSession()

    def _answer(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.prompts.append(body)
        assert self.answers, f"a call the recording has no answer for: {body['messages'][0]['content'][:120]}"
        recorded = self.answers.pop(0)
        if recorded.get("status"):
            code = recorded["code"]
            return httpx.Response(recorded["status"], json={"error": {"message": code, "type": code, "code": code}})
        asked = ((body.get("response_format") or {}).get("json_schema") or {}).get("name")
        assert recorded.get("schema") == asked, f"the recording answers {recorded.get('schema')}, the agent asks {asked}"
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        head = {"id": "1", "created": 0, "model": MODEL}
        if not body.get("stream"):
            message = {"role": "assistant", "content": recorded["text"], "refusal": None}
            choice = {"index": 0, "message": message, "finish_reason": recorded.get("finish", "stop"), "logprobs": None}
            return httpx.Response(200, json={**head, "object": "chat.completion", "choices": [choice], "usage": usage})
        chunks = [
            {"choices": [{"index": 0, "delta": {"content": recorded["text"]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": usage},
        ]
        lines = [f"data: {json.dumps({**head, 'object': 'chat.completion.chunk', **chunk})}\n\n" for chunk in chunks]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text="".join(lines) + "data: [DONE]\n\n")

    def say(self, sent: Dict[str, Any], answers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Send one editor message; the frames the editor gets back, progress lines left out."""
        self.answers, self.prompts = list(answers), []
        payload = {"action": "user_message", "user_id": sent.get("sessionId", "replayed"), "message": json.dumps(sent)}
        self.session.event = SimpleNamespace(json=payload, data=payload, message=payload["message"])
        first = len(self.session.replies)
        for condition, params, state in self.state.transitions:
            if condition(self.session, params) if params else condition(self.session):
                self.state = state
                break
        self.state.body(self.session)
        assert not self.answers, f"{len(self.answers)} recorded answer(s) were never asked for"
        frames = [json.loads(reply) if reply.startswith("{") else {"message": reply} for reply in self.session.replies[first:]]
        return [frame for frame in frames if frame.get("action") != "progress"]


def changes_in(frame: Dict[str, Any]) -> List[str]:
    """What a reply changes, one line per change: a modification with its target and stated changes, or for a new
    diagram each class with its attributes and each link."""
    spec = frame.get("systemSpec") or {}
    if spec.get("classes"):
        return [f"{c['className']}: " + ", ".join(f"{a['name']} {a.get('type') or ''}".strip() for a in c.get("attributes") or [])
                for c in spec["classes"]] + [
            f"{r['source']} {r.get('sourceMultiplicity')} {r['type']} {r.get('targetMultiplicity')} {r['target']}"
            for r in spec.get("relationships") or []]
    stated = lambda part: {k: v for k, v in (part or {}).items() if v not in (None, [], "")}  # noqa: E731
    mods = frame.get("modifications") or ([frame["modification"]] if frame.get("modification") else [])
    return [f"{m['action']} {json.dumps(stated(m.get('target')), ensure_ascii=False)} "
            f"{json.dumps(stated(m.get('changes')), ensure_ascii=False)}" for m in mods]
