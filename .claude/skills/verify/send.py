"""Send one message to a running agent the way the editor does, and print every reply.

    AGENT_WS_URL=ws://localhost:8765 python .claude/skills/verify/send.py "create a class diagram for a library"
    AGENT_WS_URL=ws://localhost:8765 python .claude/skills/verify/send.py --event generator_result

A message makes the agent call its model. ``--event`` reports a finished generator run, which the agent
answers without a model call. Exit 0 when the agent answered, 1 when nothing came back in ``--wait`` seconds.
"""
import argparse
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests" / "live"))
from _agent_ws import connect  # noqa: E402


def parse(raw):
    """The payload of a frame: it is JSON inside the ``message`` of the outer frame."""
    frame = json.loads(raw)
    while isinstance(frame, dict) and isinstance(frame.get("message"), str):
        try:
            inner = json.loads(frame["message"])
        except ValueError:
            break
        if not (isinstance(inner, dict) and "action" in inner):
            break
        frame = inner
    return frame


async def main(args):
    session = f"verify_{uuid.uuid4().hex[:8]}"
    payload = {"action": "user_message", "protocolVersion": "2.0", "clientMode": "widget", "sessionId": session,
               "message": args.message, "context": {"activeDiagramType": args.diagram}}
    if args.event:
        payload |= {"action": "frontend_event", "eventType": args.event, "ok": True, "message": args.message or "Done.",
                    "metadata": {"generatorType": "sql"}}
    answered = False
    async with connect(os.environ.get("AGENT_WS_URL", "")) as ws:
        await ws.send(json.dumps({"action": "user_message", "user_id": session, "message": json.dumps(payload)}))
        wait = args.wait
        while True:
            try:
                reply = parse(await asyncio.wait_for(ws.recv(), timeout=wait))
            except asyncio.TimeoutError:
                break
            print(json.dumps(reply, ensure_ascii=False)[:args.width])
            if isinstance(reply, dict) and reply.get("action") not in (None, "progress", "stream_start", "stream_chunk"):
                answered, wait = True, 5  # a turn can send several replies
    return 0 if answered else 1


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("message", nargs="?", default="")
parser.add_argument("--event", help="send a frontend_event of this type instead of a user message")
parser.add_argument("--diagram", default="ClassDiagram", help="diagram type of the open tab")
parser.add_argument("--wait", type=float, default=160, help="seconds to wait for the first reply")
parser.add_argument("--width", type=int, default=600, help="characters printed per reply")
sys.exit(asyncio.run(main(parser.parse_args())))
