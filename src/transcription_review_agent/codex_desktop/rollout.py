"""Read one completed Codex Desktop turn out of a rollout file.

This parses evidence that is already on disk. It does not open the app-tools
pipe and it does not send.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.codex_desktop.client import CodexProtocolError

_INPUT = "<input>"
_INPUT_END = "</input>"


@dataclass(frozen=True, slots=True)
class RolloutReply:
    thread_id: str
    turn_id: str
    dispatch_turn_id: str
    request_id: str
    reply: str
    rollout_sha256: str


def extract_rollout_reply(
    path: Path,
    *,
    thread_id: str,
    turn_id: str,
    dispatch_turn_id: str,
    request_id: str,
) -> RolloutReply:
    """Return the final answer bound to this thread, envelope, and turn.

    A missing id, a second parent envelope, or a final answer that disagrees
    with ``task_complete`` fails closed. Assistant text alone is not attribution.
    """

    if not thread_id.strip() or not turn_id.strip():
        raise CodexProtocolError("thread id and turn id are required")
    if not dispatch_turn_id.strip() or not request_id.strip():
        raise CodexProtocolError("dispatch envelope and request id are required")
    if path.is_symlink() or not path.is_file():
        raise CodexProtocolError("rollout is not a regular file")
    raw = path.read_bytes()
    parents: set[str] = set()
    triggers: set[str] = set()
    inputs: list[str] = []
    finals: list[str] = []
    completed: list[str] = []
    saw_thread = False
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CodexProtocolError(f"rollout line {line_number} is not JSON") from exc
        if not isinstance(event, dict):
            raise CodexProtocolError(f"rollout line {line_number} is not an object")
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        event_thread = payload.get("thread_id")
        event_turn = payload.get("turn_id")
        if event_turn == turn_id:
            if isinstance(event_thread, str):
                if event_thread != thread_id:
                    raise CodexProtocolError("rollout turn is on a different thread")
                saw_thread = True
            _collect(
                payload,
                parents=parents,
                triggers=triggers,
                inputs=inputs,
                finals=finals,
                completed=completed,
            )
    if not saw_thread:
        raise CodexProtocolError("rollout has no events for this turn and thread")
    if parents != {dispatch_turn_id}:
        raise CodexProtocolError("rollout parent envelope does not match the send")
    if triggers != {"app_tool_send_message"}:
        raise CodexProtocolError("rollout turn was not started by the send tool")
    if not any(request_id in item for item in inputs):
        raise CodexProtocolError("rollout send input does not contain the request id")
    if len(finals) != 1:
        raise CodexProtocolError("rollout final answer is missing or ambiguous")
    if completed != [finals[0]]:
        raise CodexProtocolError("rollout completion does not match the final answer")
    return RolloutReply(
        thread_id=thread_id,
        turn_id=turn_id,
        dispatch_turn_id=dispatch_turn_id,
        request_id=request_id,
        reply=finals[0],
        rollout_sha256=sha256_bytes(raw),
    )


def _collect(
    payload: dict[str, object],
    *,
    parents: set[str],
    triggers: set[str],
    inputs: list[str],
    finals: list[str],
    completed: list[str],
) -> None:
    kind = payload.get("type")
    if kind == "task_started":
        attribution = payload.get("turn_attribution")
        if not isinstance(attribution, dict):
            raise CodexProtocolError("rollout task start has no attribution")
        parent = attribution.get("parent_turn_id")
        trigger = attribution.get("turn_trigger")
        if not isinstance(parent, str) or not isinstance(trigger, str):
            raise CodexProtocolError("rollout task start attribution is incomplete")
        parents.add(parent)
        triggers.add(trigger)
        return
    if kind == "task_complete":
        message = payload.get("last_agent_message")
        if not isinstance(message, str):
            raise CodexProtocolError("rollout completion has no final message")
        completed.append(message)
        return
    if kind != "item_completed":
        return
    item = payload.get("item")
    if not isinstance(item, dict):
        return
    name = item.get("name")
    if name == "send_message_to_thread":
        output = item.get("output")
        if isinstance(output, str):
            inputs.extend(_input_sections(output))
        return
    if item.get("type") == "AgentMessage" and item.get("phase") == "final_answer":
        text = _message_text(item)
        if text is None:
            raise CodexProtocolError("rollout final answer has no text")
        finals.append(text)


def _input_sections(output: str) -> list[str]:
    found: list[str] = []
    start = 0
    while True:
        opening = output.find(_INPUT, start)
        if opening < 0:
            return found
        closing = output.find(_INPUT_END, opening + len(_INPUT))
        if closing < 0:
            raise CodexProtocolError("rollout send input is truncated")
        found.append(output[opening + len(_INPUT) : closing])
        start = closing + len(_INPUT_END)


def _message_text(item: dict[str, object]) -> str | None:
    content = item.get("content")
    if isinstance(content, list):
        texts = [
            part.get("text")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        if len(texts) == 1 and isinstance(texts[0], str):
            return texts[0]
        return None
    text = item.get("text")
    if isinstance(text, str):
        return text
    return None
