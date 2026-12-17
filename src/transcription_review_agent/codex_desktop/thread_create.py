"""Create one Codex Desktop thread through the app-tools pipe.

``create_thread`` is part of the live ``codex-app-tools`` catalog verified by
``tools/list``. The initial prompt is a visible model turn in the new thread.
This module does not send a second transcription turn and does not invent a
CLI, SDK, or UI path.

A ready result returns ``threadId``. A setup-only ``clientThreadId`` is not a
usable thread id and is treated as uncertain. An uncertain outcome is never
retried automatically.
"""

from __future__ import annotations

import fcntl
import json
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from transcription_review_agent.codex_desktop.client import (
    CodexProtocolError,
    _ambiguous,
    _rpc_reason,
    _tool_failed,
    new_call_id,
)
from transcription_review_agent.codex_desktop.execution_boundary import (
    require_provider_execution,
)
from transcription_review_agent.codex_desktop.focus import focus_verdict
from transcription_review_agent.codex_desktop.framing import FrameError
from transcription_review_agent.codex_desktop.pipe import CodexTransport, PipeError

_NAMESPACE = "codex_app"
CreationStatus = Literal["ready", "uncertain", "error", "blocked"]


@dataclass(frozen=True, slots=True)
class ThreadCreationRequest:
    """One document-scoped create.

    ``request_id`` is the idempotency key. ``source_thread_id`` is an existing
    conversation the app can read; it is not the thread this call creates.
    """

    request_id: str
    title: str
    prompt: str
    source_thread_id: str
    directory_name: str = ""


@dataclass(frozen=True, slots=True)
class ThreadCreationResult:
    status: CreationStatus
    request_id: str
    thread_id: str = ""
    host_id: str = ""
    client_thread_id: str = ""
    reason: str = ""
    sent: bool = False
    replayed: bool = False
    focus_preserved: bool | None = None
    ownership_evidence: str = ""

    def to_public_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "request_id": self.request_id,
            "thread_id": self.thread_id,
            "host_id": self.host_id,
            "client_thread_id": self.client_thread_id,
            "reason": self.reason,
            "sent": self.sent,
            "replayed": self.replayed,
            "focus_preserved": self.focus_preserved,
            "ownership_evidence": self.ownership_evidence,
        }


class ThreadCreationJournal:
    """Exactly-once create journal. Uncertain creates are never retried."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._records: dict[str, ThreadCreationResult] = {}
        if path.is_file():
            self._records = self._read()

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """Reload the journal and hold it across one reservation or completion.

        The lock is not held across the pipe call. A reservation left behind
        by an interrupted create is visible to the next caller and is not sent
        again. Completion reloads under this same lock and updates only its
        own request. Lock identity is ``<journal>.lock``.
        """

        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_name(self.path.name + ".lock")
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o644)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            self._records = self._read() if self.path.is_file() else {}
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def begin(self, request: ThreadCreationRequest) -> ThreadCreationResult | None:
        existing = self._records.get(request.request_id)
        if existing is None:
            return None
        if existing.status == "ready" and existing.thread_id:
            return ThreadCreationResult(
                status=existing.status,
                request_id=existing.request_id,
                thread_id=existing.thread_id,
                host_id=existing.host_id,
                client_thread_id=existing.client_thread_id,
                reason=existing.reason or "creation_reused",
                sent=existing.sent,
                replayed=True,
                focus_preserved=existing.focus_preserved,
                ownership_evidence=existing.ownership_evidence,
            )
        # Any non-ready prior attempt is fail-closed. Do not guess.
        return ThreadCreationResult(
            status="uncertain" if existing.status != "error" else "error",
            request_id=existing.request_id,
            thread_id=existing.thread_id,
            host_id=existing.host_id,
            client_thread_id=existing.client_thread_id,
            reason=existing.reason or "prior_creation_not_ready",
            sent=existing.sent,
            replayed=True,
            focus_preserved=existing.focus_preserved,
            ownership_evidence=existing.ownership_evidence,
        )

    def reserve(self, request: ThreadCreationRequest) -> None:
        if request.request_id in self._records:
            raise CodexProtocolError("creation request is already reserved")
        self._records[request.request_id] = ThreadCreationResult(
            status="uncertain",
            request_id=request.request_id,
            reason="creation_started",
            sent=False,
        )
        self._commit()

    def finish(self, result: ThreadCreationResult) -> None:
        """Record one completion without replacing any other request.

        The in-memory journal may be older than the file. The authoritative
        records are reloaded under ``exclusive`` and only this request is
        updated. An identical completion is a no-op. A different result for
        a request that is no longer the open reservation is refused.
        """

        with self.exclusive():
            existing = self._records.get(result.request_id)
            if existing is None or existing.request_id != result.request_id:
                raise CodexProtocolError("creation request was not reserved")
            if _same_creation(existing, result):
                return
            if not _open_creation(existing):
                raise CodexProtocolError(
                    "creation result conflicts with the stored result"
                )
            self._records[result.request_id] = result
            self._commit()

    def _commit(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = {
            "schema_version": "codex-thread-creation-journal-v1",
            "attempts": {
                key: value.to_public_dict() for key, value in self._records.items()
            },
        }
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, self.path)

    def _read(self) -> dict[str, ThreadCreationResult]:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema_version") != (
            "codex-thread-creation-journal-v1"
        ):
            raise CodexProtocolError("thread creation journal is invalid")
        attempts = raw.get("attempts")
        if not isinstance(attempts, dict):
            raise CodexProtocolError("thread creation journal is invalid")
        out: dict[str, ThreadCreationResult] = {}
        for key, item in attempts.items():
            if not isinstance(item, dict):
                raise CodexProtocolError("thread creation journal is invalid")
            out[str(key)] = ThreadCreationResult(
                status=item["status"],  # type: ignore[arg-type]
                request_id=str(item["request_id"]),
                thread_id=str(item.get("thread_id") or ""),
                host_id=str(item.get("host_id") or ""),
                client_thread_id=str(item.get("client_thread_id") or ""),
                reason=str(item.get("reason") or ""),
                sent=item.get("sent") is True,
                replayed=item.get("replayed") is True,
                focus_preserved=item.get("focus_preserved")
                if isinstance(item.get("focus_preserved"), bool)
                else None,
                ownership_evidence=str(item.get("ownership_evidence") or ""),
            )
        return out


def _open_creation(result: ThreadCreationResult) -> bool:
    """True for the reservation written before the pipe call."""

    return (
        result.status == "uncertain"
        and result.reason == "creation_started"
        and result.sent is False
        and result.thread_id == ""
    )


def _same_creation(stored: ThreadCreationResult, result: ThreadCreationResult) -> bool:
    """True when two completions describe the same stored outcome."""

    left = stored.to_public_dict()
    right = result.to_public_dict()
    left["replayed"] = False
    right["replayed"] = False
    return left == right


def source_thread_id(request: ThreadCreationRequest) -> str:
    """Envelope source conversation. Empty is rejected before any pipe call."""

    source = request.source_thread_id.strip()
    if not source:
        raise CodexProtocolError("bootstrap thread id is required")
    return source


def create_thread_params(
    request: ThreadCreationRequest, *, call_id: str
) -> dict[str, Any]:
    """Build a ``tools/call`` for ``create_thread``.

    The live ``tools/list`` schema requires ``prompt`` and ``target`` and
    allows an optional ``title``. The outer envelope ``threadId`` is the
    existing source conversation. The new document thread id is the result,
    not this field and not the creation request id.
    """

    if not call_id.strip():
        raise CodexProtocolError("tool call id is required")
    if not request.request_id.strip() or not request.prompt.strip():
        raise CodexProtocolError("creation request is incomplete")
    if request.request_id not in request.prompt:
        raise CodexProtocolError("creation request_id must occur in the prompt")
    source = source_thread_id(request)
    target: dict[str, Any] = {"type": "projectless"}
    if request.directory_name.strip():
        target["directoryName"] = request.directory_name.strip()
    arguments: dict[str, Any] = {
        "prompt": request.prompt,
        "target": target,
    }
    if request.title.strip():
        arguments["title"] = request.title.strip()
    return {
        "arguments": arguments,
        "callId": call_id,
        "callerSource": "codex",
        "namespace": _NAMESPACE,
        "threadId": source,
        "tool": "create_thread",
        "turnId": f"{call_id}-envelope",
    }


def _result_body(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the tool object, decoding the live ``contentItems`` wrapper.

    A direct object is unchanged. Malformed wrapper text stays on the outer
    object, which has no thread id and remains fail-closed.
    """

    items = payload.get("contentItems")
    if not isinstance(items, list) or not items or not isinstance(items[0], dict):
        return payload
    text = items[0].get("text")
    if not isinstance(text, str):
        return payload
    try:
        body = json.loads(text)
    except json.JSONDecodeError:
        return payload
    return body if isinstance(body, dict) else payload


def parse_create_thread_result(payload: dict[str, Any]) -> tuple[str, str, str]:
    """Return ``(thread_id, host_id, client_thread_id)``.

    Only ``threadId`` is usable for later sends. ``clientThreadId`` alone is
    not enough. A successful Desktop call puts that object in
    ``contentItems[0].text``.
    """

    payload = _result_body(payload)
    thread_id = _text(payload.get("threadId")) or _text(payload.get("thread_id"))
    host_id = _text(payload.get("hostId")) or _text(payload.get("host_id"))
    client = _text(payload.get("clientThreadId")) or _text(
        payload.get("client_thread_id")
    )
    thread = payload.get("thread")
    if not thread_id and isinstance(thread, dict):
        thread_id = _text(thread.get("id"))
        if not host_id:
            host_id = _text(thread.get("hostId")) or _text(thread.get("host_id"))
    return thread_id, host_id, client


class CodexThreadCreator:
    """One create through the Desktop pipe, with a durable creation journal."""

    def __init__(
        self, transport: CodexTransport, journal: ThreadCreationJournal
    ) -> None:
        self._transport = transport
        self._journal = journal

    def create(self, request: ThreadCreationRequest) -> ThreadCreationResult:
        source_thread_id(request)
        with self._journal.exclusive():
            prior = self._journal.begin(request)
            if prior is not None:
                return prior
            require_provider_execution()
            self._journal.reserve(request)
        call_id = new_call_id()
        params = create_thread_params(request, call_id=call_id)
        try:
            call = self._transport.call("tools/call", params, timeout_s=60)
        except (PipeError, FrameError, TimeoutError, OSError) as exc:
            result = ThreadCreationResult(
                status="uncertain",
                request_id=request.request_id,
                reason=f"create_uncertain:{type(exc).__name__}",
                sent=True,
            )
            self._journal.finish(result)
            return result
        verdict = focus_verdict(call.focus)
        if verdict == "codex_activated":
            result = ThreadCreationResult(
                status="blocked",
                request_id=request.request_id,
                reason="codex_window_activated",
                sent=True,
                focus_preserved=False,
            )
            self._journal.finish(result)
            return result
        response = call.response
        if "error" in response or _tool_failed(response):
            status: CreationStatus = "uncertain" if _ambiguous(response) else "error"
            result = ThreadCreationResult(
                status=status,
                request_id=request.request_id,
                reason=_rpc_reason(response),
                sent=status == "uncertain",
                focus_preserved=verdict == "preserved",
            )
            self._journal.finish(result)
            return result
        payload = response.get("result")
        if not isinstance(payload, dict):
            result = ThreadCreationResult(
                status="uncertain",
                request_id=request.request_id,
                reason="create_result_missing",
                sent=True,
                focus_preserved=verdict == "preserved",
            )
            self._journal.finish(result)
            return result
        thread_id, host_id, client = parse_create_thread_result(payload)
        if not thread_id:
            result = ThreadCreationResult(
                status="uncertain",
                request_id=request.request_id,
                client_thread_id=client,
                host_id=host_id,
                reason="create_returned_no_thread_id",
                sent=True,
                focus_preserved=verdict == "preserved",
            )
            self._journal.finish(result)
            return result
        evidence = (
            f"codex-app-tools create_thread for request {request.request_id}; "
            f"threadId={thread_id}; hostId={host_id or 'local'}"
        )
        result = ThreadCreationResult(
            status="ready",
            request_id=request.request_id,
            thread_id=thread_id,
            host_id=host_id or "local",
            client_thread_id=client,
            reason="created",
            sent=True,
            focus_preserved=verdict == "preserved",
            ownership_evidence=evidence,
        )
        self._journal.finish(result)
        return result


def bootstrap_prompt(
    *,
    request_id: str,
    batch_id: str,
    document_id: int,
    role: str = "",
) -> str:
    """Neutral create prompt. It is one model turn and not a transcription."""

    subject = f"batch {batch_id} document {document_id}"
    if role:
        subject = f"{subject} {role}"
    return (
        f"This thread is reserved for VS Archive desktop review "
        f"{subject}. "
        f"creation_request_id: {request_id}. "
        "Reply with exactly READY and no other text. Do not open other "
        "documents. Do not search the web."
    )


def creation_request_id(batch_id: str, document_id: int) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in batch_id)
    return f"create.{safe}.{document_id}.{uuid.uuid4().hex[:8]}"


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""
