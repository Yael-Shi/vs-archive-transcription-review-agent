"""Send one registered desktop task through a provider sender, then install the reply.

This is the neutral half of automatic desktop dispatch. It names no desktop
application. A sender (see ``desktop_orchestration``) turns a published task
into one message for its own interface and performs the one send. This module
then

* checks the sealed image bytes before and after the send,
* refuses a message that names the other provider's task or the archive text,
* preserves the raw reply bytes before any schema decision,
* writes a provenance record beside them,
* copies the unmodified reply into the queue output slot only when the
  existing first-pass or challenge check accepts it.

The controller transitions stay in ``ReviewController`` and ``document_run``.
Nothing here writes the review ledger, repairs JSON, or resends. The transport
journals (Codex attempt journal, Grok resource registry) record provider
attempts. Exclusive local submission is the attempt file created with
``os.link``: only the caller that publishes that file may call ``send``. A
later caller that finds the same attempt may call ``recover`` when the sender
provides it. ``recover`` must not submit a new provider message. A sender
without ``recover`` leaves the attempt uncertain. An attempt with no preserved
reply stays uncertain, for every stage, and is not a provider rejection.
A raw reply that is already preserved for a request id is reused and neither
``send`` nor ``recover`` is called. A quarantine marker is published before
the raw bytes, so a crash between those writes cannot look like an ordinary
reply. Accepting that marker installs only the bytes whose SHA-256 was
recorded when the reply was quarantined.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from pydantic import ValidationError

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.codex_desktop.execution_boundary import (
    DesktopContainmentBlocked,
    OperatorStopped,
    active_run_dir,
    emergency_stop_active,
    require_provider_execution,
    write_emergency_stop,
)
from transcription_review_agent.review.desktop_result_intake import _place_exact
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPolicyError,
)
from transcription_review_agent.review.models import CropRecord, WorkRequest
from transcription_review_agent.review.paths import stage_dir_name
from transcription_review_agent.review.runtime import (
    CONFIRMED_PROVIDER_REJECTION_REASONS,
)

PROVENANCE_SCHEMA = "desktop-dispatch-provenance-v1"
ATTEMPT_SCHEMA = "desktop-dispatch-attempt-v1"
VERIFIED_SCHEMA = "desktop-dispatch-post-send-verified-v1"
BLOCKED_SCHEMA = "desktop-dispatch-integrity-blocked-v1"
QUARANTINE_SCHEMA = "desktop-dispatch-quarantine-v1"
ACCEPTANCE_SCHEMA = "desktop-dispatch-quarantine-acceptance-v1"
REJECTION_SCHEMA = "desktop-dispatch-quarantine-rejection-v1"
PROVIDER_REJECTION_SCHEMA = "desktop-dispatch-provider-rejection-v1"
ReplyStatus = Literal[
    "reply",
    "uncertain",
    "not_sent",
    "blocked",
    "quarantined",
    "provider_rejected",
]
Outcome = Literal[
    "installed",
    "invalid_reply",
    "uncertain",
    "not_sent",
    "blocked",
    "integrity_blocked",
    "quarantined",
    "operator_stopped",
    "provider_rejected",
]

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
_FIRST_PASS_JSON = "Write one JSON file. Dispatch is manual. No API is assumed.\n"
_FIRST_PASS_WRITE = re.compile(
    r"Write the model transcription to this Windows file and to no other path:\n"
    r"[^\n]+\n"
)
_FIRST_PASS_INDEX = (
    "Before transcribing, confirm that the parent directory contains "
    "desktop_queue.json.\n"
    "That index is the publication marker. If it is missing, or this "
    "directory is under .partial, stop and write nothing.\n"
)
_CHALLENGE_WRITE = re.compile(
    r"Write one JSON file and no other path:\n[^\n]+\n"
    r"If challenge_queue\.json is missing from the parent directory, "
    r"stop and write nothing\. Do not open the other provider directory\.\n"
)


def transport_request_id(task_id: str) -> str:
    """Correlation id for one send. It is derived from the exact task id."""

    return task_id.replace(":", ".")


@dataclass(frozen=True, slots=True)
class DispatchTask:
    """One published provider task and the facts a send is checked against."""

    request: WorkRequest
    task_dir: Path
    windows_task_dir: str
    output_path: Path
    packet_dir: Path
    windows_packet_dir: str
    evidence_sha256: tuple[str, ...]
    forbidden_texts: tuple[str, ...]

    @property
    def provider(self) -> str:
        return self.request.provider

    @property
    def stage(self) -> str:
        return self.request.stage

    @property
    def round_index(self) -> int:
        return self.request.round_index

    @property
    def request_id(self) -> str:
        return transport_request_id(self.request.task_id)


@dataclass(frozen=True, slots=True)
class PreparedSend:
    """The exact message and files a sender will submit. Nothing is sent yet."""

    request_id: str
    message: str
    attachments: tuple[Path, ...]
    mechanism: str


@dataclass(frozen=True, slots=True)
class DispatchReply:
    """What a sender observed. ``raw_reply`` is the model text, unchanged."""

    status: ReplyStatus
    raw_reply: str
    reason: str
    transport: Mapping[str, object]


class DesktopSender(Protocol):
    def prepare(self, task: DispatchTask) -> PreparedSend: ...

    def send(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply: ...


@dataclass(frozen=True, slots=True)
class DispatchRecord:
    provider: str
    stage: str
    round_index: int
    task_id: str
    request_id: str
    outcome: Outcome
    reason: str | None
    raw_sha256: str | None
    raw_path: str | None
    installed_path: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "installed_path": self.installed_path,
            "outcome": self.outcome,
            "provider": self.provider,
            "raw_path": self.raw_path,
            "raw_sha256": self.raw_sha256,
            "reason": self.reason,
            "request_id": self.request_id,
            "round_index": self.round_index,
            "stage": self.stage,
            "task_id": self.task_id,
        }


@dataclass(frozen=True, slots=True)
class _BoundSend:
    """A validated send that has not reserved an attempt or contacted a provider."""

    task: DispatchTask
    prepared: PreparedSend
    base: dict[str, object]
    paths: _Paths
    raw_present: bool


_SUBMISSION_HALT = (
    "blocked",
    "integrity_blocked",
    "quarantined",
    "operator_stopped",
)


def open_attempt_without_reply(preservation_dir: Path, task: DispatchTask) -> bool:
    """True when a send was reserved and no raw reply or quarantine was stored.

    A later call must not submit that request again. A preserved raw reply or
    a quarantine record is handled by the normal reuse path.
    """

    paths = _preservation_paths(preservation_dir, task)
    if (
        os.path.lexists(paths.raw)
        or os.path.lexists(paths.quarantine)
        or os.path.lexists(paths.blocked)
    ):
        return False
    return os.path.lexists(paths.attempt)


def dispatch_task(
    sender: DesktopSender,
    task: DispatchTask,
    *,
    preservation_dir: Path,
    validate: Callable[[bytes, WorkRequest], str | None],
) -> DispatchRecord:
    """Send once, preserve the raw reply, and install it only when it validates."""

    bound = _bind_dispatch(sender, task, preservation_dir=preservation_dir)
    if isinstance(bound, DispatchRecord):
        return bound
    return _submit_bound(sender, bound, validate=validate)


def dispatch_challenge_batch(
    items: Sequence[tuple[DesktopSender, DispatchTask]],
    *,
    preservation_dir: Path,
    validate: Callable[[bytes, WorkRequest], str | None],
) -> list[DispatchRecord]:
    """Prepare every challenge send, then submit in the same order.

    A preparation or validation failure raises before any provider is
    contacted. Attempt records are written only as each submission starts.
    After the first submission, a later provider can still remain unsent.
    """

    steps: list[DispatchRecord | tuple[DesktopSender, _BoundSend]] = []
    for sender, task in items:
        bound = _bind_dispatch(sender, task, preservation_dir=preservation_dir)
        if isinstance(bound, DispatchRecord):
            steps.append(bound)
        else:
            steps.append((sender, bound))
    records: list[DispatchRecord] = []
    for step in steps:
        if isinstance(step, DispatchRecord):
            records.append(step)
            if step.outcome in _SUBMISSION_HALT:
                break
            continue
        sender, bound = step
        records.append(_submit_bound(sender, bound, validate=validate))
        if records[-1].outcome in _SUBMISSION_HALT:
            break
    return records


def _bind_dispatch(
    sender: DesktopSender,
    task: DispatchTask,
    *,
    preservation_dir: Path,
) -> DispatchRecord | _BoundSend:
    """Validate one send without reserving an attempt or submitting it."""

    paths = _preservation_paths(preservation_dir, task)
    if os.path.lexists(paths.blocked):
        return _record(
            task,
            "integrity_blocked",
            _blocked_reason(paths.blocked),
            raw_path=paths.raw if os.path.lexists(paths.raw) else None,
        )
    raw_present = _require_regular_or_absent(paths.raw, "preserved reply")
    try:
        _require_evidence(task)
    except ReviewIntegrityError as exc:
        if raw_present:
            _block(paths, task, str(exc))
        raise
    prepared = sender.prepare(task)
    _check_prepared(task, prepared)
    return _BoundSend(
        task=task,
        prepared=prepared,
        base=_base_record(task, prepared),
        paths=paths,
        raw_present=raw_present,
    )


def _submit_bound(
    sender: DesktopSender,
    bound: _BoundSend,
    *,
    validate: Callable[[bytes, WorkRequest], str | None],
) -> DispatchRecord:
    """Reserve the attempt, submit once, and install a validated reply."""

    task = bound.task
    prepared = bound.prepared
    base = bound.base
    paths = bound.paths
    if not bound.raw_present and _operator_pause_applies():
        return _record(task, "operator_stopped", "operator_stopped")
    if bound.raw_present or os.path.lexists(paths.quarantine):
        return _reuse_preserved(bound, validate)
    expected = {**base, "schema_version": ATTEMPT_SCHEMA}
    # Refuse before creating the submission lock when nothing has been
    # reserved. A blocked or stopped dispatch then leaves no durable residue.
    # The same check is repeated inside the lock, which is the authorization
    # that actually precedes the claim.
    if not os.path.lexists(paths.attempt):
        refused = _execution_refusal(task)
        if refused is not None:
            return refused
    # The submission lock covers reservation and the sender call. It is not
    # the emergency-stop file, so a stop can still be recorded during a turn.
    # A newly reserved attempt may call send. An existing attempt may only
    # recover, and a sender without recover cannot submit again.
    with _submission_lock(paths.attempt):
        if os.path.lexists(paths.raw) or os.path.lexists(paths.quarantine):
            bound = _BoundSend(
                task=task,
                prepared=prepared,
                base=base,
                paths=paths,
                raw_present=os.path.lexists(paths.raw),
            )
            return _reuse_preserved(bound, validate)
        newly_reserved = False
        if not os.path.lexists(paths.attempt):
            refused = _execution_refusal(task)
            if refused is not None:
                return refused
            _claim_attempt(paths.attempt, expected)
            newly_reserved = True
        else:
            terminal = _existing_reservation(task, paths, expected)
            if terminal is not None:
                return terminal
            if _operator_pause_applies():
                return _record(task, "operator_stopped", "operator_stopped")
        try:
            if newly_reserved:
                reply = sender.send(task, prepared)
            else:
                reply = _recover_attempt(sender, task, prepared)
        except OperatorStopped as exc:
            return _record(task, "operator_stopped", exc.reason_code)
        except DesktopContainmentBlocked as exc:
            return _record(task, "blocked", exc.reason_code)
        if reply.status == "quarantined":
            raw = reply.raw_reply.encode("utf-8")
            return _hold_quarantine(bound, raw, dict(reply.transport), reply.reason)
        if (
            task.stage == "challenge"
            and reply.reason in CONFIRMED_PROVIDER_REJECTION_REASONS
        ):
            _write_provider_rejection(paths, task, reply.reason)
            return _record(task, "provider_rejected", reply.reason)
        if reply.status != "reply":
            if "computer_use" in (reply.reason or ""):
                _pause("computer_use_detected")
            return _record(task, reply.status, reply.reason or reply.status)
        raw = reply.raw_reply.encode("utf-8")
        _place_exact(paths.raw, raw)
        _publish_provenance(paths.provenance, base, raw, dict(reply.transport))
        return _install_raw(bound, raw, validate)


def _existing_reservation(
    task: DispatchTask, paths: _Paths, expected: dict[str, object]
) -> DispatchRecord | None:
    """Return a terminal reservation, or None when recovery may be attempted.

    A preserved raw reply uses the reuse path before this check. A confirmed
    rejection stays a confirmed rejection and does not call the sender. A
    matching attempt is not permission to start another submission. The caller
    holds the submission lock and may only recover. A mismatched attempt is
    an integrity failure.
    """

    if not os.path.lexists(paths.attempt):
        return None
    if _read_record(paths.attempt, "dispatch attempt record") != expected:
        raise ReviewIntegrityError(
            "dispatch attempt record does not match this request"
        )
    if os.path.lexists(paths.provider_rejection):
        loaded = _read_record(paths.provider_rejection, "provider rejection")
        reason = loaded.get("reason")
        if reason not in CONFIRMED_PROVIDER_REJECTION_REASONS:
            raise ReviewIntegrityError(
                "provider rejection record is not a confirmed rejection"
            )
        return _record(task, "provider_rejected", str(reason))
    return None


def _write_provider_rejection(paths: _Paths, task: DispatchTask, reason: str) -> None:
    if reason not in CONFIRMED_PROVIDER_REJECTION_REASONS:
        raise ReviewIntegrityError(
            "provider rejection record is not a confirmed rejection"
        )
    if os.path.lexists(paths.provider_rejection):
        loaded = _read_record(paths.provider_rejection, "provider rejection")
        if (
            loaded.get("reason") != reason
            or loaded.get("request_id") != task.request_id
        ):
            raise ReviewIntegrityError(
                "provider rejection record does not match this attempt"
            )
        return
    _write_new(
        paths.provider_rejection,
        {
            "schema_version": PROVIDER_REJECTION_SCHEMA,
            "request_id": task.request_id,
            "reason": reason,
            "retry": False,
        },
    )


def _execution_refusal(task: DispatchTask) -> DispatchRecord | None:
    """Return a refusal record when this process may not start a submission."""

    try:
        require_provider_execution()
    except OperatorStopped as exc:
        return _record(task, "operator_stopped", exc.reason_code)
    except DesktopContainmentBlocked as exc:
        return _record(task, "blocked", exc.reason_code)
    return None


def _operator_pause_applies() -> bool:
    run_dir = active_run_dir()
    return run_dir is not None and emergency_stop_active(run_dir)


def _pause(reason: str) -> None:
    run_dir = active_run_dir()
    if run_dir is not None:
        write_emergency_stop(run_dir, reason)


def _recover_attempt(
    sender: DesktopSender, task: DispatchTask, prepared: PreparedSend
) -> DispatchReply:
    """Collect an existing attempt without submitting it again.

    ``send`` is not called. A sender that has no ``recover`` method cannot
    turn the second advance into another provider submission. ``recover``
    itself must not fall back to sending.
    """

    recover = getattr(sender, "recover", None)
    if not callable(recover):
        return DispatchReply(
            "uncertain",
            "",
            "recovery_unavailable",
            {"recovery": False},
        )
    reply = recover(task, prepared)
    if not isinstance(reply, DispatchReply):
        raise ReviewIntegrityError("recovery did not return a dispatch reply")
    return reply


def _reuse_preserved(
    bound: _BoundSend,
    validate: Callable[[bytes, WorkRequest], str | None],
) -> DispatchRecord:
    """Reuse a preserved reply. A quarantine is not installed from recovery.

    An accepted quarantine is installed only from the byte snapshot whose
    hash matches the quarantine marker and the acceptance record.
    """

    task = bound.task
    paths = bound.paths
    if os.path.lexists(paths.rejection):
        raw = paths.raw.read_bytes() if bound.raw_present else b""
        return _record(
            task,
            "quarantined",
            "quarantine_rejected",
            raw_path=paths.raw if bound.raw_present else None,
            raw=raw or None,
        )
    if os.path.lexists(paths.quarantine) and not os.path.lexists(paths.acceptance):
        raw = paths.raw.read_bytes() if bound.raw_present else b""
        return _record(
            task,
            "quarantined",
            "computer_use_quarantine",
            raw_path=paths.raw if bound.raw_present else None,
            raw=raw or None,
        )
    if os.path.lexists(paths.quarantine):
        raw = _quarantine_preflight(paths, task)
        _require_acceptance(paths, task, raw)
        return _install_raw(_quarantine_bound(task, paths), raw, validate)
    if not bound.raw_present:
        return _record(task, "quarantined", "computer_use_quarantine")
    raw = paths.raw.read_bytes()
    base = bound.base
    _settle_provenance(paths, base, raw)
    unverified = _unverified_reason(paths, base, raw)
    if unverified is not None:
        _block(paths, task, unverified, raw)
        return _record(
            task,
            "integrity_blocked",
            f"integrity blocked: {unverified}",
            raw_path=paths.raw,
            raw=raw,
        )
    return _install_raw(bound, raw, validate)


def _hold_quarantine(
    bound: _BoundSend,
    raw: bytes,
    transport: dict[str, object],
    reason: str,
) -> DispatchRecord:
    """Keep the reply and the incident, and keep it out of the queue."""

    paths = bound.paths
    # The marker is the authority. Raw bytes written first would be reused as
    # an ordinary reply if the process died before the marker.
    if not os.path.lexists(paths.quarantine):
        _write_new(
            paths.quarantine,
            {
                "schema_version": QUARANTINE_SCHEMA,
                "request_id": bound.task.request_id,
                "reason": reason or "computer_use_detected",
                "raw_sha256": sha256_bytes(raw),
                "transport": transport,
                "retry": False,
            },
        )
    _place_exact(paths.raw, raw)
    _pause("computer_use_detected")
    return _record(
        bound.task,
        "quarantined",
        reason or "computer_use_detected",
        raw_path=paths.raw,
        raw=raw,
    )


def _require_sha256(value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ReviewIntegrityError("quarantine hash is invalid")
    return value


def _quarantine_snapshot(paths: _Paths, task: DispatchTask) -> bytes:
    """Read the quarantined reply once and bind it to the original marker.

    The returned bytes are the only bytes validation and installation may use.
    A missing hash, a changed file, or a different task or attempt fails closed
    without rewriting the marker.
    """

    if not os.path.lexists(paths.quarantine) or not os.path.lexists(paths.raw):
        raise ReviewIntegrityError("quarantined reply is missing")
    marker = _read_record(paths.quarantine, "quarantine record")
    if marker.get("schema_version") != QUARANTINE_SCHEMA:
        raise ReviewIntegrityError("quarantine record is invalid")
    if marker.get("request_id") != task.request_id:
        raise ReviewIntegrityError("quarantine record does not match this task")
    recorded = _require_sha256(marker.get("raw_sha256"))
    raw = paths.raw.read_bytes()
    if sha256_bytes(raw) != recorded:
        raise ReviewIntegrityError("quarantine hash does not match the preserved reply")
    _require_attempt_identity(paths, task)
    return raw


def _require_attempt_identity(paths: _Paths, task: DispatchTask) -> None:
    if not os.path.lexists(paths.attempt):
        raise ReviewIntegrityError("quarantined reply has no attempt record")
    attempt = _read_record(paths.attempt, "dispatch attempt record")
    request = task.request
    expected: dict[str, object] = {
        "schema_version": ATTEMPT_SCHEMA,
        "request_id": task.request_id,
        "task_id": request.task_id,
        "attempt": request.attempt,
        "batch_id": request.batch_id,
        "document_id": request.document_id,
        "job_id": request.job_id,
        "provider": request.provider,
        "stage": request.stage,
        "round_index": request.round_index,
        "source_bundle_sha256": request.source_bundle_sha256,
        "evidence_sha256": sorted(set(task.evidence_sha256)),
    }
    if any(attempt.get(key) != value for key, value in expected.items()):
        raise ReviewIntegrityError("quarantine attempt does not match this task")


def _acceptance_body(task: DispatchTask, raw: bytes) -> dict[str, object]:
    return {
        "schema_version": ACCEPTANCE_SCHEMA,
        "request_id": task.request_id,
        "task_id": task.request.task_id,
        "attempt": task.request.attempt,
        "raw_sha256": sha256_bytes(raw),
        "confirmed": True,
    }


def _require_acceptance(paths: _Paths, task: DispatchTask, raw: bytes) -> None:
    if not os.path.lexists(paths.acceptance):
        raise ReviewIntegrityError("quarantine acceptance is missing")
    loaded = _read_record(paths.acceptance, "quarantine acceptance")
    if loaded != _acceptance_body(task, raw):
        raise ReviewIntegrityError(
            "quarantine acceptance does not match the preserved reply"
        )


def _bind_acceptance(paths: _Paths, task: DispatchTask, raw: bytes) -> None:
    if os.path.lexists(paths.acceptance):
        _require_acceptance(paths, task, raw)
        return
    _write_new(paths.acceptance, _acceptance_body(task, raw))


def _quarantine_bound(task: DispatchTask, paths: _Paths) -> _BoundSend:
    """Bound used by acceptance and by reuse of an accepted quarantine."""

    prepared = PreparedSend(task.request_id, "", (), "quarantine_acceptance")
    return _BoundSend(
        task=task,
        prepared=prepared,
        base=_base_record(task, prepared),
        paths=paths,
        raw_present=True,
    )


def _quarantine_preflight(paths: _Paths, task: DispatchTask) -> bytes:
    """Identity, evidence, hash, and any prior verification for one reply.

    The returned bytes are the snapshot those checks accepted. Nothing is
    written. A missing verification record is an interrupted installation,
    not a failed check.
    """

    raw = _quarantine_snapshot(paths, task)
    _require_evidence(task)
    base = _quarantine_bound(task, paths).base
    if os.path.lexists(paths.verified):
        loaded = _read_record(paths.verified, "post-send verification record")
        if loaded != _verified_body(base, raw):
            raise ReviewIntegrityError(
                "post-send verification record does not match this reply"
            )
    return raw


def _install_raw(
    bound: _BoundSend,
    raw: bytes,
    validate: Callable[[bytes, WorkRequest], str | None],
) -> DispatchRecord:
    task = bound.task
    paths = bound.paths
    base = bound.base
    try:
        _require_evidence(task)
    except ReviewIntegrityError as exc:
        _block(paths, task, str(exc), raw)
        raise
    if not os.path.lexists(paths.verified):
        _write_new(paths.verified, _verified_body(base, raw))
    failure = validate(raw, task.request)
    if failure is not None:
        return _record(
            task,
            "invalid_reply",
            failure,
            raw_path=paths.raw,
            raw=raw,
        )
    _place_exact(task.output_path, raw)
    return _record(
        task,
        "installed",
        None,
        raw_path=paths.raw,
        raw=raw,
        installed=task.output_path,
    )


def accept_quarantined_reply(
    task: DispatchTask,
    *,
    preservation_dir: Path,
    validate: Callable[[bytes, WorkRequest], str | None],
    confirm: bool,
) -> DispatchRecord:
    """Install one quarantined reply after ordinary validation. No new send."""

    if not confirm:
        raise ReviewPolicyError("quarantine acceptance was not confirmed")
    paths = _preservation_paths(preservation_dir, task)
    with _quarantine_decision(paths):
        if os.path.lexists(paths.rejection):
            raise ReviewPolicyError("quarantined reply was rejected")
        raw = _quarantine_preflight(paths, task)
        failure = validate(raw, task.request)
        if failure is not None:
            return _record(task, "invalid_reply", failure, raw_path=paths.raw, raw=raw)
        _bind_acceptance(paths, task, raw)
    return _install_raw(_quarantine_bound(task, paths), raw, validate)


def reject_quarantined_reply(
    task: DispatchTask,
    *,
    preservation_dir: Path,
    confirm: bool,
) -> DispatchRecord:
    """Record a rejection. The raw reply stays, and nothing is sent again."""

    if not confirm:
        raise ReviewPolicyError("quarantine rejection was not confirmed")
    paths = _preservation_paths(preservation_dir, task)
    with _quarantine_decision(paths):
        if not os.path.lexists(paths.quarantine):
            raise ReviewIntegrityError("quarantined reply is missing")
        if os.path.lexists(paths.acceptance):
            raise ReviewPolicyError("quarantined reply was accepted")
        if not os.path.lexists(paths.rejection):
            _write_new(
                paths.rejection,
                {
                    "schema_version": REJECTION_SCHEMA,
                    "request_id": task.request_id,
                    "retry": False,
                },
            )
    raw = paths.raw.read_bytes() if os.path.lexists(paths.raw) else None
    return _record(
        task,
        "quarantined",
        "quarantine_rejected",
        raw_path=paths.raw if raw is not None else None,
        raw=raw,
    )


def inspect_quarantine(preservation_dir: Path, task: DispatchTask) -> dict[str, object]:
    """Read the preserved quarantine record. This does not accept it."""

    paths = _preservation_paths(preservation_dir, task)
    if not os.path.lexists(paths.quarantine):
        raise ReviewIntegrityError("quarantined reply is missing")
    record = _read_record(paths.quarantine, "quarantine record")
    record["raw_path"] = str(paths.raw) if os.path.lexists(paths.raw) else None
    record["accepted"] = os.path.lexists(paths.acceptance)
    record["rejected"] = os.path.lexists(paths.rejection)
    return record


# New sends use the first sentence. The second is the sentence already hashed
# into dispatch attempts that were recorded before that wording changed.
_CODEX_FILE_ACCESS_SENTENCE = "Read files by absolute path from there only.\n"
_RECORDED_CODEX_FILE_ACCESS_SENTENCES = (
    _CODEX_FILE_ACCESS_SENTENCE,
    "Open files by absolute path from there only.\n",
)
_CODEX_DISPATCH_MECHANISM = "codex_app_tools_pipe"


def codex_dispatch_message(
    *,
    prompt: str,
    request: WorkRequest,
    windows_task_dir: str,
    request_id: str,
    file_access_sentence: str = _CODEX_FILE_ACCESS_SENTENCE,
) -> str:
    """The Codex message `prepare` submits. Its hash is the attempt binding."""

    identity = json.dumps(identity_values(request), indent=2, sort_keys=True)
    return (
        f"{reply_delivery_prompt(prompt, request.stage)}"
        f"This task directory is {windows_task_dir}. Every file named "
        f"above is under it. {file_access_sentence}"
        f"request_id: {request_id}\n"
        f"Identity values, copy exactly:\n{identity}\n"
        "Reply with exactly one JSON object as the final answer. No "
        "preamble, no Markdown code fence, no other text.\n"
        "Delivery override: where any task file says to write one JSON "
        "file, return that JSON object as the final answer instead. Do not "
        "write any file.\n"
    )


def challenge_prompt_matches_attempt(
    prompt: str,
    request: WorkRequest,
    windows_task_dir: str,
    attempt: Mapping[str, object],
) -> bool:
    """True when `prompt` is the text hashed into this pre-send attempt.

    Codex challenge dispatch embeds the prompt in the message and records
    that message hash before the send. Grok's challenge message does not
    contain `prompt.txt`, so a differing Grok prompt has no such binding.
    """

    if request.provider != "gpt" or request.stage != "challenge":
        return False
    if not _attempt_identifies_request(attempt, request):
        return False
    recorded = attempt.get("message_sha256")
    if not isinstance(recorded, str):
        return False
    request_id = transport_request_id(request.task_id)
    for sentence in _RECORDED_CODEX_FILE_ACCESS_SENTENCES:
        try:
            message = codex_dispatch_message(
                prompt=prompt,
                request=request,
                windows_task_dir=windows_task_dir,
                request_id=request_id,
                file_access_sentence=sentence,
            )
        except ReviewIntegrityError:
            return False
        if sha256_bytes(message.encode("utf-8")) == recorded:
            return True
    return False


def _attempt_identifies_request(
    attempt: Mapping[str, object], request: WorkRequest
) -> bool:
    expected: dict[str, object] = {
        "attempt": request.attempt,
        "batch_id": request.batch_id,
        "document_id": request.document_id,
        "job_id": request.job_id,
        "mechanism": _CODEX_DISPATCH_MECHANISM,
        "provider": request.provider,
        "provider_interface": request.provider_interface,
        "request_id": transport_request_id(request.task_id),
        "round_index": request.round_index,
        "schema_version": ATTEMPT_SCHEMA,
        "source_bundle_sha256": request.source_bundle_sha256,
        "stage": request.stage,
        "task_id": request.task_id,
    }
    return all(attempt.get(key) == value for key, value in expected.items())


def reply_delivery_prompt(prompt: str, stage: str) -> str:
    """Turn "write one file" into "reply with one JSON object".

    Only the delivery lines change. Review instructions are untouched. Each
    delivery line must match exactly once, so a prompt that drifts from the
    published wording is refused instead of silently adapted.
    """

    if stage == "first_pass":
        text = _swap_once(
            prompt,
            _FIRST_PASS_JSON,
            "Return exactly one JSON object as the final answer and no other text. "
            "Dispatch is manual. No API is assumed.\n",
        )
        text = _swap_pattern(
            text,
            _FIRST_PASS_WRITE,
            "Do not write any file. The final answer is the model transcription.\n",
        )
        return _swap_once(text, _FIRST_PASS_INDEX, "")
    if stage == "challenge":
        return _swap_pattern(
            prompt,
            _CHALLENGE_WRITE,
            "Do not write any file. The final answer is that one JSON object "
            "and no other text.\n"
            "Do not open the other provider directory.\n",
        )
    if stage == "localization":
        if (
            "Do not write any file." not in prompt
            or "Reply with one JSON object" not in prompt
            or "indexed-overlapping-horizontal-bands-1" not in prompt
        ):
            raise ReviewPolicyError("desktop dispatch covers first_pass and challenge")
        return prompt
    raise ReviewPolicyError("desktop dispatch covers first_pass and challenge")


def identity_values(request: WorkRequest) -> dict[str, object]:
    """Identity fields the reply must copy. These come from the work request."""

    values: dict[str, object] = {
        "schema_version": "review-provider-output-v1",
        "provider": request.provider,
        "provider_interface": request.provider_interface,
        "task_id": request.task_id,
        "job_id": request.job_id,
        "batch_id": request.batch_id,
        "document_id": request.document_id,
        "attempt": request.attempt,
        "source_bundle_sha256": request.source_bundle_sha256,
        "stage": request.stage,
    }
    if request.stage == "challenge":
        values["round_index"] = request.round_index
    return values


def challenge_evidence_hashes(task_dir: Path) -> tuple[str, ...]:
    """Page and crop hashes the published challenge names, sorted."""

    recorded: set[str] = set()
    crops = task_dir / "input" / "crops"
    if crops.is_dir():
        for path in sorted(crops.glob("*.json")):
            try:
                record = CropRecord.model_validate_json(path.read_bytes())
            except ValidationError as exc:
                raise ReviewIntegrityError(
                    "sealed crop manifest does not match the schema"
                ) from exc
            recorded.add(record.page_sha256)
            if record.crop_sha256 is not None:
                recorded.add(record.crop_sha256)
    disputes = task_dir / "input" / "disputes.json"
    if disputes.is_file():
        try:
            payload = json.loads(disputes.read_bytes())
        except json.JSONDecodeError as exc:
            raise ReviewIntegrityError("sealed dispute manifest is not JSON") from exc
        groups = payload.get("groups") if isinstance(payload, dict) else None
        for group in groups if isinstance(groups, list) else []:
            if isinstance(group, dict):
                for key in ("page_sha256", "crop_sha256"):
                    value = group.get(key)
                    if isinstance(value, str):
                        recorded.add(value)
    if not recorded:
        raise ReviewIntegrityError("sealed task manifest does not record an image hash")
    return tuple(sorted(recorded))


def present_image_hashes(task: DispatchTask) -> tuple[str, ...]:
    """Hashes of the image files a provider would be shown, sorted and unique."""

    found: set[str] = set()
    for path in _image_files(task.task_dir):
        if path.is_symlink():
            raise ReviewIntegrityError("refusing a symlinked sealed image")
        found.add(sha256_bytes(path.read_bytes()))
    return tuple(sorted(found))


def _image_files(task_dir: Path) -> list[Path]:
    paths = [
        path
        for path in task_dir.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    ]
    inputs = task_dir / "input"
    if inputs.is_dir():
        paths.extend(
            path
            for path in inputs.rglob("*")
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        )
    return sorted(paths)


def _require_evidence(task: DispatchTask) -> None:
    if present_image_hashes(task) != tuple(sorted(set(task.evidence_sha256))):
        raise ReviewIntegrityError("sealed image bytes do not match the published task")


def _check_prepared(task: DispatchTask, prepared: PreparedSend) -> None:
    if prepared.request_id != task.request_id:
        raise ReviewIntegrityError("send request id does not match the task id")
    if not prepared.message.strip() or prepared.request_id not in prepared.message:
        raise ReviewIntegrityError("send message does not carry its request id")
    for text in task.forbidden_texts:
        if text and text in prepared.message:
            raise ReviewIntegrityError(
                "send message names the other provider or the archive transcription"
            )
    roots = [task.task_dir.resolve(), task.packet_dir.resolve()]
    for path in prepared.attachments:
        if path.is_symlink():
            raise ReviewIntegrityError("refusing a symlinked attachment")
        resolved = path.resolve()
        if not resolved.is_file() or not any(
            root == resolved.parent or root in resolved.parents for root in roots
        ):
            raise ReviewIntegrityError("attachment is outside this provider's task")
        if resolved.suffix.lower() in _IMAGE_SUFFIXES and (
            sha256_bytes(resolved.read_bytes()) not in task.evidence_sha256
        ):
            raise ReviewIntegrityError("attached image is not sealed task evidence")


@dataclass(frozen=True, slots=True)
class _Paths:
    raw: Path
    provenance: Path
    attempt: Path
    verified: Path
    blocked: Path
    quarantine: Path
    acceptance: Path
    rejection: Path
    provider_rejection: Path


def _preservation_paths(preservation_dir: Path, task: DispatchTask) -> _Paths:
    directory = (
        preservation_dir
        / "dispatch"
        / stage_dir_name(task.stage, task.round_index)
        / task.provider
    )
    stem = directory / task.request_id
    return _Paths(
        raw=stem.with_name(f"{task.request_id}.raw.txt"),
        provenance=stem.with_name(f"{task.request_id}.provenance.json"),
        attempt=stem.with_name(f"{task.request_id}.attempt.json"),
        verified=stem.with_name(f"{task.request_id}.verified.json"),
        blocked=stem.with_name(f"{task.request_id}.integrity_blocked.json"),
        quarantine=stem.with_name(f"{task.request_id}.quarantine.json"),
        acceptance=stem.with_name(f"{task.request_id}.acceptance.json"),
        rejection=stem.with_name(f"{task.request_id}.rejection.json"),
        provider_rejection=stem.with_name(f"{task.request_id}.provider-rejection.json"),
    )


def _base_record(task: DispatchTask, prepared: PreparedSend) -> dict[str, object]:
    """Identity, message, and evidence a send is bound to. No reply fields."""

    request = task.request
    return {
        "attachment_sha256": [
            sha256_bytes(item.read_bytes()) for item in prepared.attachments
        ],
        "attempt": request.attempt,
        "batch_id": request.batch_id,
        "document_id": request.document_id,
        "evidence_sha256": sorted(set(task.evidence_sha256)),
        "job_id": request.job_id,
        "mechanism": prepared.mechanism,
        "message_sha256": sha256_bytes(prepared.message.encode("utf-8")),
        "provider": request.provider,
        "provider_interface": request.provider_interface,
        "request_id": prepared.request_id,
        "round_index": request.round_index,
        "schema_version": PROVENANCE_SCHEMA,
        "source_bundle_sha256": request.source_bundle_sha256,
        "stage": request.stage,
        "task_id": request.task_id,
    }


def _require_regular_or_absent(path: Path, label: str) -> bool:
    """True for a regular file, False when absent. A link or other node is refused."""

    if not os.path.lexists(path):
        return False
    if path.is_symlink() or not path.is_file():
        raise ReviewIntegrityError(f"{label} is not a regular file")
    return True


def _read_record(path: Path, label: str) -> dict[str, object]:
    _require_regular_or_absent(path, label)
    try:
        loaded = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ReviewIntegrityError(f"{label} is not readable JSON") from exc
    if not isinstance(loaded, dict):
        raise ReviewIntegrityError(f"{label} is not an object")
    return loaded


def _write_new(path: Path, body: Mapping[str, object]) -> None:
    """Publish a record that does not exist yet. An existing one is never replaced."""

    if os.path.lexists(path):
        raise ReviewIntegrityError("refusing to replace an existing dispatch record")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    temporary.write_text(
        json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    try:
        os.link(temporary, path)
    except FileExistsError as exc:
        raise ReviewIntegrityError(
            "refusing to replace an existing dispatch record"
        ) from exc
    finally:
        temporary.unlink(missing_ok=True)


def _claim_attempt(path: Path, body: dict[str, object]) -> bool:
    """True only when this call publishes the reservation.

    An existing matching record belongs to whoever published it. Matching
    bytes do not authorize another send. A mismatch is an integrity failure
    and is not sent.
    """

    if os.path.lexists(path):
        if _read_record(path, "dispatch attempt record") != body:
            raise ReviewIntegrityError(
                "dispatch attempt record does not match this request"
            )
        return False
    try:
        _write_new(path, body)
    except ReviewIntegrityError:
        if not os.path.lexists(path):
            raise
        if _read_record(path, "dispatch attempt record") != body:
            raise ReviewIntegrityError(
                "dispatch attempt record does not match this request"
            ) from None
        return False
    return True


@contextmanager
def _submission_lock(attempt: Path) -> Iterator[None]:
    """One submission at a time for one request. Released on every exit.

    Emergency stop uses a different file and does not need this lock, including
    while the sender is inside the critical section.
    """

    attempt.parent.mkdir(parents=True, exist_ok=True)
    lock_path = attempt.with_name(attempt.name + ".submission.lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


@contextmanager
def _quarantine_decision(paths: _Paths) -> Iterator[None]:
    """Serialize acceptance and rejection of one quarantined reply.

    The lock covers the check and the marker write only. It is not held
    across a provider call, and emergency stop does not use this file.
    """

    paths.quarantine.parent.mkdir(parents=True, exist_ok=True)
    lock_path = paths.quarantine.with_name(paths.quarantine.name + ".decision.lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _provenance_body(
    base: dict[str, object], raw: bytes, transport: dict[str, object]
) -> dict[str, object]:
    return {
        **base,
        "raw_reply_bytes": len(raw),
        "raw_reply_sha256": sha256_bytes(raw),
        "transport": transport,
    }


def _verify_provenance(
    loaded: dict[str, object], base: dict[str, object], raw: bytes
) -> None:
    expected = _provenance_body(base, raw, {})
    loaded = dict(loaded)
    transport = loaded.pop("transport", None)
    loaded.pop("recovered_after_interruption", None)
    expected.pop("transport")
    if not isinstance(transport, dict) or loaded != expected:
        raise ReviewIntegrityError(
            "dispatch provenance does not match the request, message, evidence, "
            "and preserved reply"
        )


def _publish_provenance(
    path: Path, base: dict[str, object], raw: bytes, transport: dict[str, object]
) -> None:
    if os.path.lexists(path):
        _verify_provenance(_read_record(path, "dispatch provenance"), base, raw)
        return
    _write_new(path, _provenance_body(base, raw, transport))


def _settle_provenance(paths: _Paths, base: dict[str, object], raw: bytes) -> None:
    """Check provenance before a preserved reply is reused.

    Missing provenance is accepted only after an interruption between the
    reply and its provenance, and only when the attempt record written before
    the send matches this exact request. The reply is not sent again.
    """

    if os.path.lexists(paths.provenance):
        _verify_provenance(
            _read_record(paths.provenance, "dispatch provenance"), base, raw
        )
        return
    if not os.path.lexists(paths.attempt):
        raise ReviewIntegrityError(
            "preserved reply has no provenance and no attempt record"
        )
    attempt = _read_record(paths.attempt, "dispatch attempt record")
    if attempt != {**base, "schema_version": ATTEMPT_SCHEMA}:
        raise ReviewIntegrityError(
            "dispatch attempt record does not match this request"
        )
    body = _provenance_body(base, raw, {"recovered_after_interruption": True})
    body["recovered_after_interruption"] = True
    _write_new(paths.provenance, body)


def _verified_body(base: dict[str, object], raw: bytes) -> dict[str, object]:
    """Written only after the post-send evidence check passed for this reply."""

    return {
        **base,
        "raw_reply_sha256": sha256_bytes(raw),
        "schema_version": VERIFIED_SCHEMA,
        "post_send_evidence_verified": True,
    }


def _unverified_reason(
    paths: _Paths, base: dict[str, object], raw: bytes
) -> str | None:
    """None only when durable state shows the post-send check completed."""

    if not os.path.lexists(paths.verified):
        return "post-send evidence verification did not complete for this reply"
    try:
        loaded = _read_record(paths.verified, "post-send verification record")
    except ReviewIntegrityError as exc:
        return f"post-send verification record is unusable: {exc}"
    if loaded != _verified_body(base, raw):
        return "post-send verification record does not match this reply"
    return None


def _block(
    paths: _Paths, task: DispatchTask, reason: str, raw: bytes | None = None
) -> None:
    """Durably mark this attempt. The preserved reply is never installed."""

    if os.path.lexists(paths.blocked):
        return
    if raw is None and os.path.lexists(paths.raw):
        raw = paths.raw.read_bytes()
    _write_new(
        paths.blocked,
        {
            "evidence_sha256": sorted(set(task.evidence_sha256)),
            "raw_reply_sha256": None if raw is None else sha256_bytes(raw),
            "reason": reason,
            "request_id": task.request_id,
            "schema_version": BLOCKED_SCHEMA,
            "task_id": task.request.task_id,
        },
    )


def _blocked_reason(path: Path) -> str:
    try:
        loaded = _read_record(path, "integrity marker")
    except ReviewIntegrityError:
        return "integrity marker is present and unreadable"
    reason = loaded.get("reason")
    return (
        f"integrity blocked: {reason}"
        if isinstance(reason, str)
        else "integrity blocked"
    )


def _record(
    task: DispatchTask,
    outcome: Outcome,
    reason: str | None,
    *,
    raw_path: Path | None = None,
    raw: bytes | None = None,
    installed: Path | None = None,
) -> DispatchRecord:
    return DispatchRecord(
        provider=task.provider,
        stage=task.stage,
        round_index=task.round_index,
        task_id=task.request.task_id,
        request_id=task.request_id,
        outcome=outcome,
        reason=reason,
        raw_sha256=None if raw is None else sha256_bytes(raw),
        raw_path=None if raw_path is None else str(raw_path),
        installed_path=None if installed is None else str(installed),
    )


def _swap_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ReviewIntegrityError(
            "task prompt does not match the desktop dispatch adapter"
        )
    return text.replace(old, new)


def _swap_pattern(text: str, pattern: re.Pattern[str], new: str) -> str:
    adapted, count = pattern.subn(lambda _match: new, text)
    if count != 1:
        raise ReviewIntegrityError(
            "task prompt does not match the desktop dispatch adapter"
        )
    return adapted
