"""Resume one document from the review ledger through the existing stages.

Deterministic steps call ``ReviewController`` and the desktop intake that
already exists. This module does not call a model, invent a reading, close a
challenge, or finalize unless the operator passes that operation explicitly.
Closure and finalization are separate. A
desktop result that is missing stops the run and leaves the published task
in place.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.bundling.publish import canonical_json
from transcription_review_agent.review.automatic_localization import (
    run_automatic_localization,
)
from transcription_review_agent.review.controller import ReviewController
from transcription_review_agent.review.decision_integration import (
    HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
    legacy_closure_forbidden,
)
from transcription_review_agent.review.desktop_dispatch import (
    DesktopSender,
    DispatchRecord,
    DispatchTask,
    challenge_evidence_hashes,
    challenge_prompt_matches_attempt,
    dispatch_challenge_batch,
    dispatch_task,
    transport_request_id,
)
from transcription_review_agent.review.desktop_execution import (
    assess_review_dispatch,
    review_dispatch_blocked,
)
from transcription_review_agent.review.desktop_e2e import (
    accept_desktop_first_pass,
    load_registered_work_requests,
    register_desktop_first_pass,
)
from transcription_review_agent.review.desktop_file_queue import (
    load_desktop_file_queue,
    resolve_desktop_queue_root,
)
from transcription_review_agent.review.desktop_result_intake import (
    _assess,
    _place_exact,
)
from transcription_review_agent.review.errors import (
    ReviewError,
    ReviewIntegrityError,
    ReviewOutputRejected,
    ReviewPolicyError,
    ReviewUsageError,
)
from transcription_review_agent.review.human_verification_packet import (
    build_human_verification_packet,
    build_pending_agreement_packet,
    build_pending_review_packet,
)
from transcription_review_agent.review.models import ChallengeOutput, WorkRequest
from transcription_review_agent.review.runtime import (
    CONFIRMED_PROVIDER_REJECTION_REASONS,
    ChallengeRoundState,
    DocumentReviewState,
    ProviderRuntime,
    ProviderStatus,
    challenge_round_open,
)
from transcription_review_agent.review.paths import (
    archive_document_dir,
    document_root,
    output_filename,
    require_batch_id,
    stage_dir_name,
)
from transcription_review_agent.review.provider_output_contract import (
    template_placeholder_problem,
)

_PROVIDERS = ("gpt", "grok")


@dataclass(frozen=True, slots=True)
class DocumentRun:
    """One resume. ``blocker`` names the external action still required."""

    batch_id: str
    document_id: int
    stopped_at: str
    blocker: str | None
    operator_instruction: str | None
    execution_state: str
    finalized: bool
    ledger_sequence: int
    ledger_consistent: bool
    providers: dict[str, str]
    challenge_providers: dict[str, str]
    comparison_sha256: str | None
    disputes: tuple[dict[str, object], ...]
    challenge_reconciled: bool
    decisions: tuple[dict[str, object], ...]
    desktop_tasks: dict[str, str]
    packet_dir: str | None
    notes: dict[str, str]
    archive_transcription_used_as_reading: bool
    execution: tuple[dict[str, object], ...]
    dispatch: tuple[dict[str, object], ...] = ()


def advance_document(
    controller: ReviewController,
    *,
    batch_id: str,
    document_id: int,
    queue_root: Path | str,
    preservation_dir: Path,
    mount_root: Path | None = None,
    closure_mode: str | None = None,
    closure_reason: str | None = None,
    finalize: bool = False,
    packet_dir: Path | None = None,
    senders: Mapping[str, DesktopSender] | None = None,
    challenge_senders: Callable[[int], Mapping[str, DesktopSender]] | None = None,
) -> DocumentRun:
    """Accept, compare, publish, and collect using the ledger as it stands.

    A repeated call does not open another attempt and does not replace an
    accepted file. Challenge closure runs only when this call passes a closure
    mode and reason. Finalization runs only when ``finalize`` is set. Closure
    does not turn finalization on.

    ``senders`` maps ``gpt`` and ``grok`` to a desktop sender. With senders, a
    task whose output is still missing is sent once and its reply is installed
    only when it validates. Without senders nothing is sent and an operator
    supplies the files.

    ``challenge_senders`` is called with the round index after that round
    exists and before any challenge submission. When it is omitted, challenge
    dispatch uses ``senders``.
    """

    log: list[DispatchRecord] = []
    result = _advance_document(
        controller,
        batch_id=batch_id,
        document_id=document_id,
        queue_root=queue_root,
        preservation_dir=preservation_dir,
        mount_root=mount_root,
        closure_mode=closure_mode,
        closure_reason=closure_reason,
        finalize=finalize,
        packet_dir=packet_dir,
        senders=senders or {},
        challenge_senders=challenge_senders,
        log=log,
    )
    if not senders:
        return result
    return _with_dispatch(result, log, tuple(sorted(senders)))


def _advance_document(
    controller: ReviewController,
    *,
    batch_id: str,
    document_id: int,
    queue_root: Path | str,
    preservation_dir: Path,
    mount_root: Path | None,
    closure_mode: str | None,
    closure_reason: str | None,
    finalize: bool,
    packet_dir: Path | None,
    senders: Mapping[str, DesktopSender],
    challenge_senders: Callable[[int], Mapping[str, DesktopSender]] | None,
    log: list[DispatchRecord],
) -> DocumentRun:
    if (closure_mode is None) != (closure_reason is None):
        raise ReviewUsageError("closure requires both --closure-mode and --reason")
    status = _guarded_first_pass(
        controller,
        batch_id=batch_id,
        document_id=document_id,
        queue_root=queue_root,
        preservation_dir=preservation_dir,
        mount_root=mount_root,
    )
    if senders and not _first_pass_complete(status):
        if _dispatch_first_pass(
            controller,
            batch_id=batch_id,
            document_id=document_id,
            queue_root=queue_root,
            preservation_dir=preservation_dir,
            mount_root=mount_root,
            senders=senders,
            log=log,
        ):
            status = _guarded_first_pass(
                controller,
                batch_id=batch_id,
                document_id=document_id,
                queue_root=queue_root,
                preservation_dir=preservation_dir,
                mount_root=mount_root,
            )
    raw_before = _queue_result_hashes(
        queue_root, batch_id, document_id, mount_root, "first_pass"
    )
    if not _first_pass_complete(status):
        return _finish(
            controller,
            batch_id=batch_id,
            document_id=document_id,
            stopped_at="waiting_for_first_pass",
            blocker="desktop_first_pass",
            operator_instruction=_first_pass_instruction(
                queue_root, batch_id, document_id, mount_root
            ),
            notes={},
            disputes=(),
            decisions=(),
            desktop_tasks={},
            packet_dir=None,
            archive_used=False,
        )
    comparison = controller.compare(batch_id, document_id)
    disputes: tuple[dict[str, object], ...] = tuple(
        {
            "dispute_id": item.dispute_id,
            "category": item.category.value,
            "substantive": item.substantive,
            "gpt_text": item.gpt_text,
            "grok_text": item.grok_text,
        }
        for item in comparison.disputes
    )
    archive_used = _archive_transcription_leaked(
        controller, batch_id, document_id, comparison_text=canonical_json(comparison)
    )
    if archive_used:
        raise ReviewIntegrityError(
            "comparison includes the sealed archive transcription as a reading"
        )
    substantive = [item for item in comparison.disputes if item.substantive]
    if substantive:
        _publish_missing_challenge(controller, batch_id, document_id)
        tasks = _mirror_challenge(
            controller,
            batch_id=batch_id,
            document_id=document_id,
            queue_root=queue_root,
            preservation_dir=preservation_dir,
            mount_root=mount_root,
        )
        if senders:
            _dispatch_challenge(
                controller,
                batch_id=batch_id,
                document_id=document_id,
                queue_root=queue_root,
                preservation_dir=preservation_dir,
                mount_root=mount_root,
                senders=senders,
                challenge_senders=challenge_senders,
                log=log,
            )
        notes = _intake_challenge(
            controller,
            batch_id=batch_id,
            document_id=document_id,
            queue_root=queue_root,
            preservation_dir=preservation_dir,
            mount_root=mount_root,
        )
        _require_same_hashes(
            raw_before,
            _queue_result_hashes(
                queue_root, batch_id, document_id, mount_root, "first_pass"
            ),
        )
        if _archive_transcription_leaked(controller, batch_id, document_id):
            raise ReviewIntegrityError(
                "challenge task includes the sealed archive transcription"
            )
    else:
        tasks = {}
        notes = {}
    _state, document = controller._require_document(batch_id, document_id)
    decisions: tuple[dict[str, object], ...] = tuple(
        {
            "dispute_id": item.dispute_id,
            "decision": item.decision,
            "agreed": item.agreed,
            "result_class": item.result_class,
            "gpt_decision": item.gpt_decision,
            "grok_decision": item.grok_decision,
            "remaining_uncertainty": item.remaining_uncertainty,
        }
        for item in document.reconciled_decisions
    )
    challenge = document.challenge_rounds[-1] if document.challenge_rounds else None
    waiting = challenge is not None and any(
        item.status is ProviderStatus.AWAITING_MANUAL_DISPATCH
        for item in challenge.providers
    )
    if waiting or (substantive and challenge is None):
        return _finish(
            controller,
            batch_id=batch_id,
            document_id=document_id,
            stopped_at="waiting_for_challenge",
            blocker="desktop_challenge",
            operator_instruction=_challenge_instruction(tasks),
            notes=notes,
            disputes=disputes,
            decisions=decisions,
            desktop_tasks=tasks,
            packet_dir=None,
            archive_used=False,
        )
    if (
        challenge is not None
        and not challenge.reconciled
        and _challenge_needs_provider_resolution(challenge)
    ):
        return _finish(
            controller,
            batch_id=batch_id,
            document_id=document_id,
            stopped_at="challenge_not_reconciled",
            blocker="challenge_result_not_acceptable",
            operator_instruction=None,
            notes=notes,
            disputes=disputes,
            decisions=decisions,
            desktop_tasks=tasks,
            packet_dir=None,
            archive_used=False,
        )
    gpt_sender = senders.get("gpt")
    human_review_ready = (
        challenge is None
        or challenge.reconciled
        or not (_challenge_needs_provider_resolution(challenge))
    )
    if gpt_sender is not None and challenge is not None and human_review_ready:
        try:
            located = run_automatic_localization(
                reviews_dir=controller.reviews_dir,
                batch_id=batch_id,
                document_id=document_id,
                preservation_dir=preservation_dir,
                sender=gpt_sender,
                mount_root=mount_root,
                archive_text=_archive_text(controller, batch_id, document_id),
            )
        except ReviewError as exc:
            if challenge.reconciled:
                raise
            notes = {
                **notes,
                "localization_state": "unavailable",
                "localization_error": str(exc),
            }
        else:
            log.extend(located.records)
            notes = {**notes, **located.notes}
            if located.halted:
                closure_mode = None
                closure_reason = None
                finalize = False
    if closure_mode is not None and closure_reason is not None:
        if not substantive:
            raise ReviewPolicyError("there is no substantive dispute to close")
        if document.challenge_closure is None:
            # Operator closure in this workflow is human-integrated. Closure
            # does not request finalization; that flag is a separate argument.
            controller.close_challenge(
                batch_id,
                document_id,
                mode=closure_mode,
                reason=closure_reason,
                integrate_human_decisions=True,
                authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
            )
    status = controller.status(batch_id, document_id)
    if not status.finalized and finalize:
        if status.challenge_closure is None and substantive:
            raise ReviewPolicyError(
                "finalization of substantive disputes needs an explicit challenge closure"
            )
        _fresh_state, fresh_document = controller._require_document(
            batch_id, document_id
        )
        # ``finalize=True`` is the operator's own request. The authorization
        # constant is supplied here, at that entry point, and nowhere else.
        if legacy_closure_forbidden(
            controller.reviews_dir, batch_id, document_id, fresh_document
        ):
            controller.finalize(
                batch_id,
                document_id,
                integrate_human_decisions=True,
                authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
            )
        else:
            controller.finalize(batch_id, document_id)
        status = controller.status(batch_id, document_id)
    written = None
    packet_blocker = None
    if status.finalized and packet_dir is not None:
        try:
            build_human_verification_packet(
                [controller.reviews_dir],
                output_dir=packet_dir,
                batches_dir=controller.batches_dir,
                document_ids=(document_id,),
            )
        except ReviewUsageError as exc:
            if "phase-1 queue is empty" not in str(exc):
                raise
            notes = {**notes, "packet": str(exc)}
            packet_blocker = "human_packet_empty"
        else:
            written = str(packet_dir)
    if not status.finalized:
        blocker = "human_challenge_closure" if substantive else "human_finalize"
        pending = None
        if packet_dir is not None and challenge is not None and challenge.reconciled:
            build_pending_review_packet(
                controller,
                batch_id=batch_id,
                document_id=document_id,
                output_dir=packet_dir,
            )
            pending = str(packet_dir)
        elif packet_dir is not None and challenge is None and not substantive:
            build_pending_agreement_packet(
                controller,
                batch_id=batch_id,
                document_id=document_id,
                output_dir=packet_dir,
            )
            pending = str(packet_dir)
        return _finish(
            controller,
            batch_id=batch_id,
            document_id=document_id,
            stopped_at="waiting_for_human",
            blocker=blocker,
            operator_instruction=_human_instruction(
                substantive=bool(substantive),
                challenge_reconciled=bool(challenge and challenge.reconciled),
            ),
            notes=notes,
            disputes=disputes,
            decisions=decisions,
            desktop_tasks=tasks,
            packet_dir=pending,
            archive_used=False,
        )
    if written is None:
        return _finish(
            controller,
            batch_id=batch_id,
            document_id=document_id,
            stopped_at="finalized",
            blocker=packet_blocker
            if packet_blocker is not None
            else ("packet_dir_required" if packet_dir is None else None),
            operator_instruction=None,
            notes=notes,
            disputes=disputes,
            decisions=decisions,
            desktop_tasks=tasks,
            packet_dir=None,
            archive_used=False,
        )
    return _finish(
        controller,
        batch_id=batch_id,
        document_id=document_id,
        stopped_at="human_packet_written",
        blocker=None,
        operator_instruction=None,
        notes=notes,
        disputes=disputes,
        decisions=decisions,
        desktop_tasks=tasks,
        packet_dir=written,
        archive_used=False,
    )


def run_payload(result: DocumentRun) -> dict[str, object]:
    """JSON-ready view of one resume. It does not add a ledger event."""

    return {
        "archive_transcription_used_as_reading": (
            result.archive_transcription_used_as_reading
        ),
        "batch_id": result.batch_id,
        "blocker": result.blocker,
        "challenge_providers": result.challenge_providers,
        "challenge_reconciled": result.challenge_reconciled,
        "comparison_sha256": result.comparison_sha256,
        "decisions": list(result.decisions),
        "desktop_tasks": result.desktop_tasks,
        "dispatch": list(result.dispatch),
        "disputes": list(result.disputes),
        "document_id": result.document_id,
        "execution": list(result.execution),
        "execution_state": result.execution_state,
        "finalized": result.finalized,
        "ledger_consistent": result.ledger_consistent,
        "ledger_sequence": result.ledger_sequence,
        "notes": result.notes,
        "operator_instruction": result.operator_instruction,
        "packet_dir": result.packet_dir,
        "providers": result.providers,
        "stopped_at": result.stopped_at,
    }


def _ensure_first_pass(
    controller: ReviewController,
    *,
    batch_id: str,
    document_id: int,
    queue_root: Path | str,
    preservation_dir: Path,
    mount_root: Path | None,
):
    status = (
        controller.status(batch_id, document_id)
        if _opened(controller, batch_id, document_id)
        else None
    )
    if status is None or any(
        status.providers[provider] == "NOT_STARTED" for provider in _PROVIDERS
    ):
        register_desktop_first_pass(
            controller,
            batch_id=batch_id,
            document_id=document_id,
            queue_root=queue_root,
            mount_root=mount_root,
        )
    accept_desktop_first_pass(
        controller,
        batch_id=batch_id,
        document_id=document_id,
        queue_root=queue_root,
        preservation_dir=preservation_dir,
        mount_root=mount_root,
    )
    return controller.status(batch_id, document_id)


def _guarded_first_pass(
    controller: ReviewController,
    *,
    batch_id: str,
    document_id: int,
    queue_root: Path | str,
    preservation_dir: Path,
    mount_root: Path | None,
):
    """Register and accept, and fail if intake changed a file already present."""

    raw_before = _queue_result_hashes(
        queue_root, batch_id, document_id, mount_root, "first_pass"
    )
    status = _ensure_first_pass(
        controller,
        batch_id=batch_id,
        document_id=document_id,
        queue_root=queue_root,
        preservation_dir=preservation_dir,
        mount_root=mount_root,
    )
    _require_same_hashes(
        raw_before,
        _queue_result_hashes(
            queue_root, batch_id, document_id, mount_root, "first_pass"
        ),
    )
    return status


def _first_pass_complete(status) -> bool:
    return all(status.providers.get(provider) == "SUCCEEDED" for provider in _PROVIDERS)


def _first_pass_problem(raw: bytes, request: WorkRequest) -> str | None:
    return _assess(raw, request)[2]


def _packet_location(
    queue_root: Path | str,
    batch_id: str,
    document_id: int,
    provider: str,
    mount_root: Path | None,
) -> tuple[Path, str]:
    """A Windows-visible folder for one provider's long chat packet.

    It sits beside the document folders, never inside a provider task.
    """

    location = resolve_desktop_queue_root(queue_root, mount_root=mount_root)
    safe_batch = require_batch_id(batch_id)
    name = f"document_{document_id}_dispatch_packets"
    return (
        location.local_path / safe_batch / name / provider,
        f"{location.windows_path}\\{safe_batch}\\{name}\\{provider}",
    )


def _archive_text(controller: ReviewController, batch_id: str, document_id: int) -> str:
    path = (
        controller.batches_dir
        / require_batch_id(batch_id)
        / "documents"
        / str(document_id)
        / "transcription"
        / "transcription.txt"
    )
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def _dispatch_first_pass(
    controller: ReviewController,
    *,
    batch_id: str,
    document_id: int,
    queue_root: Path | str,
    preservation_dir: Path,
    mount_root: Path | None,
    senders: Mapping[str, DesktopSender],
    log: list[DispatchRecord],
) -> bool:
    """Send each waiting first-pass task once. True when a reply was installed."""

    requests = load_registered_work_requests(controller, batch_id, document_id)
    queue = load_desktop_file_queue(
        queue_root,
        archive_document_dir(controller.batches_dir, batch_id, document_id),
        requests,
        reviews_dir=controller.reviews_dir,
        mount_root=mount_root,
    )
    status = controller.status(batch_id, document_id)
    archive = _archive_text(controller, batch_id, document_id)
    tasks = {"gpt": queue.gpt, "grok": queue.grok}
    installed = False
    for request in requests:
        provider = request.provider
        sender = senders.get(provider)
        queue_task = tasks[provider]
        if (
            sender is None
            or status.providers[provider] != "AWAITING_MANUAL_DISPATCH"
            or queue_task.result_present
        ):
            continue
        if any(item.outcome in _STOPPING for item in log):
            break
        other = tasks["grok" if provider == "gpt" else "gpt"]
        packet_dir, windows_packet = _packet_location(
            queue_root, batch_id, document_id, provider, mount_root
        )
        record = dispatch_task(
            sender,
            DispatchTask(
                request=request,
                task_dir=queue_task.directory,
                windows_task_dir=queue_task.windows_directory,
                output_path=queue_task.result_path,
                packet_dir=packet_dir,
                windows_packet_dir=windows_packet,
                evidence_sha256=(queue_task.sha256,),
                forbidden_texts=(
                    str(other.directory),
                    other.windows_directory,
                    archive,
                ),
            ),
            preservation_dir=preservation_dir,
            validate=_first_pass_problem,
        )
        log.append(record)
        installed = installed or record.outcome == "installed"
    return installed


def _dispatch_challenge(
    controller: ReviewController,
    *,
    batch_id: str,
    document_id: int,
    queue_root: Path | str,
    preservation_dir: Path,
    mount_root: Path | None,
    senders: Mapping[str, DesktopSender],
    challenge_senders: Callable[[int], Mapping[str, DesktopSender]] | None,
    log: list[DispatchRecord],
) -> None:
    """Prepare every waiting challenge send, then submit in provider order."""

    _state, document = controller._require_document(batch_id, document_id)
    if (
        not document.challenge_rounds
        or document.challenge_closure is not None
        or document.finalized
    ):
        return
    challenge = document.challenge_rounds[-1]
    round_dir, windows_round = _challenge_location(
        queue_root, batch_id, document_id, challenge.round_index, mount_root
    )
    archive = _archive_text(controller, batch_id, document_id)
    waiting = [
        provider
        for provider in _PROVIDERS
        if (
            next(
                item for item in challenge.providers if item.provider == provider
            ).status
            is ProviderStatus.AWAITING_MANUAL_DISPATCH
            and not (
                round_dir / provider / "output" / output_filename("challenge", provider)
            ).is_file()
        )
    ]
    # Own conversations are resolved only when a challenge send is still due,
    # and before any of those sends is prepared.
    if waiting and challenge_senders is not None:
        senders = challenge_senders(challenge.round_index)
    pending: list[tuple[DesktopSender, DispatchTask]] = []
    for provider in _PROVIDERS:
        runtime = next(
            item for item in challenge.providers if item.provider == provider
        )
        sender = senders.get(provider)
        task_dir = round_dir / provider
        output = task_dir / "output" / output_filename("challenge", provider)
        if (
            sender is None
            or runtime.status is not ProviderStatus.AWAITING_MANUAL_DISPATCH
            or output.is_file()
        ):
            continue
        if any(item.outcome in _STOPPING for item in log):
            break
        request = WorkRequest.model_validate_json(
            (task_dir / "work_request.json").read_bytes()
        )
        if (
            request.provider != provider
            or request.stage != "challenge"
            or request.round_index != challenge.round_index
        ):
            raise ReviewIntegrityError(
                "mirrored challenge task does not match the ledger round"
            )
        other = "grok" if provider == "gpt" else "gpt"
        packet_dir, windows_packet = _packet_location(
            queue_root, batch_id, document_id, provider, mount_root
        )
        pending.append(
            (
                sender,
                DispatchTask(
                    request=request,
                    task_dir=task_dir,
                    windows_task_dir=f"{windows_round}\\{provider}",
                    output_path=output,
                    packet_dir=packet_dir,
                    windows_packet_dir=windows_packet,
                    evidence_sha256=challenge_evidence_hashes(task_dir),
                    forbidden_texts=(
                        str(round_dir / other),
                        f"{windows_round}\\{other}",
                        archive,
                    ),
                ),
            )
        )
    records = dispatch_challenge_batch(
        pending,
        preservation_dir=preservation_dir,
        validate=_challenge_problem,
    )
    log.extend(records)
    _settle_challenge_dispatch(
        controller,
        batch_id=batch_id,
        document_id=document_id,
        records=records,
    )


_STOPPING = (
    "blocked",
    "integrity_blocked",
    "quarantined",
    "operator_stopped",
)
_DISPATCH_BLOCKERS = (
    "integrity_blocked",
    "blocked",
    "provider_rejected",
    "uncertain",
    "not_sent",
    "invalid_reply",
    "quarantined",
    "operator_stopped",
)


def _settle_challenge_dispatch(
    controller: ReviewController,
    *,
    batch_id: str,
    document_id: int,
    records: list[DispatchRecord],
) -> None:
    """Record terminal challenge outcomes. Uncertain submissions stay open.

    Invalid output uses the existing rejection path and is not installed.
    A confirmed provider rejection is not a timeout and is not an operator
    termination. Neither outcome sends again or opens another attempt.
    """

    for record in records:
        if record.stage != "challenge":
            continue
        if record.outcome == "invalid_reply":
            _reject_invalid_challenge_output(
                controller,
                batch_id=batch_id,
                document_id=document_id,
                record=record,
            )
        elif record.outcome == "provider_rejected":
            _record_confirmed_challenge_rejection(
                controller,
                batch_id=batch_id,
                document_id=document_id,
                record=record,
            )


def _reject_invalid_challenge_output(
    controller: ReviewController,
    *,
    batch_id: str,
    document_id: int,
    record: DispatchRecord,
) -> None:
    if record.raw_path is None:
        raise ReviewIntegrityError("invalid challenge output has no preserved reply")
    raw_path = Path(record.raw_path)
    if raw_path.is_symlink() or not raw_path.is_file():
        raise ReviewIntegrityError("invalid challenge output has no preserved reply")
    raw = raw_path.read_bytes()
    _state, document = controller._require_document(batch_id, document_id)
    if not document.challenge_rounds:
        raise ReviewIntegrityError("invalid challenge output has no challenge round")
    challenge = document.challenge_rounds[-1]
    runtime = next(
        item for item in challenge.providers if item.provider == record.provider
    )
    if runtime.status is not ProviderStatus.AWAITING_MANUAL_DISPATCH:
        return
    relative = runtime.output_relative_path
    if relative is None:
        raise ReviewIntegrityError("invalid challenge output has no review path")
    review_path = (
        document_root(controller.reviews_dir, batch_id, document_id) / relative
    )
    _place_exact(review_path, raw)
    try:
        controller.accept(
            batch_id,
            document_id,
            record.provider,
            stage="challenge",
            round_index=challenge.round_index,
        )
    except ReviewOutputRejected:
        return
    raise ReviewIntegrityError("invalid challenge output was accepted")


def _record_confirmed_challenge_rejection(
    controller: ReviewController,
    *,
    batch_id: str,
    document_id: int,
    record: DispatchRecord,
) -> None:
    reason = record.reason or ""
    if reason not in CONFIRMED_PROVIDER_REJECTION_REASONS:
        raise ReviewIntegrityError(
            "provider rejection record is not a confirmed rejection"
        )
    _state, document = controller._require_document(batch_id, document_id)
    if not document.challenge_rounds:
        raise ReviewIntegrityError("provider rejection has no challenge round")
    runtime = next(
        item
        for item in document.challenge_rounds[-1].providers
        if item.provider == record.provider
    )
    if runtime.status is not ProviderStatus.AWAITING_MANUAL_DISPATCH:
        return
    controller.record_failure(
        batch_id,
        document_id,
        record.provider,
        kind="provider_rejected",
        stage="challenge",
        detail=reason,
    )


def _with_dispatch(
    result: DocumentRun,
    log: list[DispatchRecord],
    providers: tuple[str, ...],
) -> DocumentRun:
    """Attach the send log and name a stalled send instead of a manual paste."""

    stage = {
        "waiting_for_first_pass": "first_pass",
        "waiting_for_challenge": "challenge",
    }.get(result.stopped_at)
    execution = (
        ()
        if stage is None
        else tuple(
            assess_review_dispatch(provider, stage, automatic=True).to_dict()
            for provider in providers
        )
    )
    changes: dict[str, object] = {
        "dispatch": tuple(item.to_dict() for item in log),
        "execution": execution,
    }
    stalled = [
        item
        for outcome in _DISPATCH_BLOCKERS
        for item in log
        if item.outcome == outcome
    ]
    if stage is not None and stalled:
        first = stalled[0]
        changes["blocker"] = f"dispatch_{first.outcome}"
        changes["notes"] = {
            **result.notes,
            **{item.provider: item.reason or item.outcome for item in stalled},
        }
        if (first.reason or "").startswith("desktop_containment_unavailable"):
            changes["operator_instruction"] = (
                f"{first.provider} {first.stage} send {first.request_id} was "
                "not sent. Enforceable graphical containment is missing. No "
                "retry and no GUI fallback will run. Closing other applications "
                "does not authorize another attempt."
            )
        elif first.stage == "challenge" and first.outcome == "provider_rejected":
            changes["operator_instruction"] = (
                f"{first.provider} challenge send {first.request_id} ended as "
                f"a confirmed provider rejection ({first.reason}). The reply "
                "was not accepted and the attempt was not sent again. This is "
                "not a timeout and it does not open another attempt."
            )
        elif first.reason == "attempt_preserved_without_reply":
            changes["operator_instruction"] = (
                f"{first.provider} challenge send {first.request_id} was already "
                "submitted and has no preserved reply. It was not sent again. "
                "The submission stays uncertain. Ending it requires an explicit "
                "operator termination and does not record a provider rejection."
            )
        elif first.stage == "challenge" and first.outcome == "invalid_reply":
            changes["operator_instruction"] = (
                f"{first.provider} challenge send {first.request_id} ended as "
                "invalid_reply. The preserved reply was not accepted and was "
                "recorded as invalid output. It was not sent again."
            )
        else:
            changes["operator_instruction"] = (
                f"{first.provider} {first.stage} send {first.request_id} ended "
                f"as {first.outcome}. It was not sent again and is not resent "
                "automatically. Inspect the desktop thread, then decide whether "
                "an operator-approved new attempt is needed."
            )
    return replace(result, **changes)  # type: ignore[arg-type]


def _opened(controller: ReviewController, batch_id: str, document_id: int) -> bool:
    try:
        controller.status(batch_id, document_id)
    except ReviewPolicyError:
        return False
    return True


def _publish_missing_challenge(
    controller: ReviewController, batch_id: str, document_id: int
) -> None:
    for provider in _PROVIDERS:
        _state, document = controller._require_document(batch_id, document_id)
        if document.challenge_closure is not None or document.finalized:
            return
        runtime = _challenge_runtime(document, provider)
        if runtime is None or runtime.status is ProviderStatus.NOT_STARTED:
            controller.publish(batch_id, document_id, provider, stage="challenge")


def _challenge_runtime(
    document: DocumentReviewState, provider: str
) -> ProviderRuntime | None:
    if not document.challenge_rounds:
        return None
    challenge = document.challenge_rounds[-1]
    return next(item for item in challenge.providers if item.provider == provider)


def _mirror_challenge(
    controller: ReviewController,
    *,
    batch_id: str,
    document_id: int,
    queue_root: Path | str,
    preservation_dir: Path,
    mount_root: Path | None,
) -> dict[str, str]:
    _state, document = controller._require_document(batch_id, document_id)
    if not document.challenge_rounds:
        return {}
    round_index = document.challenge_rounds[-1].round_index
    round_dir, windows_round = _challenge_location(
        queue_root,
        batch_id,
        document_id,
        round_index,
        mount_root,
    )
    round_dir.mkdir(parents=True, exist_ok=True)
    doc_root = document_root(controller.reviews_dir, batch_id, document_id)
    tasks: dict[str, str] = {}
    index_tasks: dict[str, str] = {}
    for provider in _PROVIDERS:
        source = (
            doc_root / stage_dir_name("challenge", round_index) / "tasks" / provider
        )
        if not source.is_dir():
            raise ReviewPolicyError(f"{provider} challenge task has not been published")
        target = round_dir / provider
        _copy_exact_tree(source, target)
        windows_task = f"{windows_round}\\{provider}"
        filename = output_filename("challenge", provider)
        windows_output = f"{windows_task}\\output\\{filename}"
        _place_challenge_prompt(
            target,
            provider,
            windows_task,
            windows_output,
            preservation_dir=preservation_dir,
            round_index=round_index,
        )
        (target / "output").mkdir(parents=True, exist_ok=True)
        tasks[f"{provider}_task"] = windows_task
        tasks[f"{provider}_output"] = windows_output
        index_tasks[provider] = windows_output
    payload = (
        json.dumps(
            {
                "batch_id": batch_id,
                "document_id": document_id,
                "gpt_output_file": index_tasks["gpt"],
                "grok_output_file": index_tasks["grok"],
                "round_index": round_index,
                "schema_version": "desktop-challenge-queue-v1",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    _place_exact(round_dir / "challenge_queue.json", payload)
    return tasks


def _challenge_location(
    queue_root: Path | str,
    batch_id: str,
    document_id: int,
    round_index: int,
    mount_root: Path | None,
) -> tuple[Path, str]:
    """Challenge folders sit beside the first-pass document, not inside it.

    The first-pass queue rejects any extra name in its document directory.
    """

    location = resolve_desktop_queue_root(queue_root, mount_root=mount_root)
    safe_batch = require_batch_id(batch_id)
    name = f"document_{document_id}_challenge_round_{round_index:02d}"
    return (
        location.local_path / safe_batch / name,
        f"{location.windows_path}\\{safe_batch}\\{name}",
    )


_V2_DECISION_PARAGRAPH: Final = (
    "Do not change a reading only to force agreement. A plausible preference "
    "is not sufficient visual support. Use TENTATIVE_SUPPORT when the image "
    "favors a reading but does not sufficiently distinguish it. If no "
    "meaningful preference is justified, return UNRESOLVED.\n"
)
_EARLIER_DECISION_PARAGRAPH: Final = (
    "Do not change a reading only to force agreement. If the image does not "
    "support a candidate, return UNRESOLVED.\n"
)


def _provider_prompt(
    provider: str,
    windows_task: str,
    windows_output: str,
    *,
    contract: str | None = None,
) -> str:
    """Desktop queue prompt for one provider.

    The decision paragraph follows the task contract. ``EVIDENCE_BOUND_V2``
    is the only contract that names ``TENTATIVE_SUPPORT``. V1 and legacy
    rounds keep the earlier abstention sentence. GPT and Grok share that
    paragraph; only the application sentence differs.
    """

    if provider == "gpt":
        # Wording only. send_message_to_thread cannot disable Computer Use.
        app = (
            "Read the sealed files at the absolute paths below with the Codex "
            "thread's own file tools. The page and crop images are the evidence. "
            "Do not launch or control any other application."
        )
    else:
        app = (
            "Use Grok Bot Desktop. Do not select a working directory. "
            "Keep Ask every time. Use only the absolute paths below."
        )
    decision = (
        _V2_DECISION_PARAGRAPH
        if contract == "EVIDENCE_BOUND_V2"
        else _EARLIER_DECISION_PARAGRAPH
    )
    return (
        f"{app}\n"
        "This is a visual challenge of anonymous candidate readings already listed "
        "in input\\disputes.json. It is not a new transcription of the whole page.\n"
        "Do not use an archive transcription, a website transcription, or the other "
        "provider's files. A completed first pass is not the correct reading.\n"
        f"{decision}"
        f"Read {windows_task}\\instructions_{provider}.txt, "
        f"{windows_task}\\work_request.json, {windows_task}\\input\\disputes.json, "
        f"and the page and crop files under {windows_task}\\input.\n"
        "Write one JSON file and no other path:\n"
        f"{windows_output}\n"
        "If challenge_queue.json is missing from the parent directory, stop and "
        "write nothing. Do not open the other provider directory.\n"
    )


def _place_challenge_prompt(
    target: Path,
    provider: str,
    windows_task: str,
    windows_output: str,
    *,
    preservation_dir: Path,
    round_index: int,
) -> None:
    """Write the current prompt, or keep one already bound to its dispatch.

    The queue prompt is not part of the review task bundle. After a send, the
    attempt record is the copy that binds the exact prompt bytes: Codex hashes
    the message that contains them. A differing file is kept only when that
    hash matches. `_place_exact` still rejects every other change.
    """

    current = _provider_prompt(
        provider,
        windows_task,
        windows_output,
        contract=_published_challenge_contract(target),
    ).encode("utf-8")
    path = target / "prompt.txt"
    existing = _regular_file_bytes(path)
    if existing == current:
        _place_exact(path, current)
        return
    attempt = _attempt_payload(
        _attempt_path(preservation_dir, target, provider, round_index)
    )
    if existing is None:
        if attempt is not None and not path.exists():
            raise ReviewIntegrityError(
                "dispatched challenge prompt is missing and cannot be regenerated"
            )
        _place_exact(path, current)
        return
    if attempt is not None and _prompt_bytes_match_attempt(
        existing, target, windows_task, attempt
    ):
        return
    _place_exact(path, current)


def _published_challenge_contract(task_dir: Path) -> str | None:
    """The contract named by the copied challenge input, or ``None`` if legacy.

    A missing or unreadable file fails closed. The prompt must not assume
    ``EVIDENCE_BOUND_V2`` when the task contract is unknown.
    """

    path = task_dir / "input" / "disputes.json"
    if not path.is_file():
        raise ReviewIntegrityError("mirrored challenge task has no disputes")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReviewIntegrityError(
            "mirrored challenge disputes are not readable"
        ) from exc
    if not isinstance(payload, dict):
        raise ReviewIntegrityError("mirrored challenge disputes are not an object")
    contract = payload.get("challenge_contract")
    if contract is None:
        return None
    if contract not in {"EVIDENCE_BOUND_V1", "EVIDENCE_BOUND_V2"}:
        raise ReviewIntegrityError("mirrored challenge contract is not recognized")
    return contract


def _prompt_bytes_match_attempt(
    existing: bytes,
    target: Path,
    windows_task: str,
    attempt: dict[str, object],
) -> bool:
    try:
        prompt = existing.decode("utf-8")
        request = WorkRequest.model_validate_json(
            (target / "work_request.json").read_bytes()
        )
    except (UnicodeError, OSError, ValidationError):
        return False
    return challenge_prompt_matches_attempt(prompt, request, windows_task, attempt)


def _attempt_path(
    preservation_dir: Path, target: Path, provider: str, round_index: int
) -> Path:
    try:
        request = WorkRequest.model_validate_json(
            (target / "work_request.json").read_bytes()
        )
    except (OSError, ValidationError, UnicodeError) as exc:
        raise ReviewIntegrityError(
            "mirrored challenge task has no work request"
        ) from exc
    if request.provider != provider or request.round_index != round_index:
        raise ReviewIntegrityError("mirrored challenge task does not match its round")
    return (
        preservation_dir
        / "dispatch"
        / stage_dir_name("challenge", round_index)
        / provider
        / f"{transport_request_id(request.task_id)}.attempt.json"
    )


def _attempt_payload(path: Path) -> dict[str, object] | None:
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file():
        raise ReviewIntegrityError("dispatch attempt record is not a regular file")
    try:
        loaded = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise ReviewIntegrityError(
            "dispatch attempt record is not readable JSON"
        ) from exc
    if not isinstance(loaded, dict):
        raise ReviewIntegrityError("dispatch attempt record is not an object")
    return loaded


def _regular_file_bytes(path: Path) -> bytes | None:
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file():
        return None
    return path.read_bytes()


def _intake_challenge(
    controller: ReviewController,
    *,
    batch_id: str,
    document_id: int,
    queue_root: Path | str,
    preservation_dir: Path,
    mount_root: Path | None,
) -> dict[str, str]:
    _state, document = controller._require_document(batch_id, document_id)
    if not document.challenge_rounds:
        return {}
    challenge = document.challenge_rounds[-1]
    round_dir, _windows = _challenge_location(
        queue_root,
        batch_id,
        document_id,
        challenge.round_index,
        mount_root,
    )
    doc_root = document_root(controller.reviews_dir, batch_id, document_id)
    notes: dict[str, str] = {}
    for provider in _PROVIDERS:
        runtime = next(
            item for item in challenge.providers if item.provider == provider
        )
        filename = output_filename("challenge", provider)
        desktop = round_dir / provider / "output" / filename
        relative = runtime.output_relative_path or (
            f"{stage_dir_name('challenge', challenge.round_index)}/output/{filename}"
        )
        review_path = doc_root / relative
        if runtime.status is ProviderStatus.SUCCEEDED:
            if desktop.is_file() and desktop.read_bytes() != review_path.read_bytes():
                raise ReviewIntegrityError(
                    f"{provider} desktop challenge file differs from the accepted result"
                )
            controller.accept(
                batch_id,
                document_id,
                provider,
                stage="challenge",
                round_index=challenge.round_index,
            )
            continue
        if runtime.status is not ProviderStatus.AWAITING_MANUAL_DISPATCH:
            notes[provider] = f"{provider} is {runtime.status.value}"
            continue
        if not desktop.is_file():
            notes[provider] = "challenge output is missing"
            continue
        raw = desktop.read_bytes()
        preserved = (
            preservation_dir
            / f"challenge_round_{challenge.round_index:02d}"
            / provider
            / filename
        )
        _place_exact(preserved, raw)
        request = WorkRequest.model_validate_json(
            (round_dir / provider / "work_request.json").read_bytes()
        )
        problem = _challenge_problem(raw, request)
        if problem is not None:
            notes[provider] = problem
            continue
        _place_exact(review_path, raw)
        try:
            controller.accept(
                batch_id,
                document_id,
                provider,
                stage="challenge",
                round_index=challenge.round_index,
            )
        except ReviewOutputRejected as exc:
            notes[provider] = str(exc)
    return notes


def _challenge_problem(raw: bytes, request: WorkRequest) -> str | None:
    try:
        model = ChallengeOutput.model_validate(json.loads(raw))
    except (json.JSONDecodeError, ValidationError):
        return "challenge output does not match the schema"
    if (
        model.provider != request.provider
        or model.provider_interface != request.provider_interface
        or model.task_id != request.task_id
        or model.job_id != request.job_id
        or model.batch_id != request.batch_id
        or model.document_id != request.document_id
        or model.attempt != request.attempt
        or model.source_bundle_sha256 != request.source_bundle_sha256
        or model.stage != "challenge"
        or model.round_index != request.round_index
    ):
        return "challenge output does not match the published task"
    return template_placeholder_problem(model.model_dump(mode="json"))


def _copy_exact_tree(source: Path, target: Path) -> None:
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ReviewIntegrityError("refusing to copy a challenge task symlink")
        relative = path.relative_to(source)
        destination = target / relative
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        _place_exact(destination, path.read_bytes())


def _queue_result_hashes(
    queue_root: Path | str,
    batch_id: str,
    document_id: int,
    mount_root: Path | None,
    stage: str,
) -> dict[str, str]:
    if stage != "first_pass":
        return {}
    location = resolve_desktop_queue_root(queue_root, mount_root=mount_root)
    document = (
        location.local_path / require_batch_id(batch_id) / f"document_{document_id}"
    )
    found: dict[str, str] = {}
    for provider in _PROVIDERS:
        path = document / provider / "output" / output_filename("first_pass", provider)
        if path.is_file():
            found[provider] = sha256_bytes(path.read_bytes())
    return found


def _require_same_hashes(before: dict[str, str], after: dict[str, str]) -> None:
    if before != after:
        raise ReviewIntegrityError(
            "desktop first-pass result bytes changed during resume"
        )


def _archive_transcription_leaked(
    controller: ReviewController,
    batch_id: str,
    document_id: int,
    *,
    comparison_text: str | None = None,
) -> bool:
    path = (
        controller.batches_dir
        / require_batch_id(batch_id)
        / "documents"
        / str(document_id)
        / "transcription"
        / "transcription.txt"
    )
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return False
    blob = comparison_text or ""
    doc_root = document_root(controller.reviews_dir, batch_id, document_id)
    comparison = doc_root / "comparison" / "comparison.json"
    if comparison.is_file():
        blob += comparison.read_text(encoding="utf-8")
    _state, document = controller._require_document(batch_id, document_id)
    for challenge in document.challenge_rounds:
        task_root = (
            doc_root / stage_dir_name("challenge", challenge.round_index) / "tasks"
        )
        for file in task_root.rglob("*"):
            if file.suffix.lower() not in {".json", ".txt", ".md"}:
                continue
            if file.is_file() and not file.is_symlink():
                blob += file.read_text(encoding="utf-8", errors="replace")
    return text in blob


def _first_pass_instruction(
    queue_root: Path | str,
    batch_id: str,
    document_id: int,
    mount_root: Path | None,
) -> str:
    location = resolve_desktop_queue_root(queue_root, mount_root=mount_root)
    root = (
        f"{location.windows_path}\\{require_batch_id(batch_id)}\\document_{document_id}"
    )
    return (
        "First-pass desktop results are still required. "
        f"Codex Desktop, transcription-prj, writes only {root}\\gpt\\output\\transcription_gpt.json. "
        "Grok Bot Desktop does not select a working directory and keeps Ask every time. "
        f"It writes only {root}\\grok\\output\\transcription_grok.json."
    )


def _challenge_instruction(tasks: dict[str, str]) -> str:
    gpt = tasks.get("gpt_output", "")
    grok = tasks.get("grok_output", "")
    return (
        "One challenge batch is ready. Do not edit the first-pass files. "
        "Codex Desktop, in the existing transcription-prj environment, reads the "
        f"gpt task directory and writes only {gpt}. "
        "Grok Bot Desktop does not select a working directory and keeps Ask every time. "
        f"It reads the grok task directory by absolute path and writes only {grok}. "
        "Each prompt.txt in that task states the same rule. "
        "Leave both challenge files for desktop-e2e advance to collect."
    )


def _challenge_needs_provider_resolution(challenge: ChallengeRoundState) -> bool:
    """An open dispatch, or two accepted results that are not reconciled yet.

    A failed, terminated, or partial round does not use this stop. Human review
    can continue, and the round is not treated as reconciled.
    """

    if challenge_round_open(challenge):
        return True
    return bool(challenge.providers) and all(
        item.status is ProviderStatus.SUCCEEDED for item in challenge.providers
    )


def _human_instruction(*, substantive: bool, challenge_reconciled: bool) -> str:
    if substantive and not challenge_reconciled:
        return (
            "Challenge evidence is not a reconciled result. "
            "Substantive disputes can be reviewed from the comparison alternatives "
            "in the human-review host. "
            "A failed, terminated, partial, or unselected Challenge stays in that state. "
            "Required cases need a human decision or an explicit abstention "
            "before human-integrated finalization. "
            "Close a failed round with PROVIDER_TERMINAL_FAILURE only after every "
            "open attempt has a truthful terminal outcome."
        )
    if substantive:
        return (
            "Both challenge results are accepted and reconciled. "
            "The run stops for an explicit challenge closure. "
            "Pass --packet-dir to write a pending human-review page. "
            "Pass --closure-mode and --reason to record closure. "
            "Pass --finalize as a separate explicit finalization. "
            "Closure does not finalize. "
            "A packet written after finalization is the completed verification packet. "
            "Neither step approves a reading."
        )
    return (
        "Comparison has no substantive dispute. "
        "Pass --finalize to publish the proposal through the existing mechanism. "
        "Pass --packet-dir when a completed review should become a verification packet."
    )


def _finish(
    controller: ReviewController,
    *,
    batch_id: str,
    document_id: int,
    stopped_at: str,
    blocker: str | None,
    operator_instruction: str | None,
    notes: dict[str, str],
    disputes: tuple[dict[str, object], ...],
    decisions: tuple[dict[str, object], ...],
    desktop_tasks: dict[str, str],
    packet_dir: str | None,
    archive_used: bool,
) -> DocumentRun:
    status = controller.status(batch_id, document_id)
    store = controller._store(batch_id)
    state = store.load()
    if state is None or state.applied_ledger_sequence != len(store.read_ledger()):
        raise ReviewIntegrityError("review ledger does not match its checkpoint")
    _state, document = controller._require_document(batch_id, document_id)
    challenge = document.challenge_rounds[-1] if document.challenge_rounds else None
    challenge_providers: dict[str, str] = {}
    if challenge is not None:
        challenge_providers = {
            item.provider: item.status.value for item in challenge.providers
        }
    return DocumentRun(
        batch_id=batch_id,
        document_id=document_id,
        stopped_at=stopped_at,
        blocker=blocker,
        operator_instruction=operator_instruction,
        execution_state=status.execution_state,
        finalized=status.finalized,
        ledger_sequence=status.ledger_sequence,
        ledger_consistent=True,
        providers=dict(status.providers),
        challenge_providers=challenge_providers,
        comparison_sha256=document.comparison_sha256,
        disputes=disputes,
        challenge_reconciled=bool(challenge and challenge.reconciled),
        decisions=decisions,
        desktop_tasks=desktop_tasks,
        packet_dir=packet_dir,
        notes=notes,
        archive_transcription_used_as_reading=archive_used,
        execution=_execution_report(stopped_at),
    )


def _execution_report(stopped_at: str) -> tuple[dict[str, object], ...]:
    stage = {
        "waiting_for_first_pass": "first_pass",
        "waiting_for_challenge": "challenge",
    }.get(stopped_at)
    if stage is None:
        return ()
    return tuple(item.to_dict() for item in review_dispatch_blocked(stage))
