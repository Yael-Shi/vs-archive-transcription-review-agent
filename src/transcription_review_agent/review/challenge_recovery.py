"""Operator recovery of one already finished Challenge reply.

Preparation validates and, when authorized, writes a recovery record. It does
not send, does not rewrite the dispatch attempt or the Codex timeout journal,
and does not accept the result into the controller. Intake is a separate call.

Codex recovery reads a completed turn from a rollout file. Grok recovery
accepts only the two-quote ``Charly`` escape. Neither path repairs arbitrary JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from pydantic import ValidationError

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.codex_desktop.client import CodexProtocolError
from transcription_review_agent.codex_desktop.journal import AttemptJournal
from transcription_review_agent.codex_desktop.models import CodexStatus
from transcription_review_agent.codex_desktop.rollout import extract_rollout_reply
from transcription_review_agent.review.adjudicate import (
    DisputeEvidenceScope,
    EvidenceBindingError,
    check_evidence_binding,
)
from transcription_review_agent.review.provider_output_contract import (
    evidence_assessment_contract_problem,
)
from transcription_review_agent.review.runtime import is_evidence_bound_contract
from transcription_review_agent.review.controller import (
    AnonymousChallengeFile,
    ReviewController,
)
from transcription_review_agent.review.desktop_dispatch import transport_request_id
from transcription_review_agent.review.desktop_result_intake import _place_exact
from transcription_review_agent.review.document_run import _challenge_problem
from transcription_review_agent.review.errors import (
    ReviewError,
    ReviewIntegrityError,
    ReviewPolicyError,
)
from transcription_review_agent.review.models import ChallengeOutput, WorkRequest
from transcription_review_agent.review.paths import document_root, stage_dir_name

RECOVERY_SCHEMA = "challenge-result-recovery-v1"
INTAKE_SCHEMA = "challenge-result-recovery-intake-v1"
_CHARLY = '"Charly"'
_CHARLY_ESCAPED = '\\"Charly\\"'
_GROK_REPAIR = "charly_interior_quotes"
_FIELD_RENAME = "rationale_to_visual_evidence"
_FIELD_RENAME_TRANSFORMATION = "rename decision.rationale to decision.visual_evidence"


def charly_quote_escape_only(original: str, candidate: str) -> bool:
    """True only when the candidate adds backslashes to the two Charly quotes.

    Any other insertion, deletion, or replacement fails. This is not a general
    JSON repair.
    """

    if original.count(_CHARLY) != 1:
        return False
    expected = original.replace(_CHARLY, _CHARLY_ESCAPED, 1)
    return candidate == expected and candidate != original


def rename_rationale_to_visual_evidence(original: bytes) -> bytes:
    """Derived JSON that renames each decision's ``rationale`` key.

    The original bytes are not rewritten. Nested values stay as they are.
    Any other key change, a missing ``rationale``, or an existing
    ``visual_evidence`` key is refused.
    """

    try:
        payload = json.loads(original)
    except json.JSONDecodeError as exc:
        raise ReviewIntegrityError("challenge reply is not JSON") from exc
    renamed = _rename_decision_rationale(payload)
    candidate = (json.dumps(renamed, ensure_ascii=False, indent=2) + "\n").encode(
        "utf-8"
    )
    if not _field_rename_only(original, candidate):
        raise ReviewIntegrityError("field rename changed more than decision.rationale")
    return candidate


def preflight_visual_evidence_field_rename(
    *,
    preservation_dir: Path,
    original_path: Path,
    work_request: WorkRequest,
    attempt_path: Path,
    disputes_path: Path,
    request_id: str,
    authorization_reason: str,
) -> dict[str, object]:
    """Validate a derived field rename. This writes nothing."""

    prepared = _prepare_field_rename(
        preservation_dir=preservation_dir,
        original_path=original_path,
        work_request=work_request,
        attempt_path=attempt_path,
        disputes_path=disputes_path,
        request_id=request_id,
        authorization_reason=authorization_reason,
    )
    return _report(prepared.record)


def preserve_visual_evidence_field_rename(
    *,
    authorized: bool,
    preservation_dir: Path,
    original_path: Path,
    work_request: WorkRequest,
    attempt_path: Path,
    disputes_path: Path,
    request_id: str,
    authorization_reason: str,
) -> Path:
    """Write the derived candidate and its provenance. Do not accept it."""

    if authorized is not True:
        raise ReviewPolicyError("visual-evidence field rename is not authorized")
    raw_before = _read_regular(original_path, "preserved challenge reply")
    prepared = _prepare_field_rename(
        preservation_dir=preservation_dir,
        original_path=original_path,
        work_request=work_request,
        attempt_path=attempt_path,
        disputes_path=disputes_path,
        request_id=request_id,
        authorization_reason=authorization_reason,
    )
    record_path = _store(preservation_dir, work_request, prepared)
    if _read_regular(original_path, "preserved challenge reply") != raw_before:
        raise ReviewIntegrityError("preserved challenge reply changed during rename")
    return record_path


def preflight_codex_challenge_recovery(
    *,
    journal_path: Path,
    rollout_path: Path,
    work_request: WorkRequest,
    attempt_path: Path,
    disputes_path: Path,
    thread_id: str,
    turn_id: str,
    dispatch_turn_id: str,
    request_id: str,
    authorization_reason: str,
) -> dict[str, object]:
    """Check one Codex rollout reply. This writes nothing."""

    prepared = _prepare_codex(
        journal_path=journal_path,
        rollout_path=rollout_path,
        work_request=work_request,
        attempt_path=attempt_path,
        disputes_path=disputes_path,
        thread_id=thread_id,
        turn_id=turn_id,
        dispatch_turn_id=dispatch_turn_id,
        request_id=request_id,
        authorization_reason=authorization_reason,
    )
    report = _report(prepared.record)
    report["writes"] = False
    report["ready_to_preserve"] = True
    return report


def preserve_codex_challenge_recovery(
    *,
    authorized: bool,
    preservation_dir: Path,
    journal_path: Path,
    rollout_path: Path,
    work_request: WorkRequest,
    attempt_path: Path,
    disputes_path: Path,
    thread_id: str,
    turn_id: str,
    dispatch_turn_id: str,
    request_id: str,
    authorization_reason: str,
) -> Path:
    """Write the recovered reply and its record. The timeout journal stays put."""

    if authorized is not True:
        raise ReviewPolicyError("challenge recovery is not authorized")
    journal_before = _read_regular(journal_path, "attempt journal")
    attempt_before = _read_regular(attempt_path, "dispatch attempt record")
    prepared = _prepare_codex(
        journal_path=journal_path,
        rollout_path=rollout_path,
        work_request=work_request,
        attempt_path=attempt_path,
        disputes_path=disputes_path,
        thread_id=thread_id,
        turn_id=turn_id,
        dispatch_turn_id=dispatch_turn_id,
        request_id=request_id,
        authorization_reason=authorization_reason,
    )
    record_path = _store(preservation_dir, work_request, prepared)
    if journal_path.read_bytes() != journal_before:
        raise ReviewIntegrityError("attempt journal changed during recovery")
    if attempt_path.read_bytes() != attempt_before:
        raise ReviewIntegrityError("dispatch attempt record changed during recovery")
    return record_path


def preflight_grok_challenge_recovery(
    *,
    work_request: WorkRequest,
    attempt_path: Path,
    disputes_path: Path,
    original_path: Path,
    candidate_path: Path,
    expected_original_sha256: str,
    request_id: str,
    authorization_reason: str,
) -> dict[str, object]:
    """Check the Charly escape. This writes nothing and does not edit the raw reply."""

    prepared = _prepare_grok(
        work_request=work_request,
        attempt_path=attempt_path,
        disputes_path=disputes_path,
        original_path=original_path,
        candidate_path=candidate_path,
        expected_original_sha256=expected_original_sha256,
        request_id=request_id,
        authorization_reason=authorization_reason,
    )
    report = _report(prepared.record)
    report["writes"] = False
    report["ready_to_preserve"] = True
    return report


def preserve_grok_challenge_recovery(
    *,
    authorized: bool,
    preservation_dir: Path,
    work_request: WorkRequest,
    attempt_path: Path,
    disputes_path: Path,
    original_path: Path,
    candidate_path: Path,
    expected_original_sha256: str,
    request_id: str,
    authorization_reason: str,
) -> Path:
    """Record the reviewed candidate beside the untouched raw reply."""

    if authorized is not True:
        raise ReviewPolicyError("challenge recovery is not authorized")
    original_before = _read_regular(original_path, "original reply")
    attempt_before = _read_regular(attempt_path, "dispatch attempt record")
    prepared = _prepare_grok(
        work_request=work_request,
        attempt_path=attempt_path,
        disputes_path=disputes_path,
        original_path=original_path,
        candidate_path=candidate_path,
        expected_original_sha256=expected_original_sha256,
        request_id=request_id,
        authorization_reason=authorization_reason,
    )
    record_path = _store(preservation_dir, work_request, prepared)
    if original_path.read_bytes() != original_before:
        raise ReviewIntegrityError("original reply changed during recovery")
    if attempt_path.read_bytes() != attempt_before:
        raise ReviewIntegrityError("dispatch attempt record changed during recovery")
    return record_path


def preflight_recovered_challenge_intake(
    controller: ReviewController,
    *,
    preservation_dir: Path,
    batch_id: str,
    document_id: int,
    provider: str,
    request_id: str,
) -> dict[str, object]:
    """Check a preserved recovery against the controller. This writes nothing."""

    loaded = _load_for_intake(
        controller,
        preservation_dir=preservation_dir,
        batch_id=batch_id,
        document_id=document_id,
        provider=provider,
        request_id=request_id,
    )
    status = controller.status(batch_id, document_id)
    output_matches = (
        loaded.output_path.is_file()
        and not loaded.output_path.is_symlink()
        and loaded.output_path.read_bytes() == loaded.candidate
    )
    _state, document = controller._require_document(batch_id, document_id)
    runtime = next(
        item
        for item in document.challenge_rounds[-1].providers
        if item.provider == provider
    )
    ready = runtime.status.value in {"AWAITING_MANUAL_DISPATCH", "SUCCEEDED"} and (
        not loaded.output_path.exists() or output_matches
    )
    return {
        "installed_by_recovery": False,
        "intake_allowed": loaded.record.get("intake_allowed") is True,
        "output_already_matches": output_matches,
        "provider_status": runtime.status.value,
        "ready_to_accept": ready,
        "request_id": request_id,
        "successful_dispatch": False,
        "writes": False,
        "execution_state": status.execution_state,
    }


def accept_recovered_challenge(
    controller: ReviewController,
    *,
    authorized: bool,
    preservation_dir: Path,
    batch_id: str,
    document_id: int,
    provider: str,
    request_id: str,
) -> object:
    """Place one preserved candidate and accept it through the controller.

    The recovery record stays ``installed: false``. Acceptance is a separate file.
    """

    if authorized is not True:
        raise ReviewPolicyError("recovered challenge intake is not authorized")
    loaded = _load_for_intake(
        controller,
        preservation_dir=preservation_dir,
        batch_id=batch_id,
        document_id=document_id,
        provider=provider,
        request_id=request_id,
    )
    record_before = loaded.record_path.read_bytes()
    _place_exact(loaded.output_path, loaded.candidate)
    accepted = controller.accept(
        batch_id,
        document_id,
        provider,
        stage="challenge",
        round_index=loaded.round_index,
    )
    if loaded.output_path.read_bytes() != loaded.candidate:
        raise ReviewIntegrityError(
            "accepted challenge output does not match the candidate"
        )
    if loaded.record_path.read_bytes() != record_before:
        raise ReviewIntegrityError("recovery record changed during intake")
    if loaded.record.get("installed") is not False:
        raise ReviewIntegrityError("recovery record must stay distinct from acceptance")
    _publish_intake(loaded)
    return accepted


class _Prepared:
    def __init__(
        self,
        *,
        record: dict[str, object],
        payload_name: str,
        payload: bytes,
    ) -> None:
        self.record = record
        self.payload_name = payload_name
        self.payload = payload


def _prepare_codex(
    *,
    journal_path: Path,
    rollout_path: Path,
    work_request: WorkRequest,
    attempt_path: Path,
    disputes_path: Path,
    thread_id: str,
    turn_id: str,
    dispatch_turn_id: str,
    request_id: str,
    authorization_reason: str,
) -> _Prepared:
    _require_reason(authorization_reason)
    _require_challenge_request(work_request, "gpt", request_id)
    stored = AttemptJournal(journal_path).lookup(request_id)
    if stored is None:
        raise ReviewIntegrityError(
            "codex attempt journal has no record for this request"
        )
    prior = stored.result
    if (
        prior.status is not CodexStatus.TIMEOUT
        or prior.sent is not True
        or prior.reason != "completion_timeout"
        or prior.reply != ""
        or prior.raw_reply != ""
        or prior.turn_id != ""
        or prior.thread_id != thread_id
        or prior.dispatch_turn_id != dispatch_turn_id
        or prior.request_id != request_id
    ):
        raise ReviewIntegrityError(
            "codex journal is not the untouched timeout for this send"
        )
    _require_attempt(
        _object(_read_regular(attempt_path, "dispatch attempt"), "dispatch attempt"),
        work_request,
        request_id,
    )
    try:
        extracted = extract_rollout_reply(
            rollout_path,
            thread_id=thread_id,
            turn_id=turn_id,
            dispatch_turn_id=dispatch_turn_id,
            request_id=request_id,
        )
    except CodexProtocolError as exc:
        raise ReviewIntegrityError(str(exc)) from exc
    reply = extracted.reply.encode("utf-8")
    _require_valid_challenge(reply, work_request, disputes_path)
    record: dict[str, object] = {
        **_common(
            work_request,
            request_id,
            authorization_reason,
            collection="operator_authorized_codex_rollout",
        ),
        "candidate_is_provider_response": True,
        "dispatch_recorded_reply": False,
        "dispatch_turn_id": dispatch_turn_id,
        "journal_reason": "completion_timeout",
        "journal_status": "timeout",
        "journal_unchanged": True,
        "recovered_from": "completed_desktop_turn",
        "reply_sha256": sha256_bytes(reply),
        "rollout_sha256": extracted.rollout_sha256,
        "thread_id": thread_id,
        "turn_id": turn_id,
    }
    return _Prepared(
        record=record,
        payload_name=f"{request_id}.recovered-reply.txt",
        payload=reply,
    )


def _prepare_grok(
    *,
    work_request: WorkRequest,
    attempt_path: Path,
    disputes_path: Path,
    original_path: Path,
    candidate_path: Path,
    expected_original_sha256: str,
    request_id: str,
    authorization_reason: str,
) -> _Prepared:
    _require_reason(authorization_reason)
    _require_challenge_request(work_request, "grok", request_id)
    _require_attempt(
        _object(_read_regular(attempt_path, "dispatch attempt"), "dispatch attempt"),
        work_request,
        request_id,
    )
    original = _read_regular(original_path, "original reply")
    candidate = _read_regular(candidate_path, "syntax candidate")
    original_sha = sha256_bytes(original)
    if original_sha != expected_original_sha256:
        raise ReviewIntegrityError("original reply bytes do not match the known digest")
    try:
        original_text = original.decode("utf-8")
        candidate_text = candidate.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ReviewIntegrityError("reply is not UTF-8") from exc
    try:
        json.loads(original_text)
    except json.JSONDecodeError:
        pass
    else:
        raise ReviewIntegrityError("original reply is already JSON")
    if not charly_quote_escape_only(original_text, candidate_text):
        raise ReviewIntegrityError(
            "candidate changes more than the two quotes around Charly"
        )
    try:
        json.loads(candidate_text)
    except json.JSONDecodeError as exc:
        raise ReviewIntegrityError("syntax candidate is not JSON") from exc
    _require_valid_challenge(candidate, work_request, disputes_path)
    record: dict[str, object] = {
        **_common(
            work_request,
            request_id,
            authorization_reason,
            collection="operator_authorized_grok_syntax",
        ),
        "candidate_is_provider_response": False,
        "candidate_sha256": sha256_bytes(candidate),
        "original_is_provider_response": True,
        "original_sha256": original_sha,
        "repair": _GROK_REPAIR,
    }
    return _Prepared(
        record=record,
        payload_name=f"{request_id}.syntax-candidate.json",
        payload=candidate,
    )


def _require_valid_challenge(
    raw: bytes, request: WorkRequest, disputes_path: Path
) -> None:
    problem = _challenge_problem(raw, request)
    if problem is not None:
        raise ReviewIntegrityError(problem)
    disputes = _read_regular(disputes_path, "published disputes")
    try:
        published = AnonymousChallengeFile.model_validate_json(disputes)
        model = ChallengeOutput.model_validate(json.loads(raw))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ReviewIntegrityError(
            "challenge output does not match the published disputes"
        ) from exc
    expected = [item.dispute_id for item in published.disputes]
    if published.required_decision_ids is not None and set(
        published.required_decision_ids
    ) != set(expected):
        raise ReviewIntegrityError("published dispute ids disagree with each other")
    got = [item.dispute_id for item in model.decisions]
    if len(got) != len(set(got)) or set(got) != set(expected):
        raise ReviewIntegrityError(
            "challenge decisions do not match the published disputes"
        )
    if model.source_bundle_sha256 != request.source_bundle_sha256:
        raise ReviewIntegrityError("challenge output does not match the source bundle")
    if is_evidence_bound_contract(published.challenge_contract):
        scopes = _scopes(published)
        for decision in model.decisions:
            assessment_problem = evidence_assessment_contract_problem(
                published.challenge_contract,
                decision.evidence_assessment,
                decision=decision.decision,
            )
            if assessment_problem is not None:
                raise ReviewIntegrityError(assessment_problem)
            try:
                check_evidence_binding(
                    decision, scopes[decision.dispute_id], provider=request.provider
                )
            except (EvidenceBindingError, KeyError) as exc:
                raise ReviewIntegrityError(
                    "challenge evidence reference was not published for that dispute"
                ) from exc
    elif any(
        item.evidence_ref is not None or item.evidence_assessment is not None
        for item in model.decisions
    ):
        raise ReviewIntegrityError(
            "challenge evidence binding does not belong to this published input"
        )


def _scopes(published: AnonymousChallengeFile) -> dict[str, DisputeEvidenceScope]:
    scopes: dict[str, DisputeEvidenceScope] = {}
    for group in published.groups or []:
        allowed = frozenset(
            (reference.kind, reference.evidence_id) for reference in group.evidence_refs
        )
        for dispute_id in group.dispute_ids:
            scopes[dispute_id] = DisputeEvidenceScope(
                dispute_id=dispute_id,
                page_id=group.page_id,
                allowed=allowed,
            )
    if set(scopes) != {item.dispute_id for item in published.disputes}:
        raise ReviewIntegrityError(
            "published evidence does not cover every challenged dispute"
        )
    return scopes


def _prepare_field_rename(
    *,
    preservation_dir: Path,
    original_path: Path,
    work_request: WorkRequest,
    attempt_path: Path,
    disputes_path: Path,
    request_id: str,
    authorization_reason: str,
) -> _Prepared:
    _require_reason(authorization_reason)
    _require_challenge_request(work_request, "gpt", request_id)
    expected = (
        preservation_dir
        / "dispatch"
        / stage_dir_name(work_request.stage, work_request.round_index)
        / "gpt"
        / f"{request_id}.raw.txt"
    )
    if original_path.resolve() != expected.resolve():
        raise ReviewIntegrityError("field rename reads only the preserved raw reply")
    _require_attempt(
        _object(_read_regular(attempt_path, "dispatch attempt"), "dispatch attempt"),
        work_request,
        request_id,
    )
    original = _read_regular(original_path, "preserved challenge reply")
    candidate = rename_rationale_to_visual_evidence(original)
    _require_valid_challenge(candidate, work_request, disputes_path)
    decisions = json.loads(candidate)["decisions"]
    record: dict[str, object] = {
        **_common(
            work_request,
            request_id,
            authorization_reason,
            collection="operator_authorized_field_rename",
        ),
        "candidate_is_provider_response": False,
        "decision_count": len(decisions),
        "original_preserved": True,
        "original_sha256": sha256_bytes(original),
        "repair": _FIELD_RENAME,
        "reply_sha256": sha256_bytes(candidate),
        "transformation": _FIELD_RENAME_TRANSFORMATION,
    }
    return _Prepared(
        record=record,
        payload_name=f"{request_id}.recovered-reply.txt",
        payload=candidate,
    )


def _rename_decision_rationale(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise ReviewIntegrityError("challenge reply is not an object")
    decisions = payload.get("decisions")
    if not isinstance(decisions, list) or not decisions:
        raise ReviewIntegrityError("challenge reply has no decisions")
    renamed_decisions: list[object] = []
    for decision in decisions:
        if not isinstance(decision, dict):
            raise ReviewIntegrityError("challenge decision is not an object")
        if "visual_evidence" in decision or "rationale" not in decision:
            raise ReviewIntegrityError(
                "field rename applies only where rationale stands in for visual_evidence"
            )
        rationale = decision["rationale"]
        if not isinstance(rationale, str) or rationale == "":
            raise ReviewIntegrityError("rationale is not a visual-evidence string")
        renamed = dict(decision)
        renamed["visual_evidence"] = renamed.pop("rationale")
        renamed_decisions.append(renamed)
    updated = dict(payload)
    updated["decisions"] = renamed_decisions
    return updated


def _field_rename_only(original: bytes, candidate: bytes) -> bool:
    try:
        left = json.loads(original)
        right = json.loads(candidate)
    except json.JSONDecodeError:
        return False
    return _rename_decision_rationale(left) == right and left != right


def _common(
    request: WorkRequest,
    request_id: str,
    authorization_reason: str,
    *,
    collection: str,
) -> dict[str, object]:
    return {
        "authorization_reason": authorization_reason,
        "automated_collection": False,
        "batch_id": request.batch_id,
        "collection": collection,
        "dispatch_attempt_unchanged": True,
        "document_id": request.document_id,
        "installed": False,
        "intake_allowed": True,
        "provider": request.provider,
        "request_id": request_id,
        "round_index": request.round_index,
        "schema_version": RECOVERY_SCHEMA,
        "source_bundle_sha256": request.source_bundle_sha256,
        "stage": "challenge",
        "successful_dispatch": False,
        "task_id": request.task_id,
    }


def _store(preservation_dir: Path, request: WorkRequest, prepared: _Prepared) -> Path:
    directory = (
        preservation_dir
        / "dispatch"
        / stage_dir_name(request.stage, request.round_index)
        / request.provider
    )
    directory.mkdir(parents=True, exist_ok=True)
    request_id = str(prepared.record["request_id"])
    payload_path = directory / prepared.payload_name
    record_path = directory / f"{request_id}.recovery.json"
    encoded = (json.dumps(prepared.record, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    if record_path.is_file() and not record_path.is_symlink():
        # A later rollout append does not change the recovered reply. Keep the
        # hash recorded at the first preservation.
        existing = _object(record_path.read_bytes(), "recovery record")
        fresh = dict(prepared.record)
        existing_cmp = {
            key: value for key, value in existing.items() if key != "rollout_sha256"
        }
        fresh_cmp = {
            key: value for key, value in fresh.items() if key != "rollout_sha256"
        }
        if (
            existing_cmp != fresh_cmp
            or _read_regular(payload_path, "recovered payload") != prepared.payload
        ):
            raise ReviewIntegrityError(
                "refusing to replace an existing recovery record"
            )
        return record_path
    _write_same(payload_path, prepared.payload)
    _write_same(record_path, encoded)
    return record_path


def _load_for_intake(
    controller: ReviewController,
    *,
    preservation_dir: Path,
    batch_id: str,
    document_id: int,
    provider: str,
    request_id: str,
) -> "_Loaded":
    if provider not in {"gpt", "grok"}:
        raise ReviewIntegrityError("challenge recovery provider is not gpt or grok")
    _state, document = controller._require_document(batch_id, document_id)
    if not document.challenge_rounds:
        raise ReviewIntegrityError("document has no challenge round")
    challenge = document.challenge_rounds[-1]
    runtime = next(item for item in challenge.providers if item.provider == provider)
    if runtime.task_id is None or transport_request_id(runtime.task_id) != request_id:
        raise ReviewIntegrityError("recovery request does not match the published task")
    record_path = (
        preservation_dir
        / "dispatch"
        / stage_dir_name("challenge", challenge.round_index)
        / provider
        / f"{request_id}.recovery.json"
    )
    record = _object(_read_regular(record_path, "recovery record"), "recovery record")
    if record.get("schema_version") != RECOVERY_SCHEMA:
        raise ReviewIntegrityError("recovery record has the wrong schema")
    if (
        record.get("installed") is not False
        or record.get("intake_allowed") is not True
        or record.get("successful_dispatch") is not False
        or record.get("automated_collection") is not False
        or record.get("request_id") != request_id
        or record.get("task_id") != runtime.task_id
        or record.get("provider") != provider
        or record.get("batch_id") != batch_id
        or record.get("document_id") != document_id
    ):
        raise ReviewIntegrityError("recovery record does not allow intake")
    if provider == "gpt":
        payload_name = f"{request_id}.recovered-reply.txt"
        digest_key = "reply_sha256"
    else:
        payload_name = f"{request_id}.syntax-candidate.json"
        digest_key = "candidate_sha256"
        if record.get("candidate_is_provider_response") is not False:
            raise ReviewIntegrityError(
                "grok candidate must stay distinct from the original reply"
            )
        if record.get("repair") != _GROK_REPAIR:
            raise ReviewIntegrityError("grok recovery is not the Charly quote repair")
    payload_path = record_path.with_name(payload_name)
    payload = _read_regular(payload_path, "recovered challenge payload")
    if sha256_bytes(payload) != record.get(digest_key):
        raise ReviewIntegrityError(
            "recovered payload does not match the recovery record"
        )
    if record.get("repair") == _FIELD_RENAME:
        if (
            provider != "gpt"
            or record.get("candidate_is_provider_response") is not False
            or record.get("transformation") != _FIELD_RENAME_TRANSFORMATION
        ):
            raise ReviewIntegrityError("field rename is a derived GPT representation")
        original = _read_regular(
            record_path.with_name(f"{request_id}.raw.txt"),
            "preserved challenge reply",
        )
        if sha256_bytes(original) != record.get("original_sha256"):
            raise ReviewIntegrityError(
                "preserved challenge reply does not match the recovery record"
            )
        if not _field_rename_only(original, payload):
            raise ReviewIntegrityError(
                "recovered payload is not the rationale field rename"
            )
    doc_root = document_root(controller.reviews_dir, batch_id, document_id)
    task_dir = (
        doc_root
        / stage_dir_name("challenge", challenge.round_index)
        / "tasks"
        / provider
    )
    request = WorkRequest.model_validate_json(
        _read_regular(task_dir / "work_request.json", "work request")
    )
    _require_valid_challenge(payload, request, task_dir / "input" / "disputes.json")
    output = doc_root / request.output_relative_path
    return _Loaded(
        record=record,
        record_path=record_path,
        candidate=payload,
        output_path=output,
        request_id=request_id,
        round_index=challenge.round_index,
    )


class _Loaded:
    def __init__(
        self,
        *,
        record: dict[str, object],
        record_path: Path,
        candidate: bytes,
        output_path: Path,
        request_id: str,
        round_index: int,
    ) -> None:
        self.record = record
        self.record_path = record_path
        self.candidate = candidate
        self.output_path = output_path
        self.request_id = request_id
        self.round_index = round_index


def _publish_intake(loaded: _Loaded) -> None:
    body = {
        "acceptance": "operator_recovered_candidate",
        "automated_collection": False,
        "candidate_sha256": sha256_bytes(loaded.candidate),
        "collection": loaded.record.get("collection"),
        "installed_by_recovery_record": False,
        "provider": loaded.record.get("provider"),
        "request_id": loaded.request_id,
        "schema_version": INTAKE_SCHEMA,
        "successful_dispatch": False,
        "task_id": loaded.record.get("task_id"),
    }
    path = loaded.record_path.with_name(f"{loaded.request_id}.recovery-intake.json")
    encoded = (json.dumps(body, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _write_same(path, encoded)


def _report(record: dict[str, object]) -> dict[str, object]:
    report = dict(record)
    report["problem"] = None
    return report


def _require_reason(reason: str) -> None:
    if not reason.strip():
        raise ReviewPolicyError("challenge recovery needs an authorization reason")


def _require_challenge_request(
    request: WorkRequest, provider: str, request_id: str
) -> None:
    if request.provider != provider or request.stage != "challenge":
        raise ReviewIntegrityError("recovery does not match this challenge task")
    if request_id != transport_request_id(request.task_id):
        raise ReviewIntegrityError("request id does not match the published task")


def _require_attempt(
    attempt: dict[str, object], request: WorkRequest, request_id: str
) -> None:
    expected = {
        "attempt": request.attempt,
        "batch_id": request.batch_id,
        "document_id": request.document_id,
        "job_id": request.job_id,
        "provider": request.provider,
        "provider_interface": request.provider_interface,
        "request_id": request_id,
        "round_index": request.round_index,
        "source_bundle_sha256": request.source_bundle_sha256,
        "stage": request.stage,
        "task_id": request.task_id,
    }
    for key, value in expected.items():
        if attempt.get(key) != value:
            raise ReviewIntegrityError(
                "dispatch attempt record does not match this request"
            )


def _object(body: bytes, label: str) -> dict[str, object]:
    try:
        loaded = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ReviewIntegrityError(f"{label} is not readable JSON") from exc
    if not isinstance(loaded, dict):
        raise ReviewIntegrityError(f"{label} is not an object")
    return loaded


def _read_regular(path: Path, label: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ReviewIntegrityError(f"{label} is not a regular file")
    return path.read_bytes()


def _write_same(path: Path, body: bytes) -> None:
    if os.path.lexists(path):
        if path.is_symlink() or not path.is_file() or path.read_bytes() != body:
            raise ReviewIntegrityError(
                "refusing to replace an existing recovery record"
            )
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(body)
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    """CLI. Preservation and intake each require their own confirmation flag."""

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for name in ("preflight-codex", "preserve-codex"):
        codex = commands.add_parser(name)
        _add_common(codex)
        codex.add_argument("--journal", type=Path, required=True)
        codex.add_argument("--rollout", type=Path, required=True)
        codex.add_argument("--thread-id", required=True)
        codex.add_argument("--turn-id", required=True)
        codex.add_argument("--dispatch-turn-id", required=True)
        codex.add_argument("--confirm-challenge-recovery", action="store_true")
    for name in ("preflight-field-rename", "preserve-field-rename"):
        rename = commands.add_parser(name)
        _add_common(rename)
        rename.add_argument("--original", type=Path, required=True)
        rename.add_argument("--confirm-field-rename", action="store_true")
    for name in ("preflight-grok", "preserve-grok"):
        grok = commands.add_parser(name)
        _add_common(grok)
        grok.add_argument("--original", type=Path, required=True)
        grok.add_argument("--candidate", type=Path, required=True)
        grok.add_argument("--expected-sha256", required=True)
        grok.add_argument("--confirm-challenge-recovery", action="store_true")
    for name in ("preflight-intake", "accept-intake"):
        intake = commands.add_parser(name)
        intake.add_argument("--batches-dir", type=Path, required=True)
        intake.add_argument("--reviews-dir", type=Path, required=True)
        intake.add_argument("--preservation-dir", type=Path, required=True)
        intake.add_argument("--batch-id", required=True)
        intake.add_argument("--document-id", type=int, required=True)
        intake.add_argument("--provider", choices=("gpt", "grok"), required=True)
        intake.add_argument("--request-id", required=True)
        intake.add_argument("--confirm-recovered-intake", action="store_true")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        return _run(args)
    except ReviewError as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preservation-dir", type=Path, required=True)
    parser.add_argument("--work-request", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--disputes", type=Path, required=True)
    parser.add_argument("--request-id", required=True)
    parser.add_argument("--reason", required=True)


def _run(args: argparse.Namespace) -> int:
    if args.operation in {"preflight-intake", "accept-intake"}:
        controller = ReviewController(
            batches_dir=args.batches_dir, reviews_dir=args.reviews_dir
        )
        if args.operation == "preflight-intake":
            report = preflight_recovered_challenge_intake(
                controller,
                preservation_dir=args.preservation_dir,
                batch_id=args.batch_id,
                document_id=args.document_id,
                provider=args.provider,
                request_id=args.request_id,
            )
            print(json.dumps(report, sort_keys=True))
            return 0
        if not args.confirm_recovered_intake:
            print("recovered challenge intake is not authorized", file=sys.stderr)
            return 2
        accept_recovered_challenge(
            controller,
            authorized=True,
            preservation_dir=args.preservation_dir,
            batch_id=args.batch_id,
            document_id=args.document_id,
            provider=args.provider,
            request_id=args.request_id,
        )
        print(
            json.dumps({"accepted": True, "successful_dispatch": False}, sort_keys=True)
        )
        return 0
    request = WorkRequest.model_validate_json(
        _read_regular(args.work_request, "work request")
    )
    if args.operation == "preflight-codex":
        report = preflight_codex_challenge_recovery(
            journal_path=args.journal,
            rollout_path=args.rollout,
            work_request=request,
            attempt_path=args.attempt,
            disputes_path=args.disputes,
            thread_id=args.thread_id,
            turn_id=args.turn_id,
            dispatch_turn_id=args.dispatch_turn_id,
            request_id=args.request_id,
            authorization_reason=args.reason,
        )
        print(json.dumps(report, sort_keys=True))
        return 0
    if args.operation == "preserve-codex":
        if not args.confirm_challenge_recovery:
            print("challenge recovery is not authorized", file=sys.stderr)
            return 2
        path = preserve_codex_challenge_recovery(
            authorized=True,
            preservation_dir=args.preservation_dir,
            journal_path=args.journal,
            rollout_path=args.rollout,
            work_request=request,
            attempt_path=args.attempt,
            disputes_path=args.disputes,
            thread_id=args.thread_id,
            turn_id=args.turn_id,
            dispatch_turn_id=args.dispatch_turn_id,
            request_id=args.request_id,
            authorization_reason=args.reason,
        )
        print(path)
        return 0
    if args.operation == "preflight-field-rename":
        report = preflight_visual_evidence_field_rename(
            preservation_dir=args.preservation_dir,
            original_path=args.original,
            work_request=request,
            attempt_path=args.attempt,
            disputes_path=args.disputes,
            request_id=args.request_id,
            authorization_reason=args.reason,
        )
        print(json.dumps(report, sort_keys=True))
        return 0
    if args.operation == "preserve-field-rename":
        if not args.confirm_field_rename:
            print("visual-evidence field rename is not authorized", file=sys.stderr)
            return 2
        path = preserve_visual_evidence_field_rename(
            authorized=True,
            preservation_dir=args.preservation_dir,
            original_path=args.original,
            work_request=request,
            attempt_path=args.attempt,
            disputes_path=args.disputes,
            request_id=args.request_id,
            authorization_reason=args.reason,
        )
        print(path)
        return 0
    if args.operation == "preflight-grok":
        report = preflight_grok_challenge_recovery(
            work_request=request,
            attempt_path=args.attempt,
            disputes_path=args.disputes,
            original_path=args.original,
            candidate_path=args.candidate,
            expected_original_sha256=args.expected_sha256,
            request_id=args.request_id,
            authorization_reason=args.reason,
        )
        print(json.dumps(report, sort_keys=True))
        return 0
    if not args.confirm_challenge_recovery:
        print("challenge recovery is not authorized", file=sys.stderr)
        return 2
    path = preserve_grok_challenge_recovery(
        authorized=True,
        preservation_dir=args.preservation_dir,
        work_request=request,
        attempt_path=args.attempt,
        disputes_path=args.disputes,
        original_path=args.original,
        candidate_path=args.candidate,
        expected_original_sha256=args.expected_sha256,
        request_id=args.request_id,
        authorization_reason=args.reason,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
