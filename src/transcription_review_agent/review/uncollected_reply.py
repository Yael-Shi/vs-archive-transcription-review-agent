"""Record an operator-authorized recovery of one uncollected Grok reply.

The desktop dispatch path is unchanged. This module does not send, does not
write ``verified.json``, and does not copy either file into ``.raw.txt`` or
the queue output slot. The original reply and the syntax-repaired candidate
stay in separate files. Controller acceptance reads the candidate only through
``candidate_for_intake`` and records that acceptance separately.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.review.desktop_dispatch import transport_request_id
from transcription_review_agent.review.desktop_result_intake import _assess
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPolicyError,
)
from transcription_review_agent.review.models import WorkRequest

RECOVERY_SCHEMA = "grok-uncollected-reply-recovery-v1"
INTAKE_SCHEMA = "grok-uncollected-reply-intake-v1"
_REPAIR = "json_string_escapes_only"


def json_string_escapes_only(original: str, candidate: str) -> bool:
    """True when candidate differs only by legal JSON escapes inside strings.

    A raw newline in the original may correspond to ``\\n``. A raw quotation
    mark inside a string may correspond to ``\\"``. Every other character,
    including escapes the original already had, must match. A mismatch fails
    closed.
    """

    i = 0
    j = 0
    limit_o = len(original)
    limit_c = len(candidate)
    while i < limit_o and j < limit_c:
        if candidate[j] != '"':
            if original[i] != candidate[j]:
                return False
            i += 1
            j += 1
            continue
        if original[i] != '"':
            return False
        i += 1
        j += 1
        closed = False
        while j < limit_c:
            if candidate[j] == '"':
                if i >= limit_o or original[i] != '"':
                    return False
                i += 1
                j += 1
                closed = True
                break
            if candidate[j] == "\\":
                if j + 1 >= limit_c:
                    return False
                escaped = candidate[j + 1]
                if escaped == "n" and i < limit_o and original[i] == "\n":
                    i += 1
                    j += 2
                    continue
                if escaped == '"' and i < limit_o and original[i] == '"':
                    i += 1
                    j += 2
                    continue
                if (
                    i + 1 < limit_o
                    and original[i] == "\\"
                    and original[i + 1] == escaped
                ):
                    i += 2
                    j += 2
                    continue
                return False
            if i >= limit_o or original[i] != candidate[j]:
                return False
            i += 1
            j += 1
        if not closed:
            return False
    return i == limit_o and j == limit_c


def recover_uncollected_grok_reply(
    *,
    authorized: bool,
    preservation_dir: Path,
    work_request: WorkRequest,
    attempt_path: Path,
    original_path: Path,
    candidate_path: Path,
    metadata: Mapping[str, object],
    bot_id: str,
    request_id: str,
    sealed_image: Path,
) -> Path:
    """Write the original, the candidate, and one recovery record.

    Returns the recovery record path. Raises before any of those files exist
    when a check fails.
    """

    if authorized is not True:
        raise ReviewPolicyError("uncollected reply recovery is not authorized")
    if work_request.provider != "grok" or work_request.stage != "first_pass":
        raise ReviewIntegrityError("recovery is only for a grok first pass")
    if request_id != transport_request_id(work_request.task_id):
        raise ReviewIntegrityError("request id does not match the published task")
    if bot_id.strip() == "" or bot_id != metadata.get("bot_id"):
        raise ReviewIntegrityError("bot id does not match the recovery metadata")
    if metadata.get("request_id") != request_id:
        raise ReviewIntegrityError("request id does not match the recovery metadata")
    _require_attribution(metadata, request_id)
    attempt_bytes = _read_regular(attempt_path, "dispatch attempt record")
    attempt = _object(attempt_bytes, "dispatch attempt record")
    _require_attempt(attempt, work_request, request_id)
    original = _read_regular(original_path, "original reply")
    candidate = _read_regular(candidate_path, "repaired candidate")
    original_sha = sha256_bytes(original)
    if original_sha != metadata.get("reply_sha256"):
        raise ReviewIntegrityError("original reply bytes do not match the known digest")
    image = _read_regular(sealed_image, "sealed image")
    image_sha = sha256_bytes(image)
    evidence = attempt.get("evidence_sha256")
    if not isinstance(evidence, list) or image_sha not in evidence:
        raise ReviewIntegrityError("sealed image is not the attempt evidence")
    _require_image_attachment(metadata, len(image))
    _require_syntax_repair(original, candidate)
    schema_ok, identity_ok, problem = _assess(candidate, work_request)
    if not schema_ok or not identity_ok or problem is not None:
        raise ReviewIntegrityError(problem or "repaired candidate is not acceptable")
    directory = preservation_dir / "dispatch" / "first_pass" / "grok"
    stem = directory / request_id
    destinations = {
        "original": stem.with_name(f"{request_id}.uncollected-original.txt"),
        "candidate": stem.with_name(f"{request_id}.uncollected-candidate.json"),
        "record": stem.with_name(f"{request_id}.uncollected-recovery.json"),
    }
    for path in destinations.values():
        if os.path.lexists(path):
            raise ReviewIntegrityError(
                "refusing to replace an existing recovery record"
            )
    record = {
        "attribution": _attribution(metadata),
        "automated_collection": False,
        "batch_id": work_request.batch_id,
        "bot_id": bot_id,
        "candidate_bytes": len(candidate),
        "candidate_sha256": sha256_bytes(candidate),
        "candidate_valid": True,
        "collection": "operator_authorized_profile_recovery",
        "dispatch_attempt_unchanged": True,
        "document_id": work_request.document_id,
        "installed": False,
        "intake_allowed": True,
        "original_bytes": len(original),
        "original_sha256": original_sha,
        "provider": "grok",
        "repair": _REPAIR,
        "request_id": request_id,
        "schema_version": RECOVERY_SCHEMA,
        "stage": "first_pass",
        "task_id": work_request.task_id,
    }
    directory.mkdir(parents=True, exist_ok=True)
    _write_exclusive(destinations["original"], original)
    _write_exclusive(destinations["candidate"], candidate)
    _write_exclusive(
        destinations["record"],
        (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    if attempt_path.read_bytes() != attempt_bytes:
        raise ReviewIntegrityError("dispatch attempt record changed during recovery")
    return destinations["record"]


def candidate_for_intake(record_path: Path) -> bytes:
    """Return the repaired candidate bytes when the recovery record allows it.

    This does not copy the candidate into the queue and does not mark it installed.
    """

    record_bytes = _read_regular(record_path, "recovery record")
    record = _object(record_bytes, "recovery record")
    if record.get("schema_version") != RECOVERY_SCHEMA:
        raise ReviewIntegrityError("recovery record has the wrong schema")
    if (
        record.get("automated_collection") is not False
        or record.get("installed") is not False
        or record.get("candidate_valid") is not True
        or record.get("intake_allowed") is not True
        or record.get("repair") != _REPAIR
        or record.get("collection") != "operator_authorized_profile_recovery"
    ):
        raise ReviewIntegrityError("recovery record does not allow intake")
    candidate_path = record_path.with_name(
        record_path.name.replace(
            ".uncollected-recovery.json", ".uncollected-candidate.json"
        )
    )
    original_path = record_path.with_name(
        record_path.name.replace(
            ".uncollected-recovery.json", ".uncollected-original.txt"
        )
    )
    candidate = _read_regular(candidate_path, "repaired candidate")
    original = _read_regular(original_path, "original reply")
    if sha256_bytes(candidate) != record.get("candidate_sha256"):
        raise ReviewIntegrityError(
            "repaired candidate does not match the recovery record"
        )
    if sha256_bytes(original) != record.get("original_sha256"):
        raise ReviewIntegrityError("original reply does not match the recovery record")
    return candidate


def recovery_record_path(preservation_dir: Path, request_id: str) -> Path:
    return (
        preservation_dir
        / "dispatch"
        / "first_pass"
        / "grok"
        / f"{request_id}.uncollected-recovery.json"
    )


def preflight_recovered_grok_first_pass(
    controller: object,
    *,
    batch_id: str,
    document_id: int,
    preservation_dir: Path,
    bot_id: str,
) -> dict[str, object]:
    """Check one recovered Grok candidate. This writes nothing and sends nothing."""

    loaded = _load_recovered_candidate(
        controller,
        batch_id=batch_id,
        document_id=document_id,
        preservation_dir=preservation_dir,
        bot_id=bot_id,
    )
    status = controller.status(batch_id, document_id)  # type: ignore[attr-defined]
    provider_status = status.providers["grok"]
    output = loaded.output_path
    output_matches = (
        output.is_file()
        and not output.is_symlink()
        and (output.read_bytes() == loaded.candidate)
    )
    conflict = output.exists() and not output_matches
    ready = not conflict and (
        provider_status == "AWAITING_MANUAL_DISPATCH"
        or (provider_status == "SUCCEEDED" and output_matches)
    )
    return {
        "automated_collection": False,
        "batch_id": batch_id,
        "bot_id": bot_id,
        "candidate_sha256": loaded.record["candidate_sha256"],
        "document_id": document_id,
        "original_sha256": loaded.record["original_sha256"],
        "output_already_matches": output_matches,
        "problem": None,
        "provider_status": provider_status,
        "ready_to_accept": ready,
        "request_id": loaded.request_id,
        "schema_valid": True,
        "identity_matches": True,
        "syntax_repair_only": True,
        "writes": False,
    }


def accept_recovered_grok_first_pass(
    controller: object,
    *,
    authorized: bool,
    batch_id: str,
    document_id: int,
    preservation_dir: Path,
    bot_id: str,
) -> object:
    """Accept one checked Grok candidate through the existing controller.

    The dispatch attempt, the recovery record, and the original reply are not
    modified. No provider is contacted, and challenge work is not published.
    """

    if authorized is not True:
        raise ReviewPolicyError("recovered grok intake is not authorized")
    loaded = _load_recovered_candidate(
        controller,
        batch_id=batch_id,
        document_id=document_id,
        preservation_dir=preservation_dir,
        bot_id=bot_id,
    )
    status = controller.status(batch_id, document_id)  # type: ignore[attr-defined]
    provider_status = status.providers["grok"]
    if provider_status not in {"AWAITING_MANUAL_DISPATCH", "SUCCEEDED"}:
        raise ReviewPolicyError("grok first pass is not waiting for this recovery")
    from transcription_review_agent.review.desktop_result_intake import _place_exact

    created = _place_exact(loaded.output_path, loaded.candidate)
    if provider_status == "SUCCEEDED" and created:
        raise ReviewIntegrityError("accepted grok output was missing its bytes")
    attempt_after_place = loaded.attempt_path.read_bytes()
    if attempt_after_place != loaded.attempt_bytes:
        raise ReviewIntegrityError("dispatch attempt record changed during intake")
    accepted = controller.accept(  # type: ignore[attr-defined]
        batch_id, document_id, "grok", stage="first_pass"
    )
    if loaded.output_path.read_bytes() != loaded.candidate:
        raise ReviewIntegrityError("accepted grok output does not match the candidate")
    if loaded.attempt_path.read_bytes() != loaded.attempt_bytes:
        raise ReviewIntegrityError("dispatch attempt record changed during intake")
    if loaded.record_path.read_bytes() != loaded.record_bytes:
        raise ReviewIntegrityError("recovery record changed during intake")
    _publish_intake(loaded, accepted)
    return accepted


class _LoadedRecovery:
    def __init__(
        self,
        *,
        request_id: str,
        record: dict[str, object],
        record_path: Path,
        record_bytes: bytes,
        candidate: bytes,
        original: bytes,
        attempt_path: Path,
        attempt_bytes: bytes,
        output_path: Path,
        output_relative_path: str,
    ) -> None:
        self.request_id = request_id
        self.record = record
        self.record_path = record_path
        self.record_bytes = record_bytes
        self.candidate = candidate
        self.original = original
        self.attempt_path = attempt_path
        self.attempt_bytes = attempt_bytes
        self.output_path = output_path
        self.output_relative_path = output_relative_path


def _load_recovered_candidate(
    controller: object,
    *,
    batch_id: str,
    document_id: int,
    preservation_dir: Path,
    bot_id: str,
) -> _LoadedRecovery:
    from transcription_review_agent.review.desktop_e2e import (
        load_registered_work_requests,
    )
    from transcription_review_agent.review.desktop_result_intake import _assess
    from transcription_review_agent.review.paths import document_root

    requests = load_registered_work_requests(
        controller,  # type: ignore[arg-type]
        batch_id,
        document_id,
    )
    request = requests[1]
    if request.provider != "grok" or request.stage != "first_pass":
        raise ReviewIntegrityError("registered grok task is not a first pass")
    if request.batch_id != batch_id or request.document_id != document_id:
        raise ReviewIntegrityError("registered grok task does not match this document")
    request_id = transport_request_id(request.task_id)
    record_path = recovery_record_path(preservation_dir, request_id)
    record_bytes = _read_regular(record_path, "recovery record")
    candidate = candidate_for_intake(record_path)
    record = _object(record_bytes, "recovery record")
    for key, value in (
        ("batch_id", batch_id),
        ("document_id", document_id),
        ("provider", "grok"),
        ("stage", "first_pass"),
        ("task_id", request.task_id),
        ("request_id", request_id),
        ("bot_id", bot_id),
    ):
        if record.get(key) != value:
            raise ReviewIntegrityError(
                "recovery record does not match the published task"
            )
    original_path = record_path.with_name(f"{request_id}.uncollected-original.txt")
    original = _read_regular(original_path, "original reply")
    _require_syntax_repair(original, candidate)
    schema_ok, identity_ok, problem = _assess(candidate, request)
    if not schema_ok or not identity_ok or problem is not None:
        raise ReviewIntegrityError(problem or "repaired candidate is not acceptable")
    attempt_path = record_path.with_name(f"{request_id}.attempt.json")
    attempt_bytes = _read_regular(attempt_path, "dispatch attempt record")
    attempt = _object(attempt_bytes, "dispatch attempt record")
    _require_attempt(attempt, request, request_id)
    output = (
        document_root(
            controller.reviews_dir,  # type: ignore[attr-defined]
            batch_id,
            document_id,
        )
        / request.output_relative_path
    )
    if output.name != "transcription_grok.json":
        raise ReviewIntegrityError("review output path is not allowlisted")
    return _LoadedRecovery(
        request_id=request_id,
        record=record,
        record_path=record_path,
        record_bytes=record_bytes,
        candidate=candidate,
        original=original,
        attempt_path=attempt_path,
        attempt_bytes=attempt_bytes,
        output_path=output,
        output_relative_path=request.output_relative_path,
    )


def _publish_intake(loaded: _LoadedRecovery, status: object) -> None:
    if status.providers["grok"] != "SUCCEEDED":  # type: ignore[attr-defined]
        raise ReviewIntegrityError("recovered grok intake did not accept the candidate")
    body = {
        "acceptance": "operator_recovered_candidate",
        "automated_collection": False,
        "batch_id": loaded.record["batch_id"],
        "bot_id": loaded.record["bot_id"],
        "candidate_sha256": sha256_bytes(loaded.candidate),
        "collection": "operator_authorized_profile_recovery",
        "dispatch_collection": "not_collected",
        "document_id": loaded.record["document_id"],
        "original_sha256": sha256_bytes(loaded.original),
        "output_relative_path": loaded.output_relative_path,
        "output_sha256": sha256_bytes(loaded.candidate),
        "provider": "grok",
        "recovery_schema": RECOVERY_SCHEMA,
        "repair": _REPAIR,
        "request_id": loaded.request_id,
        "schema_version": INTAKE_SCHEMA,
        "stage": "first_pass",
        "task_id": loaded.record["task_id"],
    }
    path = loaded.record_path.with_name(f"{loaded.request_id}.uncollected-intake.json")
    encoded = (json.dumps(body, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if os.path.lexists(path):
        if _read_regular(path, "recovery intake record") != encoded:
            raise ReviewIntegrityError(
                "recovery intake record does not match this candidate"
            )
        return
    _write_exclusive(path, encoded)


def _require_attribution(metadata: Mapping[str, object], request_id: str) -> None:
    if metadata.get("user_content_contains_request_id") is not True:
        raise ReviewIntegrityError("recovery metadata does not attribute the user turn")
    user_turn = metadata.get("user_grok_request_id")
    reply_turn = metadata.get("reply_grok_request_id")
    if not isinstance(user_turn, str) or user_turn == "" or user_turn != reply_turn:
        raise ReviewIntegrityError("reply is not tied to the submitted grok request")
    if metadata.get("reply_kind") != "send-message":
        raise ReviewIntegrityError("reply kind is not a grok message")
    if request_id not in str(metadata.get("request_id")):
        raise ReviewIntegrityError("request id does not match the recovery metadata")


def _require_image_attachment(metadata: Mapping[str, object], size: int) -> None:
    attachments = metadata.get("attachments")
    if not isinstance(attachments, list):
        raise ReviewIntegrityError("recovery metadata has no attachments")
    matched = False
    for item in attachments:
        if not isinstance(item, dict):
            raise ReviewIntegrityError("recovery attachment is not an object")
        if item.get("file_name") != "original.jpg":
            continue
        if (
            item.get("byte_size") != size
            or item.get("path_contains_bot_id") is not True
        ):
            raise ReviewIntegrityError(
                "sealed image does not match the recovery metadata"
            )
        matched = True
    if not matched:
        raise ReviewIntegrityError("recovery metadata has no sealed image attachment")


def _require_attempt(
    attempt: Mapping[str, object], request: WorkRequest, request_id: str
) -> None:
    expected = {
        "attempt": request.attempt,
        "batch_id": request.batch_id,
        "document_id": request.document_id,
        "job_id": request.job_id,
        "provider": request.provider,
        "provider_interface": request.provider_interface,
        "request_id": request_id,
        "source_bundle_sha256": request.source_bundle_sha256,
        "stage": request.stage,
        "task_id": request.task_id,
    }
    for key, value in expected.items():
        if attempt.get(key) != value:
            raise ReviewIntegrityError(
                "dispatch attempt record does not match this request"
            )


def _require_syntax_repair(original: bytes, candidate: bytes) -> None:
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
    try:
        json.loads(candidate_text)
    except json.JSONDecodeError as exc:
        raise ReviewIntegrityError("repaired candidate is not JSON") from exc
    if original_text == candidate_text or not json_string_escapes_only(
        original_text, candidate_text
    ):
        raise ReviewIntegrityError("candidate changes more than JSON string escapes")


def _attribution(metadata: Mapping[str, object]) -> dict[str, object]:
    keys = (
        "reply_entry_id",
        "reply_grok_request_id",
        "reply_kind",
        "reply_timestamp_ms",
        "source_blob",
        "user_entry_id",
        "user_grok_request_id",
        "user_timestamp_ms",
    )
    return {key: metadata.get(key) for key in keys}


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


def _write_exclusive(path: Path, body: bytes) -> None:
    if os.path.lexists(path):
        raise ReviewIntegrityError("refusing to replace an existing recovery record")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(body)
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    """CLI. Recording and intake each require their own confirmation flag."""

    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in {"preflight", "accept-intake"}:
        return _intake_cli(arguments)
    return _record_cli(arguments)


def _intake_cli(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("preflight", "accept-intake"))
    parser.add_argument("--batches-dir", type=Path, required=True)
    parser.add_argument("--reviews-dir", type=Path, required=True)
    parser.add_argument("--preservation-dir", type=Path, required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--document-id", required=True, type=int)
    parser.add_argument("--bot-id", required=True)
    parser.add_argument("--confirm-recovered-intake", action="store_true")
    args = parser.parse_args(arguments)
    from transcription_review_agent.review.controller import ReviewController

    controller = ReviewController(
        batches_dir=args.batches_dir, reviews_dir=args.reviews_dir
    )
    if args.operation == "preflight":
        report = preflight_recovered_grok_first_pass(
            controller,
            batch_id=args.batch_id,
            document_id=args.document_id,
            preservation_dir=args.preservation_dir,
            bot_id=args.bot_id,
        )
        print(json.dumps(report, sort_keys=True))
        return 0
    if not args.confirm_recovered_intake:
        print("recovered grok intake is not authorized", file=sys.stderr)
        return 2
    status = accept_recovered_grok_first_pass(
        controller,
        authorized=True,
        batch_id=args.batch_id,
        document_id=args.document_id,
        preservation_dir=args.preservation_dir,
        bot_id=args.bot_id,
    )
    print(
        json.dumps(
            {
                "acceptance": "operator_recovered_candidate",
                "automated_collection": False,
                "providers": status.providers,  # type: ignore[attr-defined]
            },
            sort_keys=True,
        )
    )
    return 0


def _record_cli(arguments: list[str]) -> int:
    """``--confirm-uncollected-recovery`` is required before any write."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-uncollected-recovery", action="store_true")
    parser.add_argument("--preservation-dir", type=Path, required=True)
    parser.add_argument("--work-request", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--bot-id", required=True)
    parser.add_argument("--request-id", required=True)
    parser.add_argument("--sealed-image", type=Path, required=True)
    args = parser.parse_args(arguments)
    if not args.confirm_uncollected_recovery:
        print("uncollected reply recovery is not authorized", file=sys.stderr)
        return 2
    request = WorkRequest.model_validate_json(
        _read_regular(args.work_request, "work request")
    )
    metadata = _object(
        _read_regular(args.metadata, "recovery metadata"), "recovery metadata"
    )
    record = recover_uncollected_grok_reply(
        authorized=True,
        preservation_dir=args.preservation_dir,
        work_request=request,
        attempt_path=args.attempt,
        original_path=args.original,
        candidate_path=args.candidate,
        metadata=metadata,
        bot_id=args.bot_id,
        request_id=args.request_id,
        sealed_image=args.sealed_image,
    )
    print(record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
