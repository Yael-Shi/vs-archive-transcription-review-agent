"""Operator-authorized recovery of one uncollected Grok reply."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPolicyError,
)
from transcription_review_agent.review.models import (
    CoverageReport,
    FirstPassOutput,
    LineReading,
    PageTranscription,
    TextRegion,
    WorkRequest,
)
from transcription_review_agent.review.uncollected_reply import (
    candidate_for_intake,
    recover_uncollected_grok_reply,
)

REQUEST_ID = "batch-000001.482.first_pass.r0.grok.a1"
TASK_ID = "batch-000001:482:first_pass:r0:grok:a1"
BOT_ID = "479a7046-0203-4343-a203-5b87de6a68d7"
BUNDLE = "ab" * 32


def _request() -> WorkRequest:
    return WorkRequest(
        provider="grok",
        provider_interface="GROK",
        task_id=TASK_ID,
        job_id=f"job:{TASK_ID}",
        batch_id="batch-000001",
        document_id=482,
        stage="first_pass",
        round_index=0,
        attempt=1,
        source_bundle_sha256=BUNDLE,
        output_relative_path="batch-000001/document_482/grok/output/transcription_grok.json",
        page_ids=["page_001"],
        forbidden_inputs=[],
    )


def _output(text: str, **updates: object) -> dict[str, object]:
    request = _request()
    page = PageTranscription(
        page_id="page_001",
        reading_order=1,
        diplomatic_transcription=text,
        regions=[
            TextRegion(
                region_id="r1",
                order=1,
                lines=[LineReading(line_id="r1-l1", text=text)],
            )
        ],
        unreadable_spans=[],
        alternative_readings=[],
        attention_items=[],
        coverage=CoverageReport(
            coverage_complete=True,
            unresolved_text_present=False,
            examined_region_ids=["r1"],
        ),
        cancellations=[],
        insertions=[],
        marginal_notes=[],
        inaccessible_or_ambiguous=[],
    )
    model = FirstPassOutput(
        provider=request.provider,
        provider_interface=request.provider_interface,
        task_id=request.task_id,
        job_id=request.job_id,
        batch_id=request.batch_id,
        document_id=request.document_id,
        attempt=request.attempt,
        source_bundle_sha256=request.source_bundle_sha256,
        pages=[page],
    )
    payload = model.model_dump(mode="json")
    payload.update(updates)
    return payload


def _pair(text: str = 'he said "shalom"\nnext line') -> tuple[bytes, bytes]:
    candidate = json.dumps(
        _output(text), ensure_ascii=False, separators=(",", ":")
    ).encode()
    original = candidate.decode("utf-8").replace("\\n", "\n", 1).replace('\\"', '"', 1)
    return original.encode("utf-8"), candidate


def _metadata(original: bytes, image_size: int, **updates: object) -> dict[str, object]:
    body: dict[str, object] = {
        "attachments": [
            {
                "byte_size": image_size,
                "file_name": "original.jpg",
                "path_contains_bot_id": True,
            }
        ],
        "bot_id": BOT_ID,
        "reply_entry_id": "t0s0",
        "reply_grok_request_id": "a1f1c022-55e0-4f1e-abf4-c6adeaf3e3a3",
        "reply_kind": "send-message",
        "reply_sha256": sha256_bytes(original),
        "reply_timestamp_ms": 1796044729889,
        "request_id": REQUEST_ID,
        "source_blob": "profile.blob",
        "user_content_contains_request_id": True,
        "user_entry_id": "t0u",
        "user_grok_request_id": "a1f1c022-55e0-4f1e-abf4-c6adeaf3e3a3",
        "user_timestamp_ms": 1796044696819,
    }
    body.update(updates)
    return body


def _layout(
    tmp_path: Path, original: bytes, candidate: bytes, metadata: dict[str, object]
):
    image = tmp_path / "original.jpg"
    image.write_bytes(b"\xff\xd8" + b"sealed" * 20)
    metadata["attachments"][0]["byte_size"] = image.stat().st_size  # type: ignore[index]
    metadata["reply_sha256"] = sha256_bytes(original)
    attempt = {
        "attempt": 1,
        "batch_id": "batch-000001",
        "document_id": 482,
        "evidence_sha256": [sha256_bytes(image.read_bytes())],
        "job_id": f"job:{TASK_ID}",
        "provider": "grok",
        "provider_interface": "GROK",
        "request_id": REQUEST_ID,
        "source_bundle_sha256": BUNDLE,
        "stage": "first_pass",
        "task_id": TASK_ID,
    }
    attempt_path = tmp_path / "attempt.json"
    attempt_path.write_text(json.dumps(attempt), encoding="utf-8")
    original_path = tmp_path / "reply.txt"
    candidate_path = tmp_path / "candidate.json"
    original_path.write_bytes(original)
    candidate_path.write_bytes(candidate)
    return attempt_path, original_path, candidate_path, image


def _recover(tmp_path: Path, **overrides: object) -> Path:
    original, candidate = _pair()
    metadata = _metadata(original, 0)
    attempt_path, original_path, candidate_path, image = _layout(
        tmp_path, original, candidate, metadata
    )
    values = {
        "authorized": True,
        "preservation_dir": tmp_path / "preservation",
        "work_request": _request(),
        "attempt_path": attempt_path,
        "original_path": original_path,
        "candidate_path": candidate_path,
        "metadata": metadata,
        "bot_id": BOT_ID,
        "request_id": REQUEST_ID,
        "sealed_image": image,
    }
    values.update(overrides)
    return recover_uncollected_grok_reply(**values)  # type: ignore[arg-type]


def test_recovery_keeps_original_and_candidate_distinct(tmp_path: Path) -> None:
    original, candidate = _pair()
    record_path = _recover(tmp_path)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    stored_original = record_path.with_name(
        f"{REQUEST_ID}.uncollected-original.txt"
    ).read_bytes()
    stored_candidate = record_path.with_name(
        f"{REQUEST_ID}.uncollected-candidate.json"
    ).read_bytes()
    assert stored_original == original
    assert stored_candidate == candidate
    assert stored_original != stored_candidate
    assert record["original_sha256"] == sha256_bytes(original)
    assert record["candidate_sha256"] == sha256_bytes(candidate)
    assert record["repair"] == "json_string_escapes_only"
    assert record["automated_collection"] is False
    assert record["installed"] is False
    assert record["intake_allowed"] is True
    assert not list((tmp_path / "preservation").rglob("*.raw.txt"))
    assert not list((tmp_path / "preservation").rglob("*.verified.json"))


def test_wrong_bot_or_request_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ReviewIntegrityError, match="bot id"):
        _recover(tmp_path, bot_id="00000000-0000-0000-0000-000000000000")
    with pytest.raises(ReviewIntegrityError, match="request id"):
        _recover(tmp_path, request_id="batch-000001.482.first_pass.r0.grok.a2")
    assert not (tmp_path / "preservation").exists()


def test_altered_original_bytes_are_rejected(tmp_path: Path) -> None:
    original, candidate = _pair()
    metadata = _metadata(original, 0)
    attempt_path, original_path, candidate_path, image = _layout(
        tmp_path, original + b" ", candidate, metadata
    )
    metadata["reply_sha256"] = sha256_bytes(original)
    with pytest.raises(ReviewIntegrityError, match="known digest"):
        recover_uncollected_grok_reply(
            authorized=True,
            preservation_dir=tmp_path / "preservation",
            work_request=_request(),
            attempt_path=attempt_path,
            original_path=original_path,
            candidate_path=candidate_path,
            metadata=metadata,
            bot_id=BOT_ID,
            request_id=REQUEST_ID,
            sealed_image=image,
        )


def test_invalid_schema_or_identity_is_rejected(tmp_path: Path) -> None:
    broken = b'{"provider":"grok","note":"a"b"}'
    repaired = b'{"provider":"grok","note":"a\\"b"}'
    metadata = _metadata(broken, 0)
    attempt_path, original_path, candidate_path, image = _layout(
        tmp_path, broken, repaired, metadata
    )
    with pytest.raises(ReviewIntegrityError, match="schema"):
        recover_uncollected_grok_reply(
            authorized=True,
            preservation_dir=tmp_path / "preservation",
            work_request=_request(),
            attempt_path=attempt_path,
            original_path=original_path,
            candidate_path=candidate_path,
            metadata=metadata,
            bot_id=BOT_ID,
            request_id=REQUEST_ID,
            sealed_image=image,
        )
    original, candidate = _pair()
    payload = json.loads(candidate)
    payload["document_id"] = 999
    changed = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    source = (
        changed.decode("utf-8").replace("\\n", "\n", 1).replace('\\"', '"', 1).encode()
    )
    metadata = _metadata(source, 0)
    attempt_path, original_path, candidate_path, image = _layout(
        tmp_path, source, changed, metadata
    )
    with pytest.raises(ReviewIntegrityError, match="published task"):
        recover_uncollected_grok_reply(
            authorized=True,
            preservation_dir=tmp_path / "preservation",
            work_request=_request(),
            attempt_path=attempt_path,
            original_path=original_path,
            candidate_path=candidate_path,
            metadata=metadata,
            bot_id=BOT_ID,
            request_id=REQUEST_ID,
            sealed_image=image,
        )
    assert not (tmp_path / "preservation").exists()


def test_content_change_beyond_string_escapes_is_rejected(tmp_path: Path) -> None:
    original, candidate = _pair()
    candidate = candidate.replace(b"next line", b"next lime")
    metadata = _metadata(original, 0)
    attempt_path, original_path, candidate_path, image = _layout(
        tmp_path, original, candidate, metadata
    )
    with pytest.raises(ReviewIntegrityError, match="string escapes"):
        recover_uncollected_grok_reply(
            authorized=True,
            preservation_dir=tmp_path / "preservation",
            work_request=_request(),
            attempt_path=attempt_path,
            original_path=original_path,
            candidate_path=candidate_path,
            metadata=metadata,
            bot_id=BOT_ID,
            request_id=REQUEST_ID,
            sealed_image=image,
        )


def test_existing_record_is_not_overwritten(tmp_path: Path) -> None:
    first = _recover(tmp_path)
    digest = sha256_bytes(first.read_bytes())
    with pytest.raises(ReviewIntegrityError, match="existing recovery"):
        _recover(tmp_path)
    assert sha256_bytes(first.read_bytes()) == digest


def test_recovery_does_not_send_and_leaves_the_attempt(tmp_path: Path) -> None:
    original, candidate = _pair()
    metadata = _metadata(original, 0)
    attempt_path, _, _, _ = _layout(tmp_path, original, candidate, metadata)
    before = attempt_path.read_bytes()
    _recover(tmp_path)
    assert attempt_path.read_bytes() == before
    source = (
        Path(__file__).resolve().parents[1]
        / "src/transcription_review_agent/review/uncollected_reply.py"
    )
    assert "exchange(" not in source.read_text(encoding="utf-8")


def test_recovery_record_survives_a_reread(tmp_path: Path) -> None:
    record_path = _recover(tmp_path)
    again = json.loads(record_path.read_bytes())
    assert again["request_id"] == REQUEST_ID
    assert again["bot_id"] == BOT_ID
    assert again["dispatch_attempt_unchanged"] is True
    body = candidate_for_intake(record_path)
    assert sha256_bytes(body) == again["candidate_sha256"]


def test_intake_reads_the_candidate_only_after_recovery(tmp_path: Path) -> None:
    missing = tmp_path / "missing.uncollected-recovery.json"
    with pytest.raises(ReviewIntegrityError):
        candidate_for_intake(missing)
    record_path = _recover(tmp_path)
    body = candidate_for_intake(record_path)
    from transcription_review_agent.review.desktop_result_intake import _assess

    assert _assess(body, _request()) == (True, True, None)
    assert not list(tmp_path.rglob("transcription_grok.json"))


def test_authorization_is_required(tmp_path: Path) -> None:
    with pytest.raises(ReviewPolicyError, match="not authorized"):
        _recover(tmp_path, authorized=False)
    assert not (tmp_path / "preservation").exists()
