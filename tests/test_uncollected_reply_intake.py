"""Controller intake of one operator-recovered Grok first pass."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.review.desktop_dispatch import transport_request_id
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPolicyError,
)
from transcription_review_agent.review.uncollected_reply import (
    accept_recovered_grok_first_pass,
    preflight_recovered_grok_first_pass,
    recover_uncollected_grok_reply,
)
from test_desktop_e2e import (
    BATCH_ID,
    DOCUMENT_ID,
    _accept,
    _controller,
    _fixture,
    _register,
)

BOT_ID = "479a7046-0203-4343-a203-5b87de6a68d7"
GROK_TEXT = 'he said "shalom"\nnext line'


def _recovery(tmp_path: Path, controller, text: str = GROK_TEXT) -> Path:
    registered = _register(tmp_path, controller)
    request = registered.work_requests[1]
    image = registered.queue.grok.image_path
    candidate = _fixture(request, text)
    original = (
        candidate.decode("utf-8").replace("\\n", "\n", 1).replace('\\"', '"', 1)
    ).encode("utf-8")
    request_id = transport_request_id(request.task_id)
    attempt = {
        "attempt": request.attempt,
        "batch_id": request.batch_id,
        "document_id": request.document_id,
        "evidence_sha256": [sha256_bytes(image.read_bytes())],
        "job_id": request.job_id,
        "provider": "grok",
        "provider_interface": "GROK",
        "request_id": request_id,
        "source_bundle_sha256": request.source_bundle_sha256,
        "stage": "first_pass",
        "task_id": request.task_id,
    }
    attempt_path = tmp_path / "attempt.json"
    attempt_path.write_text(json.dumps(attempt), encoding="utf-8")
    original_path = tmp_path / "original.txt"
    candidate_path = tmp_path / "candidate.json"
    original_path.write_bytes(original)
    candidate_path.write_bytes(candidate)
    metadata = {
        "attachments": [
            {
                "byte_size": image.stat().st_size,
                "file_name": "original.jpg",
                "path_contains_bot_id": True,
            }
        ],
        "bot_id": BOT_ID,
        "reply_grok_request_id": "a1f1c022-55e0-4f1e-abf4-c6adeaf3e3a3",
        "reply_kind": "send-message",
        "reply_sha256": sha256_bytes(original),
        "request_id": request_id,
        "user_content_contains_request_id": True,
        "user_grok_request_id": "a1f1c022-55e0-4f1e-abf4-c6adeaf3e3a3",
    }
    preservation = tmp_path / "preservation"
    record = recover_uncollected_grok_reply(
        authorized=True,
        preservation_dir=preservation,
        work_request=request,
        attempt_path=attempt_path,
        original_path=original_path,
        candidate_path=candidate_path,
        metadata=metadata,
        bot_id=BOT_ID,
        request_id=request_id,
        sealed_image=image,
    )
    stored_attempt = record.with_name(f"{request_id}.attempt.json")
    stored_attempt.write_bytes(attempt_path.read_bytes())
    return record


def _accept_grok(tmp_path: Path, controller, **overrides: object):
    values = {
        "authorized": True,
        "batch_id": BATCH_ID,
        "document_id": DOCUMENT_ID,
        "preservation_dir": tmp_path / "preservation",
        "bot_id": BOT_ID,
    }
    values.update(overrides)
    return accept_recovered_grok_first_pass(controller, **values)  # type: ignore[arg-type]


def test_valid_recovery_is_accepted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_send(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("provider send")

    monkeypatch.setattr(
        "transcription_review_agent.review.desktop_dispatch.dispatch_task", fail_send
    )
    controller, _image = _controller(tmp_path)
    record = _recovery(tmp_path, controller)
    attempt = record.with_name(
        record.name.replace(".uncollected-recovery.json", ".attempt.json")
    )
    before = attempt.read_bytes()
    images = [path.read_bytes() for path in (tmp_path / "mnt").rglob("original.png")]
    report = preflight_recovered_grok_first_pass(
        controller,
        batch_id=BATCH_ID,
        document_id=DOCUMENT_ID,
        preservation_dir=tmp_path / "preservation",
        bot_id=BOT_ID,
    )
    assert report["ready_to_accept"] is True
    assert report["writes"] is False
    status = _accept_grok(tmp_path, controller)
    assert status.providers["grok"] == "SUCCEEDED"  # type: ignore[attr-defined]
    assert status.providers["gpt"] == "AWAITING_MANUAL_DISPATCH"  # type: ignore[attr-defined]
    assert attempt.read_bytes() == before
    assert [
        path.read_bytes() for path in (tmp_path / "mnt").rglob("original.png")
    ] == images
    assert record.read_bytes()
    intake = json.loads(
        record.with_name(record.name.replace("recovery.json", "intake.json")).read_text(
            encoding="utf-8"
        )
    )
    assert intake["acceptance"] == "operator_recovered_candidate"
    assert intake["automated_collection"] is False
    assert intake["dispatch_collection"] == "not_collected"
    assert not list((tmp_path / "preservation").rglob("*.raw.txt"))
    assert not list((tmp_path / "preservation").rglob("*.verified.json"))
    assert status.challenge_rounds == 0  # type: ignore[attr-defined]
    sequence = status.ledger_sequence  # type: ignore[attr-defined]
    again = _accept_grok(tmp_path, controller)
    assert again.ledger_sequence == sequence  # type: ignore[attr-defined]
    restarted = type(controller)(
        batches_dir=tmp_path / "batches",
        reviews_dir=tmp_path / "reviews",
        clock=controller.clock,
    )
    held = _accept_grok(tmp_path, restarted)
    assert held.ledger_sequence == sequence  # type: ignore[attr-defined]
    assert held.providers["grok"] == "SUCCEEDED"  # type: ignore[attr-defined]


def test_modified_recovery_is_rejected(tmp_path: Path) -> None:
    controller, _image = _controller(tmp_path)
    record = _recovery(tmp_path, controller)
    candidate = record.with_name(record.name.replace("recovery.json", "candidate.json"))
    saved = candidate.read_bytes()
    candidate.write_bytes(saved.replace(b"next line", b"next lime"))
    with pytest.raises(
        ReviewIntegrityError, match="does not match the recovery record"
    ):
        _accept_grok(tmp_path, controller)
    candidate.write_bytes(saved)
    body = json.loads(record.read_text(encoding="utf-8"))
    body["bot_id"] = "00000000-0000-0000-0000-000000000000"
    record.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ReviewIntegrityError, match="published task"):
        _accept_grok(tmp_path, controller)
    status = controller.status(BATCH_ID, DOCUMENT_ID)
    assert status.providers["grok"] == "AWAITING_MANUAL_DISPATCH"
    assert not list((tmp_path / "reviews").rglob("transcription_grok.json"))


def test_one_first_pass_does_not_start_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_send(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("provider send")

    monkeypatch.setattr(
        "transcription_review_agent.review.document_run._dispatch_challenge", fail_send
    )
    controller, _image = _controller(tmp_path)
    _recovery(tmp_path, controller)
    _accept_grok(tmp_path, controller)
    with pytest.raises(ReviewPolicyError, match="two provider results"):
        controller.compare(BATCH_ID, DOCUMENT_ID)
    status = controller.status(BATCH_ID, DOCUMENT_ID)
    assert status.providers == {
        "gpt": "AWAITING_MANUAL_DISPATCH",
        "grok": "SUCCEEDED",
    }
    assert status.challenge_rounds == 0
    assert not list((tmp_path / "reviews").rglob("challenge_round_*"))


def test_comparison_reads_the_recovered_result(tmp_path: Path) -> None:
    controller, _image = _controller(tmp_path)
    registered = _register(tmp_path, controller)
    registered.queue.gpt.result_path.write_bytes(
        _fixture(registered.work_requests[0], "BLUE HARBOR OPENS AT 42")
    )
    _recovery(tmp_path, controller, text='he said "shalom"\nnext line')
    accepted_gpt = _accept(tmp_path, controller)
    assert accepted_gpt.providers["gpt"] == "SUCCEEDED"
    assert accepted_gpt.providers["grok"] == "AWAITING_MANUAL_DISPATCH"
    _accept_grok(tmp_path, controller)
    comparison = controller.compare(BATCH_ID, DOCUMENT_ID)
    rendered = json.dumps(comparison.model_dump(mode="json"))
    assert "next line" in rendered
    assert controller.status(BATCH_ID, DOCUMENT_ID).challenge_rounds == 0


def test_authorization_is_required_for_intake(tmp_path: Path) -> None:
    controller, _image = _controller(tmp_path)
    _recovery(tmp_path, controller)
    with pytest.raises(ReviewPolicyError, match="not authorized"):
        _accept_grok(tmp_path, controller, authorized=False)
    assert controller.status(BATCH_ID, DOCUMENT_ID).providers["grok"] == (
        "AWAITING_MANUAL_DISPATCH"
    )
