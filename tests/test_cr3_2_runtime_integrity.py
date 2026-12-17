"""CR3.2 regressions for the three remaining integrity edges.

Synthetic fixtures only. No desktop application is launched.
"""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from test_cr3_1_runtime_integrity import (
    _Quarantine,
    _json_object,
    _marker,
    _preservation,
    _task,
)
from transcription_review_agent.codex_desktop.execution_boundary import (
    OperatorStopped,
    begin_supervised_run,
    release_supervised_process_state,
    require_provider_execution,
    resume_supervised_run,
    supervised_authorization_active,
    write_emergency_stop,
)
from transcription_review_agent.grok_desktop.create_bot import (
    BotCreationJournal,
    BotCreationRequest,
    GrokBotCreator,
)
from transcription_review_agent.grok_desktop.registry import ResourceRegistry
from transcription_review_agent.review.desktop_dispatch import (
    ReviewIntegrityError,
    accept_quarantined_reply,
    dispatch_task,
)

_IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}

_BOUNDARY = "transcription_review_agent.codex_desktop.execution_boundary"


def _bot(request_id: str, name: str) -> BotCreationRequest:
    return BotCreationRequest(
        request_id=request_id,
        bot_name=name,
        source_document_id="482",
    )


def test_reconciliation_keeps_an_independently_reserved_request(tmp_path: Path) -> None:
    path = tmp_path / "grok-bot-creation.json"
    first = BotCreationJournal(path)
    second = BotCreationJournal(path)
    request_a = _bot("bot-a", "Pilot Bot A")
    request_b = _bot("bot-b", "Pilot Bot B")
    with first.exclusive():
        first.reserve(request_a)
    with second.exclusive():
        second.reserve(request_b)
    reconciled = first.reconcile_unestablished(
        request_a, rationale="operator saw no submit"
    )
    assert reconciled.reason == "operator_reconciled_presubmission"
    stored = json.loads(path.read_text(encoding="utf-8"))["attempts"]
    assert set(stored) == {"bot-a", "bot-b"}
    assert stored["bot-b"]["reason"] == "creation_started"
    assert stored["bot-b"]["submission"] == "unestablished"
    assert stored["bot-a"]["detail"] == "operator saw no submit"
    replay = GrokBotCreator(
        open_session=lambda: (_ for _ in ()).throw(AssertionError("session opened")),
        journal=BotCreationJournal(path),
        registry=ResourceRegistry(tmp_path / "ownership.json"),
        sleeper=lambda _seconds: None,
        roster_timeout=0.0,
        preflight_timeout=0.0,
    ).create(request_b)
    assert replay.replayed is True
    assert replay.agent_id == ""
    assert replay.reason == "creation_started"
    reopened = json.loads(path.read_text(encoding="utf-8"))["attempts"]
    assert reopened["bot-b"]["agent_id"] == ""
    assert reopened["bot-a"]["reason"] == "operator_reconciled_presubmission"


def test_stale_supervised_start_does_not_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    original = __import__(
        "transcription_review_agent.codex_desktop.execution_boundary",
        fromlist=["_write_json"],
    )._write_json

    def publish(path: Path, payload: dict[str, object]) -> None:
        if path.name == "supervised-authorization.json":
            resume = run / "supervised-resume.json"
            resume.parent.mkdir(parents=True, exist_ok=True)
            resume.write_text(
                json.dumps(
                    {
                        "schema_version": "desktop-supervised-resume-v1",
                        "run_id": "run-1",
                        "confirmed": True,
                        "dispatches": False,
                        "control_epoch": 1,
                    }
                ),
                encoding="utf-8",
            )
        original(path, payload)

    monkeypatch.setattr(_BOUNDARY + "._write_json", publish)
    with pytest.raises(OperatorStopped, match="invalidated"):
        begin_supervised_run(run, "run-1")
    assert supervised_authorization_active() is False
    assert not (run / "supervised-authorization.json").exists()


def test_competing_resume_keeps_a_start_authorized_after_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    begin_supervised_run(run, "run-1")
    write_emergency_stop(run, "observed")
    entered = threading.Event()
    release = threading.Event()
    calls = {"count": 0}

    def pause(run_dir: Path, stop_id: str) -> None:
        del run_dir, stop_id
        calls["count"] += 1
        if calls["count"] == 1:
            entered.set()
            assert release.wait(5)

    monkeypatch.setattr(_BOUNDARY + "._resume_observed_stop", pause)
    errors: list[BaseException] = []

    def stale() -> None:
        try:
            resume_supervised_run(run, "run-1", confirm=True)
        except BaseException as exc:  # noqa: BLE001 - the thread must report it
            errors.append(exc)

    worker = threading.Thread(target=stale)
    worker.start()
    assert entered.wait(5)
    resume_supervised_run(run, "run-1", confirm=True)
    try:
        fresh = begin_supervised_run(run, "run-2")
        assert supervised_authorization_active() is True
        release.set()
        worker.join(5)
        assert not worker.is_alive()
        assert errors == []
        assert supervised_authorization_active() is True
        payload = json.loads(
            (run / "supervised-authorization.json").read_text(encoding="utf-8")
        )
        assert payload["token"] == fresh.token
        assert payload["run_id"] == "run-2"
    finally:
        release.set()
        worker.join(5)
        release_supervised_process_state()


def test_stale_resume_does_not_drop_a_later_authorization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    begin_supervised_run(run, "run-1")
    write_emergency_stop(run, "observed")
    entered = threading.Event()
    release = threading.Event()
    calls = {"count": 0}

    def pause(run_dir: Path, stop_id: str) -> None:
        del run_dir, stop_id
        calls["count"] += 1
        if calls["count"] == 1:
            entered.set()
            assert release.wait(5)

    errors: list[BaseException] = []

    def stale() -> None:
        try:
            resume_supervised_run(run, "run-1", confirm=True)
        except OperatorStopped as exc:
            errors.append(exc)

    monkeypatch.setattr(_BOUNDARY + "._resume_observed_stop", pause)
    worker = threading.Thread(target=stale)
    worker.start()
    assert entered.wait(5)
    resume_supervised_run(run, "run-1", confirm=True)
    begin_supervised_run(run, "run-2")
    write_emergency_stop(run, "later")
    saved = (run / "supervised-authorization.json").read_bytes()
    release.set()
    worker.join(5)
    assert not worker.is_alive()
    assert len(errors) == 1
    assert "newer emergency stop" in str(errors[0])
    assert (run / "supervised-authorization.json").read_bytes() == saved
    stopped = json.loads((run / "emergency-stop.json").read_text(encoding="utf-8"))
    assert stopped["reason"] == "later"
    release_supervised_process_state()
    with pytest.raises(OperatorStopped):
        begin_supervised_run(run, "run-3")
    resume_supervised_run(run, "run-3", confirm=True)
    begin_supervised_run(run, "run-3")
    try:
        require_provider_execution()
    finally:
        release_supervised_process_state()


def test_new_supervised_start_after_resume_is_authorized(tmp_path: Path) -> None:
    run = tmp_path / "run"
    begin_supervised_run(run, "run-1")
    write_emergency_stop(run, "operator")
    resume_supervised_run(run, "run-1", confirm=True)
    assert supervised_authorization_active() is False
    begin_supervised_run(run, "run-2")
    try:
        require_provider_execution()
        assert supervised_authorization_active() is True
    finally:
        release_supervised_process_state()


def _acceptance(root: Path, task: object) -> Path:
    _marker_path, _raw, acceptance = _marker(root, task)  # type: ignore[arg-type]
    return acceptance


def _image(task: object) -> Path:
    directory = task.task_dir  # type: ignore[attr-defined]
    return next(path for path in directory.rglob("*") if path.suffix.lower() in _IMAGES)


def test_mismatched_attempt_evidence_is_not_accepted(tmp_path: Path) -> None:
    task = _task(tmp_path)
    root = _preservation(task, tmp_path / "raw")
    acceptance = _acceptance(root, task)
    attempt = acceptance.with_name(f"{task.request_id}.attempt.json")
    body = json.loads(attempt.read_text(encoding="utf-8"))
    body["evidence_sha256"] = ["ab" * 32]
    attempt.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ReviewIntegrityError, match="attempt"):
        accept_quarantined_reply(
            task, preservation_dir=root, validate=_json_object, confirm=True
        )
    assert not acceptance.exists()
    assert not task.output_path.exists()


def test_changed_task_evidence_digest_is_not_accepted(tmp_path: Path) -> None:
    task = _task(tmp_path)
    root = _preservation(task, tmp_path / "raw")
    acceptance = _acceptance(root, task)
    changed = replace(task, evidence_sha256=("cd" * 32,))
    with pytest.raises(ReviewIntegrityError, match="attempt"):
        accept_quarantined_reply(
            changed, preservation_dir=root, validate=_json_object, confirm=True
        )
    assert not acceptance.exists()
    assert not task.output_path.exists()


def test_corrupt_evidence_bytes_are_not_accepted(tmp_path: Path) -> None:
    task = _task(tmp_path)
    root = _preservation(task, tmp_path / "raw")
    acceptance = _acceptance(root, task)
    image = _image(task)
    image.write_bytes(image.read_bytes() + b"\x00")
    with pytest.raises(ReviewIntegrityError, match="sealed image"):
        accept_quarantined_reply(
            task, preservation_dir=root, validate=_json_object, confirm=True
        )
    assert not acceptance.exists()
    assert not task.output_path.exists()


def test_inconsistent_verification_is_not_accepted(tmp_path: Path) -> None:
    task = _task(tmp_path)
    root = _preservation(task, tmp_path / "raw")
    acceptance = _acceptance(root, task)
    verified = acceptance.with_name(f"{task.request_id}.verified.json")
    verified.write_text(
        json.dumps(
            {
                "schema_version": "desktop-dispatch-post-send-verified-v1",
                "raw_reply_sha256": "ab" * 32,
                "post_send_evidence_verified": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ReviewIntegrityError, match="verification"):
        accept_quarantined_reply(
            task, preservation_dir=root, validate=_json_object, confirm=True
        )
    assert not acceptance.exists()
    assert not task.output_path.exists()


def test_accepted_reuse_rejects_inconsistent_verification(tmp_path: Path) -> None:
    task = _task(tmp_path)
    root = _preservation(task, tmp_path / "raw")
    installed = accept_quarantined_reply(
        task, preservation_dir=root, validate=_json_object, confirm=True
    )
    assert installed.outcome == "installed"
    acceptance = _acceptance(root, task)
    verified = acceptance.with_name(f"{task.request_id}.verified.json")
    body = json.loads(verified.read_text(encoding="utf-8"))
    body["evidence_sha256"] = ["ab" * 32]
    verified.write_text(json.dumps(body), encoding="utf-8")
    task.output_path.unlink()
    with pytest.raises(ReviewIntegrityError, match="verification"):
        dispatch_task(
            _Quarantine(),
            task,
            preservation_dir=root,
            validate=_json_object,
        )
    assert not task.output_path.exists()
    assert acceptance.is_file()
    assert acceptance.read_text(encoding="utf-8").count('"confirmed"') == 1
