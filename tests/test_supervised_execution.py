"""Supervised execution stays off unless this process authorizes one run.

No test starts a provider or touches the operator desktop. A synthetic
authorization is not graphical containment.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_codex_desktop import REQUEST, Scripted, _read, _request, _send_ok
from test_desktop_dispatch import _Stub, _task
from transcription_review_agent.codex_desktop.client import (
    CodexDesktopClient,
    turn_used_computer_use,
)
from transcription_review_agent.codex_desktop.execution_boundary import (
    DesktopContainmentBlocked,
    OperatorStopped,
    begin_supervised_run,
    containment_available,
    release_supervised_process_state,
    require_provider_execution,
    resume_supervised_run,
    write_emergency_stop,
)
from transcription_review_agent.codex_desktop.journal import AttemptJournal
from transcription_review_agent.codex_desktop.models import CodexStatus
from transcription_review_agent.codex_desktop.pipe import PipeCall, PipeError
from transcription_review_agent.grok_desktop.transport import (
    TransportError,
    signal_owned_grok_stop,
)
from transcription_review_agent.review.desktop_dispatch import (
    DispatchReply,
    accept_quarantined_reply,
    dispatch_challenge_batch,
    dispatch_task,
    inspect_quarantine,
    reject_quarantined_reply,
)
from transcription_review_agent.review.errors import ReviewPolicyError

pytestmark = pytest.mark.closed_desktop_containment


@pytest.fixture(autouse=True)
def _clear_supervised_process() -> None:
    release_supervised_process_state()
    yield
    release_supervised_process_state()


def _authorize(tmp_path: Path, run_id: str = "run-1"):
    return begin_supervised_run(tmp_path / "run", run_id)


def _read_with(turns: list[dict[str, object]]) -> PipeCall:
    base = _read("{}", request_id=REQUEST)
    body = json.loads(base.response["result"]["contentItems"][0]["text"])
    body["turns"] = turns
    base.response["result"]["contentItems"][0]["text"] = json.dumps(body)
    return base


def _turn(turn_id: str, *, computer_use: bool, text: str = "{}") -> dict[str, object]:
    items: list[dict[str, object]] = [
        {
            "type": "userMessage",
            "content": [{"type": "text", "text": REQUEST}],
        }
    ]
    if computer_use:
        items.append(
            {
                "type": "functionCall",
                "namespace": "mcp__cua_repl",
                "name": "js",
                "pluginId": "unified-computer-use@openai-bundled",
            }
        )
    items.append({"type": "agentMessage", "phase": "final_answer", "text": text})
    return {"id": turn_id, "status": "completed", "items": items}


def test_unattended_execution_stays_blocked(tmp_path: Path) -> None:
    assert containment_available() is False
    task = _task(tmp_path)
    stub = _Stub("request_id: {id}\n")
    record = dispatch_task(
        stub,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert record.outcome == "blocked"
    assert stub.sent == 0
    with pytest.raises(DesktopContainmentBlocked):
        require_provider_execution()


def test_supervised_authorization_is_process_and_run_scoped(tmp_path: Path) -> None:
    _authorize(tmp_path)
    require_provider_execution()
    path = tmp_path / "run" / "supervised-authorization.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["pid"] = payload["pid"] + 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(Exception, match="mismatch"):
        require_provider_execution()


def test_missing_authorization_blocks_and_stop_survives_restart(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _authorize(tmp_path, "run-7")
    write_emergency_stop(run, "operator_stop")
    task = _task(tmp_path)
    stub = _Stub("request_id: {id}\n")
    stopped = dispatch_task(
        stub,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert stopped.outcome == "operator_stopped"
    assert stub.sent == 0
    release_supervised_process_state()
    with pytest.raises(OperatorStopped):
        begin_supervised_run(run, "run-7")
    again = dispatch_task(
        stub,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert again.outcome == "blocked"
    assert stub.sent == 0
    records = dispatch_challenge_batch(
        [(stub, task)],
        preservation_dir=tmp_path / "raw-2",
        validate=lambda _raw, _request: None,
    )
    assert records[0].outcome == "blocked"
    assert stub.sent == 0


def test_resume_requires_confirmation_and_a_fresh_authorization(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _authorize(tmp_path, "run-9")
    write_emergency_stop(run, "operator_stop")
    with pytest.raises(OperatorStopped):
        resume_supervised_run(run, "run-9", confirm=False)
    resume_supervised_run(run, "run-9", confirm=True)
    assert not (run / "emergency-stop.json").is_file()
    with pytest.raises(Exception, match="unavailable"):
        require_provider_execution()
    begin_supervised_run(run, "run-9")
    require_provider_execution()


def test_computer_use_is_limited_to_the_matching_turn(tmp_path: Path) -> None:
    historical = _turn("old-turn", computer_use=True, text='{"status":"old"}')
    historical["items"] = [
        item for item in historical["items"] if item.get("type") != "userMessage"
    ]
    current = _turn("turn-1", computer_use=False, text='{"status":"ok"}')
    assert turn_used_computer_use(historical) is True
    assert turn_used_computer_use(current) is False
    _authorize(tmp_path)
    client = CodexDesktopClient(
        Scripted([_send_ok(), _read_with([historical, current])]),  # type: ignore[arg-type]
        AttemptJournal(tmp_path / "attempts.json"),
        sleeper=lambda _seconds: None,
        clock=lambda: 0,
    )
    result = client.send(_request())
    assert result.status is CodexStatus.SUCCESS
    assert result.raw_reply == '{"status":"ok"}'


def test_matching_computer_use_is_quarantined_and_not_recovered(
    tmp_path: Path,
) -> None:
    _authorize(tmp_path)
    client = CodexDesktopClient(
        Scripted(
            [
                _send_ok(),
                _read_with(
                    [
                        _turn(
                            "turn-1",
                            computer_use=True,
                            text='{"status":"PROPOSED"}',
                        )
                    ]
                ),
            ]
        ),  # type: ignore[arg-type]
        AttemptJournal(tmp_path / "attempts.json"),
        sleeper=lambda _seconds: None,
        clock=lambda: 0,
    )
    result = client.send(_request())
    assert result.status is CodexStatus.QUARANTINED
    assert result.raw_reply == '{"status":"PROPOSED"}'
    task = _task(tmp_path)
    sender = _Quarantine(result.raw_reply)
    record = dispatch_task(
        sender,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert record.outcome == "quarantined"
    assert record.installed_path is None
    assert not task.output_path.exists()
    assert (tmp_path / "run" / "emergency-stop.json").is_file()
    raw = list((tmp_path / "raw").rglob("*.raw.txt"))
    assert len(raw) == 1
    assert raw[0].read_text(encoding="utf-8") == result.raw_reply
    again = dispatch_task(
        sender,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert again.outcome == "quarantined"
    assert sender.sent == 1
    assert not task.output_path.exists()
    viewed = inspect_quarantine(tmp_path / "raw", task)
    assert viewed["reason"] == "computer_use_detected"
    assert viewed["accepted"] is False
    with pytest.raises(ReviewPolicyError):
        accept_quarantined_reply(
            task,
            preservation_dir=tmp_path / "raw",
            validate=lambda _raw, _request: None,
            confirm=False,
        )
    refused = accept_quarantined_reply(
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: "schema mismatch",
        confirm=True,
    )
    assert refused.outcome == "invalid_reply"
    assert not task.output_path.exists()
    accepted = accept_quarantined_reply(
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
        confirm=True,
    )
    assert accepted.outcome == "installed"
    assert accepted.installed_path == str(task.output_path)
    assert task.output_path.read_text(encoding="utf-8") == result.raw_reply
    assert sender.sent == 1


def test_rejection_does_not_retry(tmp_path: Path) -> None:
    _authorize(tmp_path)
    task = _task(tmp_path)
    sender = _Quarantine('{"kept":true}')
    dispatch_task(
        sender,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    rejected = reject_quarantined_reply(
        task, preservation_dir=tmp_path / "raw", confirm=True
    )
    assert rejected.outcome == "quarantined"
    assert rejected.reason == "quarantine_rejected"
    follow = dispatch_task(
        sender,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert follow.outcome == "quarantined"
    assert sender.sent == 1
    assert not task.output_path.exists()
    with pytest.raises(ReviewPolicyError):
        accept_quarantined_reply(
            task,
            preservation_dir=tmp_path / "raw",
            validate=lambda _raw, _request: None,
            confirm=True,
        )


def test_completed_reply_is_not_sent_again(tmp_path: Path) -> None:
    _authorize(tmp_path)
    task = _task(tmp_path)
    sender = _Stub("request_id: {id}\n")
    record = dispatch_task(
        sender,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert record.outcome == "installed"
    second = dispatch_task(
        sender,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert second.outcome == "installed"
    assert sender.sent == 1


def test_uncertain_codex_turn_is_not_submitted_twice(tmp_path: Path) -> None:
    _authorize(tmp_path)
    transport = Scripted([PipeError("send failed"), _read("{}")])
    client = CodexDesktopClient(
        transport,  # type: ignore[arg-type]
        AttemptJournal(tmp_path / "attempts.json"),
        sleeper=lambda _seconds: None,
        clock=lambda: 0,
    )
    first = client.send(_request())
    assert first.status is CodexStatus.UNCERTAIN
    write_emergency_stop(tmp_path / "run", "operator_stop")
    second = client.send(_request())
    assert second.status is CodexStatus.SUCCESS
    tools = [params.get("tool") for _method, params in transport.calls]
    assert tools.count("send_message_to_thread") == 1
    assert "read_thread" in tools


def test_grok_stop_signal_names_only_the_owned_evidence(tmp_path: Path) -> None:
    log = tmp_path / "grok.log"
    log.write_text("", encoding="utf-8")
    evidence = "ab" * 8
    (tmp_path / f"grok.log.run.{evidence}.json").write_text("{}", encoding="utf-8")
    assert signal_owned_grok_stop(log) == evidence
    assert (tmp_path / "grok.log.stop").read_text(encoding="utf-8") == evidence
    other = "cd" * 8
    (tmp_path / f"grok.log.run.{other}.json").write_text("{}", encoding="utf-8")
    with pytest.raises(TransportError):
        signal_owned_grok_stop(log)


class _Quarantine:
    def __init__(self, raw: str) -> None:
        self.raw = raw
        self.sent = 0

    def prepare(self, task):
        from transcription_review_agent.review.desktop_dispatch import PreparedSend

        return PreparedSend(
            request_id=task.request_id,
            message=f"request_id: {task.request_id}\n",
            attachments=(),
            mechanism="stub",
        )

    def send(self, task, prepared) -> DispatchReply:
        del task, prepared
        self.sent += 1
        return DispatchReply(
            "quarantined",
            self.raw,
            "computer_use_detected",
            {"turn_id": "turn-1"},
        )
