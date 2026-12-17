"""CR3.1 regressions for journal completion, emergency stop, quarantine, and replay.

Synthetic fixtures only. No desktop application is launched.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from test_codex_desktop import Scripted, _read
from test_cr3_runtime_integrity import _staged
from test_desktop_dispatch import _Stub, _queue_document, _rig, _task
from test_review_workflow import BATCH_ID
from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.codex_desktop.client import (
    CodexDesktopClient,
    CodexProtocolError,
)
from transcription_review_agent.codex_desktop.execution_boundary import (
    OperatorStopped,
    begin_supervised_run,
    emergency_stop_active,
    release_supervised_process_state,
    resume_supervised_run,
    write_emergency_stop,
)
from transcription_review_agent.codex_desktop.journal import AttemptJournal
from transcription_review_agent.codex_desktop.pipe import PipeError
from transcription_review_agent.codex_desktop.thread_create import (
    CodexThreadCreator,
    ThreadCreationJournal,
    ThreadCreationRequest,
    ThreadCreationResult,
    bootstrap_prompt,
)
from transcription_review_agent.desktop_orchestration.senders import (
    CodexDesktopSender,
)
from transcription_review_agent.grok_desktop.adapter import GrokDesktopAdapter
from transcription_review_agent.grok_desktop.create_bot import (
    BotCreationJournal,
    BotCreationRequest,
    BotCreationResult,
    GrokBotCreator,
)
from transcription_review_agent.grok_desktop.models import (
    ExchangeRequest,
    ExchangeResult,
    ExchangeStatus,
)
from transcription_review_agent.grok_desktop.registry import ResourceRegistry
from transcription_review_agent.review.desktop_dispatch import (
    DispatchReply,
    DispatchTask,
    PreparedSend,
    accept_quarantined_reply,
    dispatch_task,
    reject_quarantined_reply,
)
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPolicyError,
)
from transcription_review_agent.review.runtime import ReviewStore

_ORIGINAL = b'{"kept": true}'
_MODIFIED = b'{"kept": false}'


def _json_object(raw: bytes, _request: object) -> str | None:
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return "not json"
    if not isinstance(body, dict):
        return "not an object"
    return None


class _Quarantine:
    def __init__(self, raw: bytes = _ORIGINAL) -> None:
        self.raw = raw.decode("utf-8")
        self.sent = 0

    def prepare(self, task: DispatchTask) -> PreparedSend:
        return PreparedSend(
            request_id=task.request_id,
            message=f"request_id: {task.request_id}\n",
            attachments=(),
            mechanism="stub",
        )

    def send(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
        del task, prepared
        self.sent += 1
        return DispatchReply(
            "quarantined", self.raw, "computer_use_detected", {"turn_id": "turn-1"}
        )


class _Counting:
    def __init__(self, reply: DispatchReply | None = None) -> None:
        self.sent = 0
        self.recovered = 0
        self.reply = reply or DispatchReply("uncertain", "", "send_uncertain", {})

    def prepare(self, task: DispatchTask) -> PreparedSend:
        return PreparedSend(
            request_id=task.request_id,
            message=f"request_id: {task.request_id}\n",
            attachments=(),
            mechanism="stub",
        )

    def send(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
        del task, prepared
        self.sent += 1
        return self.reply


class _Boom:
    def call(self, method: str, params: dict[str, object], *, timeout_s: float):
        del method, params, timeout_s
        raise AssertionError("creation was submitted")


def _creation(request_id: str) -> ThreadCreationRequest:
    return ThreadCreationRequest(
        request_id=request_id,
        title="Doc",
        prompt=bootstrap_prompt(
            request_id=request_id, batch_id="batch-000001", document_id=7
        ),
        source_thread_id="bootstrap-source",
    )


def _ready(request_id: str, thread_id: str) -> ThreadCreationResult:
    return ThreadCreationResult(
        status="ready",
        request_id=request_id,
        thread_id=thread_id,
        host_id="local",
        reason="created",
        sent=True,
        ownership_evidence=thread_id,
    )


def _bot(request_id: str, name: str) -> BotCreationRequest:
    return BotCreationRequest(
        request_id=request_id,
        bot_name=name,
        source_document_id="batch-000001.7",
    )


def _bot_ready(request_id: str, name: str, agent_id: str) -> BotCreationResult:
    return BotCreationResult(
        status="ready",
        request_id=request_id,
        agent_id=agent_id,
        bot_name=name,
        reason="created",
        sent=True,
        ownership_evidence=agent_id,
    )


def _gpt_task(tmp_path: Path) -> DispatchTask:
    rig = _rig(tmp_path)
    queue = _queue_document(tmp_path)
    request = rig.models.requests["gpt"]
    directory = queue / "gpt"
    image = next(directory.glob("original.*"))
    return DispatchTask(
        request=request,
        task_dir=directory,
        windows_task_dir="D:\\q\\gpt",
        output_path=directory / "output" / "transcription_gpt.json",
        packet_dir=tmp_path / "packets",
        windows_packet_dir="D:\\packets",
        evidence_sha256=(sha256_bytes(image.read_bytes()),),
        forbidden_texts=(str(queue / "grok"), "D:\\q\\grok"),
    )


def _preservation(task: DispatchTask, root: Path) -> Path:
    dispatch_task(
        _Quarantine(),
        task,
        preservation_dir=root,
        validate=_json_object,
    )
    return root


def _marker(root: Path, task: DispatchTask) -> tuple[Path, Path, Path]:
    directory = next(root.rglob("*.quarantine.json")).parent
    stem = task.request_id
    return (
        directory / f"{stem}.quarantine.json",
        directory / f"{stem}.raw.txt",
        directory / f"{stem}.acceptance.json",
    )


def test_codex_completion_keeps_an_independently_reserved_request(
    tmp_path: Path,
) -> None:
    path = tmp_path / "threads.json"
    first = ThreadCreationJournal(path)
    second = ThreadCreationJournal(path)
    request_a = _creation("create.a")
    request_b = _creation("create.b")
    with first.exclusive():
        assert first.begin(request_a) is None
        first.reserve(request_a)
    with second.exclusive():
        assert second.begin(request_b) is None
        second.reserve(request_b)
    first.finish(_ready("create.a", "thread-a"))
    stored = json.loads(path.read_text(encoding="utf-8"))["attempts"]
    assert set(stored) == {"create.a", "create.b"}
    assert stored["create.b"]["reason"] == "creation_started"
    replay = CodexThreadCreator(_Boom(), ThreadCreationJournal(path)).create(request_b)  # type: ignore[arg-type]
    assert replay.replayed is True
    assert replay.thread_id == ""
    second.finish(_ready("create.b", "thread-b"))
    completed = _ready("create.a", "thread-a")
    before = path.read_bytes()
    first.finish(completed)
    assert path.read_bytes() == before
    with pytest.raises(CodexProtocolError, match="conflicts"):
        first.finish(_ready("create.a", "thread-other"))
    assert path.read_bytes() == before
    reopened = json.loads(ThreadCreationJournal(path).path.read_text(encoding="utf-8"))
    attempts = reopened["attempts"]
    assert attempts["create.a"]["thread_id"] == "thread-a"
    assert attempts["create.b"]["thread_id"] == "thread-b"


def test_grok_completion_keeps_an_independently_reserved_request(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bots.json"
    first = BotCreationJournal(path)
    second = BotCreationJournal(path)
    request_a = _bot("bot-a", "Pilot Bot A")
    request_b = _bot("bot-b", "Pilot Bot B")
    with first.exclusive():
        assert first.begin(request_a) is None
        first.reserve(request_a)
    with second.exclusive():
        assert second.begin(request_b) is None
        second.reserve(request_b)
    first.finish(_bot_ready("bot-a", "Pilot Bot A", "agent-a"))
    stored = json.loads(path.read_text(encoding="utf-8"))["attempts"]
    assert stored["bot-b"]["reason"] == "creation_started"

    def open_session() -> object:
        raise AssertionError("session opened")

    replay = GrokBotCreator(
        open_session=open_session,
        journal=BotCreationJournal(path),
        registry=ResourceRegistry(tmp_path / "registry.json"),
    ).create(request_b)
    assert replay.replayed is True
    assert replay.agent_id == ""
    second.finish(_bot_ready("bot-b", "Pilot Bot B", "agent-b"))
    before = path.read_bytes()
    second.finish(_bot_ready("bot-b", "Pilot Bot B", "agent-b"))
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="conflicts"):
        second.finish(_bot_ready("bot-b", "Pilot Bot B", "agent-other"))
    assert path.read_bytes() == before
    reopened = json.loads(path.read_text(encoding="utf-8"))["attempts"]
    assert reopened["bot-a"]["agent_id"] == "agent-a"
    assert reopened["bot-b"]["agent_id"] == "agent-b"


def test_resume_clears_only_the_observed_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    begin_supervised_run(run, "run-1")
    try:
        write_emergency_stop(run, "first")
        first_id = json.loads(
            (run / "emergency-stop.json").read_text(encoding="utf-8")
        )["stop_id"]
        resume_supervised_run(run, "run-1", confirm=True)
        assert not emergency_stop_active(run)
        begin_supervised_run(run, "run-2")
        write_emergency_stop(run, "first")
        observed = json.loads(
            (run / "emergency-stop.json").read_text(encoding="utf-8")
        )["stop_id"]

        def publish_newer(run_dir: Path, stop_id: str) -> None:
            assert stop_id == observed
            write_emergency_stop(run_dir, "newer")

        monkeypatch.setattr(
            "transcription_review_agent.codex_desktop.execution_boundary"
            "._resume_observed_stop",
            publish_newer,
        )
        with pytest.raises(OperatorStopped, match="newer emergency stop"):
            resume_supervised_run(run, "run-2", confirm=True)
        body = json.loads((run / "emergency-stop.json").read_text(encoding="utf-8"))
        assert body["reason"] == "newer"
        assert body["stop_id"] != first_id
        assert body["stop_id"] != observed
        assert not (run / "supervised-authorization.json").exists()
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
        assert emergency_stop_active(run)
    finally:
        release_supervised_process_state()


def test_emergency_stop_completes_while_send_is_blocked(tmp_path: Path) -> None:
    run = tmp_path / "run"
    begin_supervised_run(run, "run-1")
    started = threading.Event()
    release = threading.Event()

    class Blocking(_Counting):
        def send(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
            del task, prepared
            self.sent += 1
            started.set()
            assert release.wait(5)
            return DispatchReply("reply", "{}", "", {})

    sender = Blocking()
    task = _task(tmp_path)
    worker = threading.Thread(
        target=dispatch_task,
        kwargs={
            "sender": sender,
            "task": task,
            "preservation_dir": tmp_path / "raw",
            "validate": lambda _raw, _request: None,
        },
    )
    try:
        worker.start()
        assert started.wait(5)
        write_emergency_stop(run, "during-send")
        assert emergency_stop_active(run)
        release.set()
        worker.join(5)
        assert not worker.is_alive()
        follow = dispatch_task(
            sender,
            _staged(task, "first_pass", "later"),
            preservation_dir=tmp_path / "raw-later",
            validate=lambda _raw, _request: None,
        )
        assert follow.outcome == "operator_stopped"
        assert sender.sent == 1
    finally:
        release.set()
        release_supervised_process_state()


def test_stop_and_resume_do_not_deadlock(tmp_path: Path) -> None:
    run = tmp_path / "run"
    begin_supervised_run(run, "run-1")
    write_emergency_stop(run, "first")
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def stop() -> None:
        barrier.wait()
        write_emergency_stop(run, "racing")

    def resume() -> None:
        barrier.wait()
        try:
            resume_supervised_run(run, "run-1", confirm=True)
        except OperatorStopped as exc:
            errors.append(exc)

    try:
        workers = [threading.Thread(target=stop), threading.Thread(target=resume)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(5)
            assert not worker.is_alive()
        write_emergency_stop(run, "after")
        assert emergency_stop_active(run)
    finally:
        release_supervised_process_state()


def test_unchanged_quarantine_can_be_accepted(tmp_path: Path) -> None:
    task = _task(tmp_path)
    root = _preservation(task, tmp_path / "raw")
    accepted = accept_quarantined_reply(
        task, preservation_dir=root, validate=_json_object, confirm=True
    )
    assert accepted.outcome == "installed"
    assert task.output_path.read_bytes() == _ORIGINAL


def test_modified_schema_valid_quarantine_is_rejected(tmp_path: Path) -> None:
    task = _task(tmp_path)
    root = _preservation(task, tmp_path / "raw")
    marker, raw, acceptance = _marker(root, task)
    before = marker.read_bytes()
    raw.write_bytes(_MODIFIED)
    with pytest.raises(ReviewIntegrityError, match="hash"):
        accept_quarantined_reply(
            task, preservation_dir=root, validate=_json_object, confirm=True
        )
    assert marker.read_bytes() == before
    assert not acceptance.exists()
    assert not task.output_path.exists()


def test_missing_or_invalid_quarantine_evidence_is_rejected(tmp_path: Path) -> None:
    task = _task(tmp_path)
    root = _preservation(task, tmp_path / "raw")
    marker, raw, acceptance = _marker(root, task)
    raw.unlink()
    with pytest.raises(ReviewIntegrityError, match="missing"):
        accept_quarantined_reply(
            task, preservation_dir=root, validate=_json_object, confirm=True
        )
    assert not acceptance.exists()
    raw.write_bytes(_ORIGINAL)
    body = json.loads(marker.read_text(encoding="utf-8"))
    del body["raw_sha256"]
    marker.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ReviewIntegrityError, match="hash"):
        accept_quarantined_reply(
            task, preservation_dir=root, validate=_json_object, confirm=True
        )
    assert "raw_sha256" not in json.loads(marker.read_text(encoding="utf-8"))
    body["raw_sha256"] = "zz" * 32
    marker.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ReviewIntegrityError, match="hash"):
        accept_quarantined_reply(
            task, preservation_dir=root, validate=_json_object, confirm=True
        )
    assert not acceptance.exists()
    assert not task.output_path.exists()


def test_mismatched_task_or_attempt_is_rejected(tmp_path: Path) -> None:
    task = _task(tmp_path)
    root = _preservation(task, tmp_path / "raw")
    marker, _raw, acceptance = _marker(root, task)
    other = task.request.model_copy(update={"attempt": task.request.attempt + 1})
    mismatched = DispatchTask(
        request=other,
        task_dir=task.task_dir,
        windows_task_dir=task.windows_task_dir,
        output_path=task.output_path,
        packet_dir=task.packet_dir,
        windows_packet_dir=task.windows_packet_dir,
        evidence_sha256=task.evidence_sha256,
        forbidden_texts=task.forbidden_texts,
    )
    with pytest.raises(ReviewIntegrityError, match="attempt"):
        accept_quarantined_reply(
            mismatched, preservation_dir=root, validate=_json_object, confirm=True
        )
    body = json.loads(marker.read_text(encoding="utf-8"))
    body["request_id"] = "other-request"
    marker.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ReviewIntegrityError, match="does not match"):
        accept_quarantined_reply(
            task, preservation_dir=root, validate=_json_object, confirm=True
        )
    assert not acceptance.exists()
    assert not task.output_path.exists()


def test_changed_bytes_and_mismatched_acceptance_are_not_installed(
    tmp_path: Path,
) -> None:
    task = _task(tmp_path)
    root = _preservation(task, tmp_path / "raw")
    accept_quarantined_reply(
        task, preservation_dir=root, validate=_json_object, confirm=True
    )
    _marker_path, raw, acceptance = _marker(root, task)
    raw.write_bytes(_MODIFIED)
    with pytest.raises(ReviewIntegrityError, match="hash"):
        dispatch_task(
            _Quarantine(),
            task,
            preservation_dir=root,
            validate=_json_object,
        )
    assert task.output_path.read_bytes() == _ORIGINAL
    raw.write_bytes(_ORIGINAL)
    task.output_path.unlink()
    body = json.loads(acceptance.read_text(encoding="utf-8"))
    body["raw_sha256"] = "ab" * 32
    acceptance.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ReviewIntegrityError, match="acceptance"):
        dispatch_task(
            _Quarantine(),
            task,
            preservation_dir=root,
            validate=_json_object,
        )
    assert not task.output_path.exists()


def test_failed_acceptance_leaves_queue_and_controller_unchanged(
    tmp_path: Path,
) -> None:
    rig = _rig(tmp_path)
    queue = _queue_document(tmp_path)
    request = rig.models.requests["grok"]
    directory = queue / "grok"
    image = next(directory.glob("original.*"))
    task = DispatchTask(
        request=request,
        task_dir=directory,
        windows_task_dir="D:\\q\\grok",
        output_path=directory / "output" / "transcription_grok.json",
        packet_dir=tmp_path / "packets",
        windows_packet_dir="D:\\packets",
        evidence_sha256=(sha256_bytes(image.read_bytes()),),
        forbidden_texts=(),
    )
    ledger = ReviewStore(rig.controller.reviews_dir, BATCH_ID).ledger_path.read_bytes()
    root = _preservation(task, tmp_path / "raw")
    marker, raw, acceptance = _marker(root, task)
    before = marker.read_bytes()
    raw.write_bytes(_MODIFIED)
    with pytest.raises(ReviewIntegrityError):
        accept_quarantined_reply(
            task, preservation_dir=root, validate=_json_object, confirm=True
        )
    assert marker.read_bytes() == before
    assert not acceptance.exists()
    assert not task.output_path.exists()
    assert (
        ReviewStore(rig.controller.reviews_dir, BATCH_ID).ledger_path.read_bytes()
        == ledger
    )


def test_acceptance_after_interruption_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from transcription_review_agent.review import desktop_dispatch as dispatch_module
    from transcription_review_agent.review.desktop_result_intake import _place_exact

    task = _task(tmp_path)
    root = _preservation(task, tmp_path / "raw")

    def die(path: Path, payload: bytes) -> bool:
        if path == task.output_path:
            raise RuntimeError("died after acceptance")
        return _place_exact(path, payload)

    monkeypatch.setattr(dispatch_module, "_place_exact", die)
    with pytest.raises(RuntimeError, match="died after acceptance"):
        accept_quarantined_reply(
            task, preservation_dir=root, validate=_json_object, confirm=True
        )
    _marker_path, _raw, acceptance = _marker(root, task)
    assert acceptance.is_file()
    assert not task.output_path.exists()
    monkeypatch.setattr(dispatch_module, "_place_exact", _place_exact)
    again = accept_quarantined_reply(
        task, preservation_dir=root, validate=_json_object, confirm=True
    )
    assert again.outcome == "installed"
    assert task.output_path.read_bytes() == _ORIGINAL
    text = acceptance.read_text(encoding="utf-8")
    assert text.count('"confirmed"') == 1


def test_accept_and_reject_remain_exclusive(tmp_path: Path) -> None:
    task = _task(tmp_path)
    root = _preservation(task, tmp_path / "raw")
    barrier = threading.Barrier(2)
    results: list[str] = []

    def accept() -> None:
        barrier.wait()
        try:
            accept_quarantined_reply(
                task, preservation_dir=root, validate=_json_object, confirm=True
            )
        except ReviewPolicyError:
            results.append("accept-refused")
        else:
            results.append("accepted")

    def reject() -> None:
        barrier.wait()
        try:
            reject_quarantined_reply(task, preservation_dir=root, confirm=True)
        except ReviewPolicyError:
            results.append("reject-refused")
        else:
            results.append("rejected")

    workers = [threading.Thread(target=accept), threading.Thread(target=reject)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(5)
    _marker_path, _raw, acceptance = _marker(root, task)
    rejection = acceptance.with_name(f"{task.request_id}.rejection.json")
    assert acceptance.exists() != rejection.exists()
    assert "accept-refused" in results or "reject-refused" in results


@pytest.mark.parametrize("stage", ["first_pass", "challenge", "localization"])
def test_uncertain_attempt_is_submitted_once(tmp_path: Path, stage: str) -> None:
    task = _staged(_task(tmp_path), stage, "once")
    sender = _Counting()
    root = tmp_path / "raw"
    first = dispatch_task(
        sender, task, preservation_dir=root, validate=lambda _raw, _request: None
    )
    second = dispatch_task(
        sender, task, preservation_dir=root, validate=lambda _raw, _request: None
    )
    assert first.outcome == second.outcome == "uncertain"
    assert second.reason == "recovery_unavailable"
    assert sender.sent == 1

    class Recovering(_Counting):
        def recover(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
            del task, prepared
            self.recovered += 1
            return DispatchReply("reply", "{}", "recovered", {})

    late = _staged(task, stage, "late")
    recovering = Recovering()
    dispatch_task(
        recovering,
        late,
        preservation_dir=tmp_path / "late",
        validate=lambda _raw, _request: None,
    )
    installed = dispatch_task(
        recovering,
        late,
        preservation_dir=tmp_path / "late",
        validate=lambda _raw, _request: None,
    )
    assert installed.outcome == "installed"
    assert recovering.sent == 1
    assert recovering.recovered == 1


def test_preserved_reply_does_not_recover_or_send(tmp_path: Path) -> None:
    class Recovering(_Counting):
        def __init__(self) -> None:
            super().__init__(DispatchReply("reply", "{}", "", {}))

        def recover(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
            del task, prepared
            self.recovered += 1
            raise AssertionError("preserved reply was recovered")

    sender = Recovering()
    task = _task(tmp_path)
    root = tmp_path / "raw"
    dispatch_task(
        sender, task, preservation_dir=root, validate=lambda _raw, _request: None
    )
    again = dispatch_task(
        sender, task, preservation_dir=root, validate=lambda _raw, _request: None
    )
    assert again.outcome == "installed"
    assert sender.sent == 1
    assert sender.recovered == 0


def test_interrupted_codex_recovery_reads_without_a_second_send(tmp_path: Path) -> None:
    task = _gpt_task(tmp_path)
    transport = Scripted(
        [
            PipeError("pipe closed after the send"),
            _read("{}", request_id=task.request_id),
        ]
    )
    sender = CodexDesktopSender(
        CodexDesktopClient(
            transport,  # type: ignore[arg-type]
            AttemptJournal(tmp_path / "attempts.json"),
            sleeper=lambda _seconds: None,
            clock=lambda: 0.0,
        ),
        thread_id="thread-1",
    )
    root = tmp_path / "raw"
    first = dispatch_task(
        sender, task, preservation_dir=root, validate=lambda _raw, _request: None
    )
    assert first.outcome == "uncertain"
    second = dispatch_task(
        sender, task, preservation_dir=root, validate=lambda _raw, _request: None
    )
    tools = [params.get("tool") for _method, params in transport.calls]
    assert tools.count("send_message_to_thread") == 1
    assert "read_thread" in tools
    assert second.outcome == "installed"
    assert task.output_path.read_text(encoding="utf-8") == "{}"


def test_missing_journal_does_not_authorize_a_new_codex_send(tmp_path: Path) -> None:
    task = _gpt_task(tmp_path)
    transport = Scripted([PipeError("pipe closed after the send"), _read("{}")])
    journal = tmp_path / "attempts.json"
    sender = CodexDesktopSender(
        CodexDesktopClient(
            transport,  # type: ignore[arg-type]
            AttemptJournal(journal),
            sleeper=lambda _seconds: None,
            clock=lambda: 0.0,
        ),
        thread_id="thread-1",
    )
    root = tmp_path / "raw"
    dispatch_task(
        sender, task, preservation_dir=root, validate=lambda _raw, _request: None
    )
    journal.unlink()
    second = dispatch_task(
        sender, task, preservation_dir=root, validate=lambda _raw, _request: None
    )
    tools = [params.get("tool") for _method, params in transport.calls]
    assert tools.count("send_message_to_thread") == 1
    assert second.outcome == "uncertain"
    assert second.reason == "recovery_without_attempt"
    assert not task.output_path.exists()


def test_grok_refusal_and_uncertain_replay_do_not_open_a_session(
    tmp_path: Path,
) -> None:
    registry = ResourceRegistry(tmp_path / "registry.json")
    agent = "2efb9d31-fab8-4d9e-9be1-95b94f6bcdfa"
    bot_name = "VS Archive Integration Test 01"
    refusal = ExchangeRequest(
        agent_id=agent,
        bot_name=bot_name,
        message="hello refusal-1",
        request_id="refusal-1",
        source_document_id="7",
    )
    uncertain = ExchangeRequest(
        agent_id=agent,
        bot_name=bot_name,
        message="hello uncertain-1",
        request_id="uncertain-1",
        source_document_id="7",
    )
    assert registry.begin_attempt(refusal) is None
    registry.finish_attempt(
        ExchangeResult(
            status=ExchangeStatus.ERROR,
            sent=False,
            request_id=refusal.request_id,
            agent_id=refusal.agent_id,
            reason="prior_user_turns",
        )
    )
    assert registry.begin_attempt(uncertain) is None
    registry.finish_attempt(
        ExchangeResult(
            status=ExchangeStatus.UNCERTAIN,
            sent=True,
            request_id=uncertain.request_id,
            agent_id=uncertain.agent_id,
            reason="timeout_after_send",
        )
    )

    def open_session() -> object:
        raise AssertionError("session opened")

    adapter = GrokDesktopAdapter(
        registry=registry,
        diagnostics_dir=tmp_path / "diagnostics",
        open_session=open_session,
        check_profile=lambda: None,
    )
    refused = adapter.recover(refusal)
    replayed = adapter.recover(uncertain)
    missing = adapter.recover(
        ExchangeRequest(
            agent_id=agent,
            bot_name=bot_name,
            message="hello missing-1",
            request_id="missing-1",
            source_document_id="7",
        )
    )
    assert refused.reason == "prior_user_turns"
    assert refused.sent is False
    assert refused.replayed is True
    assert replayed.status is ExchangeStatus.UNCERTAIN
    assert replayed.reason == "timeout_after_send"
    assert replayed.replayed is True
    assert missing.reason == "recovery_without_attempt"
    assert missing.sent is False


def test_confirmed_rejection_is_not_retried(tmp_path: Path) -> None:
    sender = _Counting(DispatchReply("uncertain", "", "generation_blocked", {}))
    task = _staged(_task(tmp_path), "challenge", "reject")
    root = tmp_path / "raw"
    first = dispatch_task(
        sender, task, preservation_dir=root, validate=lambda _raw, _request: None
    )
    second = dispatch_task(
        sender, task, preservation_dir=root, validate=lambda _raw, _request: None
    )
    assert first.outcome == second.outcome == "provider_rejected"
    assert sender.sent == 1


def test_authorized_retry_uses_a_new_attempt(tmp_path: Path) -> None:
    sender = _Counting(DispatchReply("reply", "{}", "", {}))
    task = _task(tmp_path)
    root = tmp_path / "raw"
    dispatch_task(
        sender, task, preservation_dir=root, validate=lambda _raw, _request: None
    )
    prior = next(root.rglob(f"{task.request_id}.raw.txt")).read_bytes()
    retry_request = task.request.model_copy(
        update={
            "attempt": task.request.attempt + 1,
            "task_id": f"{task.request.task_id}:retry",
            "job_id": f"{task.request.job_id}:retry",
        }
    )
    retry = DispatchTask(
        request=retry_request,
        task_dir=task.task_dir,
        windows_task_dir=task.windows_task_dir,
        output_path=task.output_path.with_name("retry.json"),
        packet_dir=task.packet_dir,
        windows_packet_dir=task.windows_packet_dir,
        evidence_sha256=task.evidence_sha256,
        forbidden_texts=task.forbidden_texts,
    )
    dispatch_task(
        sender, retry, preservation_dir=root, validate=lambda _raw, _request: None
    )
    assert sender.sent == 2
    assert next(root.rglob(f"{task.request_id}.raw.txt")).read_bytes() == prior
    assert retry.output_path.read_text(encoding="utf-8") == "{}"


def test_stop_and_quarantine_still_apply_on_the_recovery_path(tmp_path: Path) -> None:
    run = tmp_path / "run"
    begin_supervised_run(run, "run-1")
    try:
        sender = _Counting()
        task = _task(tmp_path)
        root = tmp_path / "raw"
        dispatch_task(
            sender, task, preservation_dir=root, validate=lambda _raw, _request: None
        )
        write_emergency_stop(run, "before-recovery")
        stopped = dispatch_task(
            sender, task, preservation_dir=root, validate=lambda _raw, _request: None
        )
        assert stopped.outcome == "operator_stopped"
        assert sender.sent == 1
    finally:
        release_supervised_process_state()

    class QuarantineRecovery(_Counting):
        def recover(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
            del task, prepared
            self.recovered += 1
            return DispatchReply(
                "quarantined",
                _ORIGINAL.decode("utf-8"),
                "computer_use_detected",
                {},
            )

    recovering = QuarantineRecovery()
    late = _staged(_task(tmp_path / "other"), "challenge", "quarantine")
    dispatch_task(
        recovering,
        late,
        preservation_dir=tmp_path / "q",
        validate=_json_object,
    )
    held = dispatch_task(
        recovering,
        late,
        preservation_dir=tmp_path / "q",
        validate=_json_object,
    )
    assert held.outcome == "quarantined"
    assert held.installed_path is None
    assert not late.output_path.exists()
    assert recovering.sent == 1
    assert recovering.recovered == 1
