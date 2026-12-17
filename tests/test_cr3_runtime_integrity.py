"""CR3 regressions: lifecycle exclusion, exclusive submission, recovery, ownership.

Synthetic fixtures and mocks only. No provider, GUI, or Computer Use session.
"""

from __future__ import annotations

import json
import multiprocessing
import subprocess
import threading
from pathlib import Path

import pytest

from test_decision_integration import _decide_all, _fill_required
from test_desktop_dispatch import _Stub, _task
from test_human_verification_ledger import _open, _submission
from test_review_challenge_closure import REASON
from test_review_challenge_selection import _setup
from test_review_workflow import BATCH_ID, DOCUMENT_ID
from transcription_review_agent.codex_desktop.execution_boundary import (
    DesktopContainmentBlocked,
    OperatorStopped,
    begin_supervised_run,
    release_supervised_process_state,
    require_provider_execution,
    resume_supervised_run,
    write_emergency_stop,
)
from transcription_review_agent.codex_desktop.journal import AttemptJournal
from transcription_review_agent.codex_desktop.models import (
    CodexRequest,
    CodexResult,
    CodexStatus,
)
from transcription_review_agent.codex_desktop.thread_create import (
    CodexThreadCreator,
    ThreadCreationJournal,
    ThreadCreationRequest,
    bootstrap_prompt,
)
from transcription_review_agent.grok_desktop.create_bot import (
    BotCreationJournal,
    BotCreationRequest,
    GrokBotCreator,
)
from transcription_review_agent.grok_desktop.models import ExchangeRequest
from transcription_review_agent.grok_desktop.registry import ResourceRegistry
from transcription_review_agent.review.decision_integration import (
    HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
)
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
from transcription_review_agent.review.human_verification import (
    HumanVerificationRejected,
    HumanVerificationSession,
    load_human_review_evidence,
)
from transcription_review_agent.review.runtime import (
    ReviewFinalizedEntry,
    ReviewStore,
    _replay,
)


def _prepared(controller):
    controller_obj, ids, _other = controller
    _decide_all(controller_obj, ids)
    session = _fill_required(controller_obj)
    return controller_obj, session


def _close(controller) -> None:
    controller.close_challenge(
        BATCH_ID,
        DOCUMENT_ID,
        mode="SELECTED_ROUNDS_COMPLETE",
        reason=REASON,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    )


def _revision(session: HumanVerificationSession):
    current = session.effective_decisions()
    dispute_id = next(iter(current))
    event = current[dispute_id]
    case = next(
        item for item in session.evidence.cases if item.dispute_id == dispute_id
    )
    alternative = next(
        item.alternative_id
        for item in case.alternatives
        if item.alternative_id != event.alternative_id
    )
    from transcription_review_agent.review.human_verification import (
        HumanDecisionSubmission,
    )

    return HumanDecisionSubmission(
        submission_id=f"revision-{dispute_id}",
        dispute_id=dispute_id,
        action="select_alternative",
        alternative_id=alternative,
        revision_of=event.sequence,
        expected_comparison_sha256=case.comparison_sha256,
        expected_reconciliation_sha256=case.reconciliation_sha256,
        expected_source_bundle_sha256=case.source_bundle_sha256,
        expected_challenge_round_index=case.challenge_round_index,
        expected_challenge_contract=case.challenge_contract,
    )


def _new_decision(session: HumanVerificationSession):
    from transcription_review_agent.review.human_verification import (
        HumanDecisionSubmission,
    )

    case = next(item for item in session.evidence.cases if item.adjudicable)
    return HumanDecisionSubmission(
        submission_id=f"new-{case.dispute_id}",
        dispute_id=case.dispute_id,
        action="select_alternative",
        alternative_id=case.alternatives[0].alternative_id,
        expected_comparison_sha256=case.comparison_sha256,
        expected_reconciliation_sha256=case.reconciliation_sha256,
        expected_source_bundle_sha256=case.source_bundle_sha256,
        expected_challenge_round_index=case.challenge_round_index,
        expected_challenge_contract=case.challenge_contract,
    )


def _sequences(controller) -> list[str]:
    store = ReviewStore(controller.reviews_dir, BATCH_ID)
    return [entry.event_type for entry in store.read_ledger()]


def _seal_sequence(controller) -> int:
    document = controller._require_document(BATCH_ID, DOCUMENT_ID)[1]
    seal = document.challenge_closure.human_integration
    assert seal is not None
    return seal.journal_last_sequence


def _hold_commit(monkeypatch: pytest.MonkeyPatch, event_type: str):
    holding = threading.Event()
    release = threading.Event()
    original = ReviewStore.commit

    def wrapped(self: ReviewStore, entry: object):
        if getattr(entry, "event_type", None) == event_type:
            holding.set()
            assert release.wait(10), "critical section was not released"
        return original(self, entry)

    monkeypatch.setattr(ReviewStore, "commit", wrapped)
    return holding, release


def test_decision_committed_before_closure_is_in_the_seal(tmp_path: Path) -> None:
    controller, session = _prepared(_setup(tmp_path))
    _close(controller)
    assert _seal_sequence(controller) == len(session.ledger.read())
    replay = session.submit(
        next(
            _submission_for(session, event.submission_id, event.dispute_id)
            for event in session.ledger.read()
        )
    )
    assert replay.submission_id
    assert len(session.ledger.read()) == _seal_sequence(controller)


def _submission_for(session, submission_id: str, dispute_id: str):
    from transcription_review_agent.review.human_verification import (
        HumanDecisionSubmission,
    )

    event = next(
        item for item in session.ledger.read() if item.submission_id == submission_id
    )
    return HumanDecisionSubmission(
        submission_id=submission_id,
        dispute_id=dispute_id,
        action=event.action,
        alternative_id=event.alternative_id,
        revision_of=event.revision_of,
        expected_comparison_sha256=event.comparison_sha256,
        expected_reconciliation_sha256=event.reconciliation_sha256,
        expected_source_bundle_sha256=event.source_bundle_sha256,
        expected_challenge_round_index=event.challenge_round_index,
        expected_challenge_contract=event.challenge_contract,
    )


def test_submit_during_close_is_rejected_and_omitted_from_the_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, session = _prepared(_setup(tmp_path))
    submission = _new_decision(session)
    before = len(session.ledger.read())
    holding, release = _hold_commit(monkeypatch, "challenge_closed")
    outcome: list[str] = []
    writer_started = threading.Event()

    def close() -> None:
        _close(controller)

    def submit() -> None:
        writer_started.set()
        try:
            session.submit(submission)
        except HumanVerificationRejected:
            outcome.append("rejected")
        else:
            outcome.append("accepted")

    closer = threading.Thread(target=close)
    closer.start()
    assert holding.wait(10)
    writer = threading.Thread(target=submit)
    writer.start()
    assert writer_started.wait(10)
    release.set()
    closer.join(10)
    writer.join(10)
    assert not closer.is_alive()
    assert not writer.is_alive()
    assert outcome == ["rejected"]
    assert len(session.ledger.read()) == before
    assert _seal_sequence(controller) == before
    assert _sequences(controller).count("challenge_closed") == 1


def test_revision_during_close_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, session = _prepared(_setup(tmp_path))
    submission = _revision(session)
    before = len(session.ledger.read())
    holding, release = _hold_commit(monkeypatch, "challenge_closed")
    rejected = threading.Event()

    def close() -> None:
        _close(controller)

    def revise() -> None:
        with pytest.raises(HumanVerificationRejected):
            session.submit(submission)
        rejected.set()

    closer = threading.Thread(target=close)
    closer.start()
    assert holding.wait(10)
    writer = threading.Thread(target=revise)
    writer.start()
    release.set()
    closer.join(10)
    writer.join(10)
    assert rejected.is_set()
    assert len(session.ledger.read()) == before
    assert _seal_sequence(controller) == before


def test_concurrent_closure_creates_one_event(tmp_path: Path) -> None:
    controller, _session = _prepared(_setup(tmp_path))
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def close() -> None:
        barrier.wait()
        try:
            _close(controller)
        except ReviewPolicyError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=close) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive()
    assert _sequences(controller).count("challenge_closed") == 1
    assert all("already closed" in str(item) for item in errors)


def test_concurrent_finalization_is_single(
    tmp_path: Path,
) -> None:
    controller, _session = _prepared(_setup(tmp_path))
    _close(controller)
    barrier = threading.Barrier(2)
    paths: list[dict[str, Path]] = []
    errors: list[BaseException] = []

    def finalize() -> None:
        barrier.wait()
        try:
            paths.append(
                controller.finalize(
                    BATCH_ID,
                    DOCUMENT_ID,
                    integrate_human_decisions=True,
                    authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
                )
            )
        except (ReviewPolicyError, ReviewIntegrityError) as exc:
            errors.append(exc)

    threads = [threading.Thread(target=finalize) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive()
    assert _sequences(controller).count("review_finalized") == 1
    assert errors == []
    assert len(paths) == 2
    assert paths[0] == paths[1]
    text = paths[0]["proposed_transcription.txt"].read_bytes()
    assert paths[0]["proposed_transcription.txt"].read_bytes() == text


def test_open_session_cannot_append_after_evidence_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _open(tmp_path)
    submission = _submission(session, "dsp_required", alternative_id="candidate_y")
    real = load_human_review_evidence

    def changed(*args: object, **kwargs: object):
        evidence = real(*args, **kwargs)  # type: ignore[arg-type]
        return evidence.model_copy(update={"comparison_sha256": "ab" * 32})

    monkeypatch.setattr(
        "transcription_review_agent.review.human_verification.load_human_review_evidence",
        changed,
    )
    with pytest.raises(HumanVerificationRejected, match="incompatible evidence"):
        session.submit(submission)
    assert session.ledger.read() == []


def test_lifecycle_lock_is_released_after_an_exception(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path, BATCH_ID)

    with pytest.raises(RuntimeError, match="injected"):
        with store.exclusive_ledger():
            raise RuntimeError("injected")
    acquired = threading.Event()

    def take() -> None:
        with store.exclusive_ledger():
            acquired.set()

    thread = threading.Thread(target=take)
    thread.start()
    thread.join(5)
    assert acquired.is_set()
    assert not thread.is_alive()


def test_close_and_submit_do_not_deadlock(tmp_path: Path) -> None:
    controller, session = _prepared(_setup(tmp_path))
    submission = _revision(session)
    barrier = threading.Barrier(2)
    outcome: list[str] = []

    def close() -> None:
        barrier.wait()
        _close(controller)

    def revise() -> None:
        barrier.wait()
        try:
            session.submit(submission)
        except HumanVerificationRejected:
            outcome.append("rejected")
        else:
            outcome.append("stored")

    threads = [threading.Thread(target=close), threading.Thread(target=revise)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive()
    assert outcome == ["stored"] or outcome == ["rejected"]
    assert _seal_sequence(controller) == len(session.ledger.read())


def test_finalization_does_not_commit_a_stale_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, session = _prepared(_setup(tmp_path))
    _close(controller)
    submission = _revision(session)
    before = _seal_sequence(controller)
    holding, release = _hold_commit(monkeypatch, "review_finalized")
    rejected = threading.Event()

    def finalize() -> None:
        controller.finalize(
            BATCH_ID,
            DOCUMENT_ID,
            integrate_human_decisions=True,
            authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
        )

    def revise() -> None:
        with pytest.raises(HumanVerificationRejected):
            session.submit(submission)
        rejected.set()

    worker = threading.Thread(target=finalize)
    worker.start()
    assert holding.wait(10)
    writer = threading.Thread(target=revise)
    writer.start()
    release.set()
    worker.join(10)
    writer.join(10)
    assert rejected.is_set()
    assert _seal_sequence(controller) == before
    assert len(session.ledger.read()) == before


def _staged(task: DispatchTask, stage: str, suffix: str) -> DispatchTask:
    round_index = 1 if stage == "challenge" else 0
    request = task.request.model_copy(
        update={
            "stage": stage,
            "round_index": round_index,
            "task_id": f"{task.request.task_id}:{stage}:{suffix}",
            "job_id": f"{task.request.job_id}:{stage}:{suffix}",
        }
    )
    return DispatchTask(
        request=request,
        task_dir=task.task_dir,
        windows_task_dir=task.windows_task_dir,
        output_path=task.output_path.with_name(f"{stage}-{suffix}.json"),
        packet_dir=task.packet_dir,
        windows_packet_dir=task.windows_packet_dir,
        evidence_sha256=task.evidence_sha256,
        forbidden_texts=task.forbidden_texts,
    )


def _race_dispatch(
    task: DispatchTask, preservation: str, counter: str, barrier: object
) -> None:
    barrier.wait()  # type: ignore[attr-defined]

    class Counting(_Stub):
        def send(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
            del task, prepared
            with open(counter, "a", encoding="utf-8") as handle:
                handle.write("send\n")
            return DispatchReply("reply", "{}", "", {})

    dispatch_task(
        Counting("request_id: {id}\n"),
        task,
        preservation_dir=Path(preservation),
        validate=lambda _raw, _request: None,
    )


@pytest.mark.parametrize("stage", ["first_pass", "challenge", "localization"])
def test_competing_dispatch_sends_once(tmp_path: Path, stage: str) -> None:
    task = _staged(_task(tmp_path), stage, "once")
    raw = tmp_path / "raw" / stage
    counter = tmp_path / f"{stage}-sends.txt"
    context = multiprocessing.get_context("fork")
    barrier = context.Barrier(2)
    processes = [
        context.Process(
            target=_race_dispatch,
            args=(task, str(raw), str(counter), barrier),
        )
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(30)
        assert process.exitcode == 0
    assert counter.read_text(encoding="utf-8").splitlines() == ["send"]
    assert task.output_path.read_text(encoding="utf-8") == "{}"


def test_interrupted_reservation_is_not_a_second_transport(
    tmp_path: Path,
) -> None:
    """A journaled sender may be recovered again. That replay is not a resend."""

    from test_codex_desktop import Scripted, _read
    from transcription_review_agent.codex_desktop.client import CodexDesktopClient
    from transcription_review_agent.codex_desktop.models import CodexRequest
    from transcription_review_agent.codex_desktop.pipe import PipeError

    task = _task(tmp_path)
    clock = {"now": 0.0}

    def advance() -> float:
        clock["now"] += 1.0
        return clock["now"]

    transport = Scripted([PipeError("pipe closed after the send"), *[_read("{}")] * 4])
    client = CodexDesktopClient(
        transport,  # type: ignore[arg-type]
        AttemptJournal(tmp_path / "attempts.json"),
        completion_timeout_s=2,
        sleeper=lambda _seconds: None,
        clock=advance,
    )

    class JournalSender:
        def prepare(self, current: DispatchTask) -> PreparedSend:
            return PreparedSend(
                request_id=current.request_id,
                message=f"request_id: {current.request_id}\n",
                attachments=(),
                mechanism="journal",
            )

        def send(self, current: DispatchTask, prepared: PreparedSend) -> DispatchReply:
            del current
            return self._reply(
                client.send(
                    CodexRequest(
                        thread_id="thread-1",
                        request_id=prepared.request_id,
                        message=prepared.message,
                    )
                )
            )

        def recover(
            self, current: DispatchTask, prepared: PreparedSend
        ) -> DispatchReply:
            del current
            return self._reply(
                client.recover(
                    CodexRequest(
                        thread_id="thread-1",
                        request_id=prepared.request_id,
                        message=prepared.message,
                    )
                )
            )

        @staticmethod
        def _reply(result: CodexResult) -> DispatchReply:
            if result.status is CodexStatus.UNCERTAIN:
                return DispatchReply("uncertain", result.raw_reply, result.reason, {})
            return DispatchReply("reply", result.raw_reply or "{}", "", {})

    sender = JournalSender()
    first = dispatch_task(
        sender,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert first.outcome == "uncertain"
    second = dispatch_task(
        sender,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: "withheld",
    )
    tools = [params.get("tool") for _method, params in transport.calls]
    assert tools.count("send_message_to_thread") == 1
    assert second.outcome != "installed"
    assert not task.output_path.exists()


def test_preserved_reply_is_not_sent_again(tmp_path: Path) -> None:
    task = _task(tmp_path)
    stub = _Stub("request_id: {id}\n")
    first = dispatch_task(
        stub,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    second = dispatch_task(
        stub,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert first.outcome == second.outcome == "installed"
    assert stub.sent == 1


def test_mismatched_attempt_cannot_install_output(tmp_path: Path) -> None:
    task = _task(tmp_path)
    stub = _Stub("request_id: {id}\n")
    dispatch_task(
        stub,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    directory = next((tmp_path / "raw").rglob("*.attempt.json")).parent
    attempt = directory / f"{task.request_id}.attempt.json"
    body = json.loads(attempt.read_text(encoding="utf-8"))
    body["message_sha256"] = "ab" * 32
    attempt.write_text(json.dumps(body), encoding="utf-8")
    (directory / f"{task.request_id}.raw.txt").unlink()
    task.output_path.unlink()
    follow = _Stub("request_id: {id}\n")
    with pytest.raises(ReviewIntegrityError, match="does not match"):
        dispatch_task(
            follow,
            task,
            preservation_dir=tmp_path / "raw",
            validate=lambda _raw, _request: None,
        )
    assert follow.sent == 0
    assert not task.output_path.exists()


def test_authorized_retry_keeps_the_prior_attempt(tmp_path: Path) -> None:
    task = _task(tmp_path)
    stub = _Stub("request_id: {id}\n")
    dispatch_task(
        stub,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    prior = next((tmp_path / "raw").rglob("*.raw.txt")).read_bytes()
    retry = _staged(task, task.stage, "retry")
    dispatch_task(
        stub,
        retry,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert stub.sent == 2
    assert (
        next((tmp_path / "raw").rglob(f"{task.request_id}.raw.txt")).read_bytes()
        == prior
    )
    assert retry.output_path.read_text(encoding="utf-8") == "{}"


def test_late_reply_stays_on_its_attempt(tmp_path: Path) -> None:
    journal = AttemptJournal(tmp_path / "attempts.json")
    first = CodexRequest(thread_id="thread-1", request_id="req-1", message="req-1 body")
    other = CodexRequest(thread_id="thread-1", request_id="req-2", message="req-2 body")
    assert journal.reserve(first) is None
    journal.finish(
        CodexResult(
            status=CodexStatus.SUCCESS,
            sent=True,
            request_id=first.request_id,
            thread_id=first.thread_id,
            raw_reply="kept",
        )
    )
    with pytest.raises(Exception, match="was not reserved"):
        journal.finish(
            CodexResult(
                status=CodexStatus.SUCCESS,
                sent=True,
                request_id=other.request_id,
                thread_id=other.thread_id,
                raw_reply="late",
            )
        )
    stored = journal.lookup(first.request_id)
    assert stored is not None
    assert stored.result.raw_reply == "kept"
    assert journal.lookup(other.request_id) is None


def test_duplicate_thread_and_bot_creation_submit_once(tmp_path: Path) -> None:
    calls: list[str] = []
    barrier = threading.Barrier(2)

    class Transport:
        def call(self, method: str, params: dict[str, object], *, timeout_s: float):
            del method, params, timeout_s
            from transcription_review_agent.codex_desktop.pipe import PipeCall
            from test_desktop_provisioning import _focus, _ok_create

            calls.append("create_thread")
            return PipeCall(response=_ok_create(), focus=_focus())

    journal = ThreadCreationJournal(tmp_path / "threads.json")
    request = ThreadCreationRequest(
        request_id="create.1",
        title="Doc",
        prompt=bootstrap_prompt(
            request_id="create.1", batch_id="batch-000001", document_id=7
        ),
        source_thread_id="bootstrap-source",
    )

    def create_thread() -> None:
        barrier.wait()
        CodexThreadCreator(Transport(), journal).create(request)  # type: ignore[arg-type]

    threads = [threading.Thread(target=create_thread) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive()
    assert calls == ["create_thread"]

    opened: list[str] = []
    gate = threading.Barrier(2)
    bot_journal = BotCreationJournal(tmp_path / "bots.json")
    bot = BotCreationRequest(
        request_id="bot-1",
        bot_name="Pilot Bot",
        source_document_id="batch-000001.7",
    )

    def create_bot() -> None:
        gate.wait()

        def open_session() -> object:
            opened.append("session")
            raise RuntimeError("stop before the dialog")

        GrokBotCreator(
            open_session=open_session,
            journal=bot_journal,
            registry=ResourceRegistry(tmp_path / "registry.json"),
        ).create(bot)

    workers = [threading.Thread(target=create_bot) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(10)
        assert not worker.is_alive()
    assert opened == ["session"]


def test_registry_reservation_is_exclusive(tmp_path: Path) -> None:
    registry = ResourceRegistry(tmp_path / "registry.json")
    request = ExchangeRequest(
        agent_id="agent-1",
        bot_name="Pilot Bot",
        message="hello req-1",
        request_id="req-1",
        source_document_id="7",
    )
    barrier = threading.Barrier(2)
    results: list[object] = []

    def reserve() -> None:
        barrier.wait()
        results.append(registry.begin_attempt(request))

    threads = [threading.Thread(target=reserve) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert sum(item is None for item in results) == 1
    assert sum(getattr(item, "replayed", False) for item in results) == 1


def test_quarantine_interruption_cannot_bypass_authorization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from transcription_review_agent.review import desktop_dispatch as dispatch_module

    task = _task(tmp_path)
    sender = _Quarantine()

    def die(path: Path, payload: bytes) -> bool:
        del path, payload
        raise RuntimeError("died before raw publication")

    monkeypatch.setattr(dispatch_module, "_place_exact", die)
    with pytest.raises(RuntimeError, match="died before raw"):
        dispatch_task(
            sender,
            task,
            preservation_dir=tmp_path / "raw",
            validate=lambda _raw, _request: None,
        )
    monkeypatch.undo()
    follow = _Quarantine()
    record = dispatch_task(
        follow,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert record.outcome == "quarantined"
    assert record.installed_path is None
    assert follow.sent == 0
    assert not task.output_path.exists()
    with pytest.raises(ReviewIntegrityError, match="missing"):
        accept_quarantined_reply(
            task,
            preservation_dir=tmp_path / "raw",
            validate=lambda _raw, _request: None,
            confirm=True,
        )


def test_quarantine_accept_and_reject_cannot_both_commit(tmp_path: Path) -> None:
    task = _task(tmp_path)
    dispatch_task(
        _Quarantine(),
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    barrier = threading.Barrier(2)
    results: list[str] = []

    def accept() -> None:
        barrier.wait()
        try:
            accept_quarantined_reply(
                task,
                preservation_dir=tmp_path / "raw",
                validate=lambda _raw, _request: None,
                confirm=True,
            )
        except ReviewPolicyError:
            results.append("accept-refused")
        else:
            results.append("accepted")

    def reject() -> None:
        barrier.wait()
        try:
            reject_quarantined_reply(
                task, preservation_dir=tmp_path / "raw", confirm=True
            )
        except ReviewPolicyError:
            results.append("reject-refused")
        else:
            results.append("rejected")

    threads = [threading.Thread(target=accept), threading.Thread(target=reject)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    directory = next((tmp_path / "raw").rglob("*.quarantine.json")).parent
    accepted = (directory / f"{task.request_id}.acceptance.json").exists()
    rejected = (directory / f"{task.request_id}.rejection.json").exists()
    assert accepted != rejected
    assert "accept-refused" in results or "reject-refused" in results


def test_checkpoint_recovers_from_the_ledger(tmp_path: Path) -> None:
    controller, _ids, _other = _setup(tmp_path)
    store = ReviewStore(controller.reviews_dir, BATCH_ID)
    entries = store.read_ledger()
    store.write_checkpoint(_replay(BATCH_ID, entries[:-1]))
    restored = store.load()
    assert restored.applied_ledger_sequence == len(entries)
    assert restored == _replay(BATCH_ID, entries)
    assert store.load() == restored


def test_finalization_recovers_without_a_second_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, _session = _prepared(_setup(tmp_path))
    _close(controller)
    original = ReviewStore.commit
    failed = {"done": False}

    def fail_once(self: ReviewStore, entry: object):
        if isinstance(entry, ReviewFinalizedEntry) and not failed["done"]:
            failed["done"] = True
            raise RuntimeError("died before the finalization event")
        return original(self, entry)

    monkeypatch.setattr(ReviewStore, "commit", fail_once)
    with pytest.raises(RuntimeError, match="died before the finalization"):
        controller.finalize(
            BATCH_ID,
            DOCUMENT_ID,
            integrate_human_decisions=True,
            authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
        )
    monkeypatch.undo()
    first = controller.finalize(
        BATCH_ID,
        DOCUMENT_ID,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
    )
    text = first["proposed_transcription.txt"].read_bytes()
    second = controller.finalize(
        BATCH_ID,
        DOCUMENT_ID,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
    )
    assert second == first
    assert first["proposed_transcription.txt"].read_bytes() == text
    assert _sequences(controller).count("review_finalized") == 1


class _Quarantine:
    def __init__(self) -> None:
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
            "quarantined",
            '{"kept":true}',
            "computer_use_detected",
            {"turn_id": "turn-1"},
        )


def _python(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    import sys

    payload = f"import sys\nsys.path[:0] = {sys.path!r}\n" + code
    return subprocess.run(
        [sys.executable, "-c", payload, *args],
        check=False,
        capture_output=True,
        text=True,
    )


def test_competing_supervised_start_cannot_steal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "transcription_review_agent.codex_desktop.execution_boundary"
        ".dispatch_containment_probe",
        lambda: False,
    )
    run = tmp_path / "run"
    authorization = begin_supervised_run(run, "run-1")
    token = json.loads(
        (run / "supervised-authorization.json").read_text(encoding="utf-8")
    )
    competed = _python(
        "from pathlib import Path\n"
        "from transcription_review_agent.codex_desktop.execution_boundary import "
        "begin_supervised_run\n"
        "begin_supervised_run(Path(__import__('sys').argv[1]), 'run-1')\n",
        str(run),
    )
    assert competed.returncode != 0
    assert "already owned" in competed.stdout + competed.stderr
    require_provider_execution()
    again = json.loads(
        (run / "supervised-authorization.json").read_text(encoding="utf-8")
    )
    assert again["token"] == token["token"] == authorization.token
    release_supervised_process_state()


def test_stop_survives_restart_and_resume_invalidates_authorization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "transcription_review_agent.codex_desktop.execution_boundary"
        ".dispatch_containment_probe",
        lambda: False,
    )
    run = tmp_path / "run"
    begin_supervised_run(run, "run-1")
    task = _task(tmp_path)
    stub = _Stub("request_id: {id}\n")
    assert (
        dispatch_task(
            stub,
            task,
            preservation_dir=tmp_path / "raw",
            validate=lambda _raw, _request: None,
        ).outcome
        == "installed"
    )
    resumed = _python(
        "from pathlib import Path\n"
        "import sys\n"
        "from transcription_review_agent.codex_desktop.execution_boundary import "
        "resume_supervised_run, write_emergency_stop\n"
        "run = Path(sys.argv[1])\n"
        "write_emergency_stop(run, 'operator')\n"
        "resume_supervised_run(run, 'run-1', confirm=True)\n",
        str(run),
    )
    assert resumed.returncode == 0, resumed.stderr
    with pytest.raises(DesktopContainmentBlocked, match="mismatch|unavailable"):
        require_provider_execution()
    release_supervised_process_state()
    write_emergency_stop(run, "operator")
    release_supervised_process_state()
    with pytest.raises(OperatorStopped, match="resume is required"):
        begin_supervised_run(run, "run-1")
    resume_supervised_run(run, "run-1", confirm=True)
    fresh = begin_supervised_run(run, "run-2")
    assert fresh.token
    follow = dispatch_task(
        stub,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert follow.outcome == "installed"
    assert stub.sent == 1
    release_supervised_process_state()


def test_stop_between_tasks_and_quarantine_pauses_the_later_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "transcription_review_agent.codex_desktop.execution_boundary"
        ".dispatch_containment_probe",
        lambda: False,
    )
    begin_supervised_run(tmp_path / "run", "run-1")
    first = _task(tmp_path)
    second = _staged(first, "first_pass", "later")
    stub = _Stub("request_id: {id}\n")
    assert (
        dispatch_task(
            stub,
            first,
            preservation_dir=tmp_path / "raw",
            validate=lambda _raw, _request: None,
        ).outcome
        == "installed"
    )
    write_emergency_stop(tmp_path / "run", "between")
    stopped = dispatch_task(
        stub,
        second,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert stopped.outcome == "operator_stopped"
    assert stub.sent == 1
    assert not second.output_path.exists()
    release_supervised_process_state()
    resume_supervised_run(tmp_path / "run", "run-1", confirm=True)
    begin_supervised_run(tmp_path / "run", "run-3")
    quarantine = _Quarantine()
    third = _staged(first, "first_pass", "quarantine")
    record = dispatch_task(
        quarantine,
        third,
        preservation_dir=tmp_path / "raw-q",
        validate=lambda _raw, _request: None,
    )
    assert record.outcome == "quarantined"
    fourth = _staged(first, "first_pass", "after-quarantine")
    later = dispatch_task(
        stub,
        fourth,
        preservation_dir=tmp_path / "raw-q",
        validate=lambda _raw, _request: None,
    )
    assert later.outcome == "operator_stopped"
    assert quarantine.sent == 1
    assert stub.sent == 1
    release_supervised_process_state()


@pytest.mark.closed_desktop_containment
def test_unattended_execution_has_no_fallback(tmp_path: Path) -> None:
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
    with pytest.raises(DesktopContainmentBlocked) as caught:
        require_provider_execution()
    assert caught.value.gui_fallback is False
    assert caught.value.to_dict()["gui_fallback"] is False
    assert caught.value.to_dict()["retry"] is False


@pytest.mark.closed_desktop_containment
def test_authorization_file_alone_does_not_dispatch(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "supervised-authorization.json").write_text(
        json.dumps(
            {
                "schema_version": "desktop-supervised-authorization-v1",
                "run_id": "old",
                "pid": 1,
                "token": "stale",
            }
        ),
        encoding="utf-8",
    )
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
