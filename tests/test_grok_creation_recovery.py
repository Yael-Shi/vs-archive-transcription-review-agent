"""Pre-submission Grok creation recovery. No Desktop app is launched."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription_review_agent.desktop_orchestration.provisioning import (
    ProvisioningAdapters,
    provision_document_resources,
)
from transcription_review_agent.desktop_orchestration.resources import (
    DocumentResourceStore,
    DocumentResources,
    ProviderResource,
    resources_path,
)
from transcription_review_agent.grok_desktop.create_bot import (
    BotCreationJournal,
    BotCreationRequest,
    GrokBotCreator,
)
from transcription_review_agent.grok_desktop.registry import ResourceRegistry
from transcription_review_agent.grok_desktop.transport import TransportError
from test_desktop_provisioning import ScriptedGrokSession

BATCH = "batch-000001"
DOC = 482
REQUEST = "create-grok-batch-000001-482-challenge-r01"
NAME = "VS Archive batch-000001 doc 482 challenge r01"
CODEX_THREAD = "01a2321a-2831-7a91-a9ef-a3a6178b0f0d"
FIRST_BOT = "479a7046-0203-4343-a203-5b87de6a68d7"


def _request() -> BotCreationRequest:
    return BotCreationRequest(
        request_id=REQUEST,
        bot_name=NAME,
        source_document_id=str(DOC),
        local_id=f"grok-bot-{BATCH}-{DOC}-challenge-r01",
    )


def _creator(
    tmp_path: Path,
    open_session,
    *,
    retry: bool = False,
    journal: BotCreationJournal | None = None,
) -> GrokBotCreator:
    return GrokBotCreator(
        open_session=open_session,
        journal=journal or BotCreationJournal(tmp_path / "grok-bot-creation.json"),
        registry=ResourceRegistry(tmp_path / "ownership.json"),
        sleeper=lambda _seconds: None,
        roster_timeout=0.0,
        preflight_timeout=0.0,
        retry_authorized=retry,
    )


def _stored(tmp_path: Path) -> dict[str, object]:
    raw = json.loads((tmp_path / "grok-bot-creation.json").read_text(encoding="utf-8"))
    attempts = raw["attempts"]
    assert isinstance(attempts, dict)
    item = attempts[REQUEST]
    assert isinstance(item, dict)
    return item


def test_session_startup_failure_is_not_submitted_and_replayable(
    tmp_path: Path,
) -> None:
    opens = {"count": 0}

    def open_session() -> object:
        opens["count"] += 1
        raise TransportError(
            "host closed the pipe; host_cleanup_uncertain", cleanup="uncertain"
        )

    creator = _creator(tmp_path, open_session)
    result = creator.create(_request())
    assert opens["count"] == 1
    assert result.status == "error"
    assert result.reason == "session_startup_failed"
    assert result.sent is False
    assert result.submission == "not_submitted"
    assert result.detail == "host_startup_failed:host_cleanup_uncertain"
    assert "pipe" not in result.detail
    stored = _stored(tmp_path)
    assert stored["submission"] == "not_submitted"
    assert stored["reason"] == "session_startup_failed"

    reloaded = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    replay = _creator(tmp_path, open_session, journal=reloaded).create(_request())
    assert opens["count"] == 1
    assert replay.replayed is True
    assert replay.status == "error"
    assert replay.submission == "not_submitted"
    assert _stored(tmp_path)["reason"] == "session_startup_failed"


def test_authorized_retry_creates_once_and_a_second_call_reuses_it(
    tmp_path: Path,
) -> None:
    opens = {"count": 0}

    def fail_then_open() -> ScriptedGrokSession:
        opens["count"] += 1
        if opens["count"] == 1:
            raise TransportError("host closed the pipe")
        return ScriptedGrokSession()

    journal = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    failed = _creator(tmp_path, fail_then_open, journal=journal).create(_request())
    assert failed.reason == "session_startup_failed"
    denied = _creator(tmp_path, fail_then_open, journal=journal).create(_request())
    assert denied.replayed is True
    assert opens["count"] == 1

    created = _creator(tmp_path, fail_then_open, journal=journal, retry=True).create(
        _request()
    )
    assert created.status == "ready"
    assert created.sent is True
    assert created.agent_id
    assert opens["count"] == 2
    history = _stored(tmp_path)["history"]
    assert isinstance(history, list)
    assert history[-1]["reason"] == "session_startup_failed"
    assert history[-1]["submission"] == "not_submitted"

    again = _creator(tmp_path, fail_then_open, journal=journal, retry=True).create(
        _request()
    )
    assert again.replayed is True
    assert again.status == "ready"
    assert again.agent_id == created.agent_id
    assert opens["count"] == 2


def test_failure_after_the_session_exists_cannot_retry(tmp_path: Path) -> None:
    class Started:
        def evaluate(self, expression: str) -> object:
            del expression
            raise RuntimeError(r"C:\secret\profile\state")

        def close(self) -> None:
            return None

    opens = {"count": 0}

    def open_session() -> Started:
        opens["count"] += 1
        return Started()

    journal = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    result = _creator(tmp_path, open_session, journal=journal).create(_request())
    assert result.status == "uncertain"
    assert result.sent is True
    assert result.submission == "may_have_submitted"
    assert result.reason == "create_exception:RuntimeError"
    assert "secret" not in json.dumps(_stored(tmp_path))
    retried = _creator(tmp_path, open_session, journal=journal, retry=True).create(
        _request()
    )
    assert retried.replayed is True
    assert retried.submission == "may_have_submitted"
    assert opens["count"] == 1


def test_reservation_interruption_stays_fail_closed(tmp_path: Path) -> None:
    journal = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    journal.reserve(_request())
    opens = {"count": 0}

    def open_session() -> object:
        opens["count"] += 1
        raise AssertionError("session opened")

    restarted = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    result = _creator(tmp_path, open_session, journal=restarted, retry=True).create(
        _request()
    )
    assert opens["count"] == 0
    assert result.replayed is True
    assert result.status == "uncertain"
    assert result.reason == "creation_started"
    assert result.submission == "unestablished"
    assert _stored(tmp_path)["reason"] == "creation_started"


def test_sent_false_without_the_not_submitted_mark_is_not_retryable(
    tmp_path: Path,
) -> None:
    path = tmp_path / "grok-bot-creation.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "grok-bot-creation-journal-v1",
                "attempts": {
                    REQUEST: {
                        "agent_id": "",
                        "bot_name": NAME,
                        "reason": "session_startup_failed",
                        "request_id": REQUEST,
                        "sent": False,
                        "status": "error",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    opens = {"count": 0}

    def open_session() -> object:
        opens["count"] += 1
        raise AssertionError("session opened")

    result = _creator(tmp_path, open_session, retry=True).create(_request())
    assert opens["count"] == 0
    assert result.replayed is True
    assert result.submission == "unestablished"
    assert _stored(tmp_path)["reason"] == "session_startup_failed"
    assert (
        "submission" not in _stored(tmp_path)
        or _stored(tmp_path).get("submission", "unestablished") == "unestablished"
    )


def test_historical_creation_started_is_not_reclassified_without_reconcile(
    tmp_path: Path,
) -> None:
    _write_historical(tmp_path)
    before = (tmp_path / "grok-bot-creation.json").read_bytes()
    opens = {"count": 0}

    def open_session() -> object:
        opens["count"] += 1
        raise AssertionError("session opened")

    result = _creator(tmp_path, open_session, retry=True).create(_request())
    assert opens["count"] == 0
    assert result.reason == "creation_started"
    assert result.submission == "unestablished"
    assert (tmp_path / "grok-bot-creation.json").read_bytes() == before


def test_reconcile_preserves_the_reservation_and_does_not_create(
    tmp_path: Path,
) -> None:
    _write_historical(tmp_path)
    opens = {"count": 0}

    def open_session() -> object:
        opens["count"] += 1
        raise AssertionError("session opened")

    journal = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    both = journal.reconcile_unestablished(
        _request(), rationale="open_session failed before the New Bot action"
    )
    assert opens["count"] == 0
    assert both.status == "error"
    assert both.reason == "operator_reconciled_presubmission"
    assert both.submission == "not_submitted"
    assert both.prior_reason == "creation_started"
    stored = _stored(tmp_path)
    history = stored["history"]
    assert isinstance(history, list)
    assert history[0]["reason"] == "creation_started"
    assert history[0]["status"] == "uncertain"
    first = json.loads(
        (tmp_path / "grok-bot-creation.json").read_text(encoding="utf-8")
    )["attempts"]["create-grok-batch-000001-482"]
    assert first["status"] == "ready"
    assert first["agent_id"] == FIRST_BOT

    created = _creator(tmp_path, lambda: ScriptedGrokSession(), retry=True).create(
        _request()
    )
    assert created.status == "ready"
    assert created.agent_id
    assert _stored(tmp_path)["history"][-1]["reason"] == (
        "operator_reconciled_presubmission"
    )


def test_reconcile_does_not_change_a_post_submission_record(tmp_path: Path) -> None:
    journal = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    journal.reserve(_request())
    from transcription_review_agent.grok_desktop.create_bot import BotCreationResult

    journal.finish(
        BotCreationResult(
            status="uncertain",
            request_id=REQUEST,
            bot_name=NAME,
            reason="new_bot_not_unique",
            sent=True,
            submission="may_have_submitted",
        )
    )
    before = (tmp_path / "grok-bot-creation.json").read_bytes()
    result = journal.reconcile_unestablished(
        _request(), rationale="this record may already have submitted"
    )
    assert result.replayed is True
    assert result.reason == "new_bot_not_unique"
    assert (tmp_path / "grok-bot-creation.json").read_bytes() == before


def test_challenge_codex_thread_survives_startup_failure_and_authorized_retry(
    tmp_path: Path,
) -> None:
    root = tmp_path / "resources"
    first = resources_path(root, BATCH, DOC)
    DocumentResourceStore(first).save(
        DocumentResources(
            batch_id=BATCH,
            document_id=DOC,
            codex=ProviderResource(
                status="ready",
                provider_id="first-thread",
                request_id="create-first",
                display_name="first",
            ),
            grok=ProviderResource(
                status="ready",
                provider_id=FIRST_BOT,
                request_id="create-grok-batch-000001-482",
                display_name="VS Archive batch-000001 doc 482",
            ),
        )
    )
    challenge = resources_path(root, BATCH, DOC, stage="challenge", round_index=1)
    DocumentResourceStore(challenge).save(
        DocumentResources(
            batch_id=BATCH,
            document_id=DOC,
            codex=ProviderResource(
                status="ready",
                provider_id=CODEX_THREAD,
                request_id="create.batch-000001.482.challenge.r01",
                display_name="VS Archive batch-000001 document 482 challenge r01",
            ),
            grok=ProviderResource(status="absent"),
        )
    )
    first_bytes = first.read_bytes()
    _write_historical(tmp_path)
    opens = {"count": 0}

    def open_session() -> ScriptedGrokSession:
        opens["count"] += 1
        return ScriptedGrokSession()

    journal = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    journal_before = (tmp_path / "grok-bot-creation.json").read_bytes()
    blocked = _provision(tmp_path, root, open_session, journal)
    assert blocked.outcome == "uncertain"
    assert blocked.resources.codex.provider_id == CODEX_THREAD
    assert blocked.resources.grok.status == "uncertain"
    assert opens["count"] == 0
    assert first.read_bytes() == first_bytes
    assert (tmp_path / "grok-bot-creation.json").read_bytes() == journal_before
    after_blocked = challenge.read_bytes()

    assert _reconcile_cli(tmp_path) == 0
    assert opens["count"] == 0
    assert first.read_bytes() == first_bytes
    assert challenge.read_bytes() == after_blocked
    journal = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    assert _stored(tmp_path)["detail"] == RATIONALE

    ready = _provision(tmp_path, root, open_session, journal, retry=True)
    assert opens["count"] == 1
    assert ready.outcome == "ready"
    assert ready.resources.codex.provider_id == CODEX_THREAD
    assert ready.resources.grok.provider_id
    assert ready.resources.grok.provider_id != FIRST_BOT
    assert first.read_bytes() == first_bytes
    repeated = _provision(tmp_path, root, open_session, journal, retry=True)
    assert repeated.resources.grok.provider_id == ready.resources.grok.provider_id
    assert opens["count"] == 1


def _provision(tmp_path: Path, root: Path, open_session, journal, **flags: object):
    return provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=root,
        providers=("gpt", "grok"),
        adapters=ProvisioningAdapters(
            grok=_creator(
                tmp_path,
                open_session,
                journal=journal,
                retry=bool(flags.get("retry")),
            )
        ),
        stage="challenge",
        round_index=1,
    )


RATIONALE = (
    "open_session failed before the New Bot action; no Challenge bot in the profile"
)


def _reconcile_cli(tmp_path: Path, **overrides: str) -> int:
    from transcription_review_agent.desktop_orchestration import (
        __main__ as orchestration,
    )

    args = {
        "journal": str(tmp_path / "grok-bot-creation.json"),
        "request_id": REQUEST,
        "bot_name": NAME,
        "round_index": "1",
    }
    args.update(overrides)
    command = [
        "reconcile-grok-creation",
        "--journal",
        args["journal"],
        "--batch-id",
        BATCH,
        "--document-id",
        str(DOC),
        "--request-id",
        args["request_id"],
        "--bot-name",
        args["bot_name"],
        "--stage",
        "challenge",
        "--round-index",
        args["round_index"],
        "--rationale",
        RATIONALE,
        "--confirm-presubmission",
    ]
    return orchestration.main(command)


def test_reconcile_command_is_idempotent_and_does_not_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from transcription_review_agent.desktop_orchestration import (
        __main__ as orchestration,
    )

    _write_historical(tmp_path)
    before_other = json.loads(
        (tmp_path / "grok-bot-creation.json").read_text(encoding="utf-8")
    )["attempts"]["create-grok-batch-000001-482"]
    monkeypatch.setattr(
        orchestration,
        "advance_document",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("dispatch")),
    )

    assert _reconcile_cli(tmp_path) == 0
    saved = (tmp_path / "grok-bot-creation.json").read_bytes()
    assert _reconcile_cli(tmp_path) == 0
    assert (tmp_path / "grok-bot-creation.json").read_bytes() == saved
    stored = _stored(tmp_path)
    assert stored["detail"] == RATIONALE
    assert stored["history"][0]["reason"] == "creation_started"
    first = json.loads(
        (tmp_path / "grok-bot-creation.json").read_text(encoding="utf-8")
    )["attempts"]["create-grok-batch-000001-482"]
    assert first["status"] == before_other["status"]
    assert first["agent_id"] == before_other["agent_id"]
    assert first["reason"] == before_other["reason"]
    assert first["sent"] is True
    assert "dispatch" not in capsys.readouterr().err


def test_reconcile_command_refuses_without_mutation(tmp_path: Path) -> None:
    from transcription_review_agent.desktop_orchestration import (
        __main__ as orchestration,
    )

    _write_historical(tmp_path)
    before = (tmp_path / "grok-bot-creation.json").read_bytes()
    command = [
        "reconcile-grok-creation",
        "--journal",
        str(tmp_path / "grok-bot-creation.json"),
        "--batch-id",
        BATCH,
        "--document-id",
        str(DOC),
        "--request-id",
        REQUEST,
        "--bot-name",
        NAME,
        "--stage",
        "challenge",
        "--round-index",
        "1",
        "--rationale",
        RATIONALE,
    ]
    assert orchestration.main(command) == 2
    assert _reconcile_cli(tmp_path, request_id="create-grok-other") == 2
    assert _reconcile_cli(tmp_path, bot_name="VS Archive other bot") == 1
    assert (tmp_path / "grok-bot-creation.json").read_bytes() == before


def test_run_cannot_reconcile_a_historical_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_historical(tmp_path)
    before = (tmp_path / "grok-bot-creation.json").read_bytes()
    monkeypatch.setenv(
        "GROK_PRESUBMISSION_RECONCILE",
        REQUEST,
    )
    opens = {"count": 0}

    def open_session() -> object:
        opens["count"] += 1
        raise AssertionError("session opened")

    journal = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    root = tmp_path / "resources"
    challenge = resources_path(root, BATCH, DOC, stage="challenge", round_index=1)
    DocumentResourceStore(challenge).save(
        DocumentResources(
            batch_id=BATCH,
            document_id=DOC,
            codex=ProviderResource(status="ready", provider_id=CODEX_THREAD),
            grok=ProviderResource(status="absent"),
        )
    )
    result = _provision(tmp_path, root, open_session, journal)
    assert result.outcome == "uncertain"
    assert opens["count"] == 0
    assert (tmp_path / "grok-bot-creation.json").read_bytes() == before
    assert result.resources.codex.provider_id == CODEX_THREAD


def test_mismatched_bot_name_does_not_rearm(tmp_path: Path) -> None:
    journal = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    failed = _creator(
        tmp_path,
        lambda: (_ for _ in ()).throw(TransportError("host closed the pipe")),
        journal=journal,
    ).create(_request())
    assert failed.reason == "session_startup_failed"
    before = (tmp_path / "grok-bot-creation.json").read_bytes()
    other = BotCreationRequest(
        request_id=REQUEST,
        bot_name="VS Archive other bot",
        source_document_id=str(DOC),
    )
    replay = _creator(
        tmp_path,
        lambda: (_ for _ in ()).throw(AssertionError("session opened")),
        journal=journal,
        retry=True,
    ).create(other)
    assert replay.replayed is True
    assert replay.reason == "session_startup_failed"
    assert (tmp_path / "grok-bot-creation.json").read_bytes() == before


def test_stale_journal_cannot_replace_a_newer_decision(tmp_path: Path) -> None:
    _write_historical(tmp_path)
    stale = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    current = BotCreationJournal(tmp_path / "grok-bot-creation.json")
    decision = current.reconcile_unestablished(_request(), rationale=RATIONALE)
    assert decision.reason == "operator_reconciled_presubmission"
    saved = (tmp_path / "grok-bot-creation.json").read_bytes()
    replay = stale.reconcile_unestablished(_request(), rationale="stale writer")
    assert replay.replayed is True
    assert replay.reason == "operator_reconciled_presubmission"
    assert replay.detail == RATIONALE
    assert (tmp_path / "grok-bot-creation.json").read_bytes() == saved


def _write_historical(tmp_path: Path) -> None:
    (tmp_path / "grok-bot-creation.json").write_text(
        json.dumps(
            {
                "schema_version": "grok-bot-creation-journal-v1",
                "attempts": {
                    "create-grok-batch-000001-482": {
                        "agent_id": FIRST_BOT,
                        "bot_name": "VS Archive batch-000001 doc 482",
                        "ownership_evidence": "first pass",
                        "reason": "created",
                        "replayed": False,
                        "request_id": "create-grok-batch-000001-482",
                        "sent": True,
                        "status": "ready",
                    },
                    REQUEST: {
                        "agent_id": "",
                        "bot_name": NAME,
                        "ownership_evidence": "",
                        "reason": "creation_started",
                        "replayed": False,
                        "request_id": REQUEST,
                        "sent": False,
                        "status": "uncertain",
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
