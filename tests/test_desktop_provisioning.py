"""Deterministic desktop resource provisioning.

No Desktop application is launched. Codex create_thread and the Grok New Bot
dialog are scripted. Transcription senders are never constructed in these
tests unless a failure-before-dispatch case checks that fact explicitly.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription_review_agent.codex_desktop.focus import FocusObservation
from transcription_review_agent.codex_desktop.models import ForegroundWindow
from transcription_review_agent.codex_desktop.client import CodexProtocolError
from transcription_review_agent.codex_desktop.pipe import PipeCall
from transcription_review_agent.codex_desktop.thread_create import (
    CodexThreadCreator,
    ThreadCreationJournal,
    ThreadCreationRequest,
    bootstrap_prompt,
    create_thread_params,
    parse_create_thread_result,
)
from transcription_review_agent.desktop_orchestration import __main__ as orchestration
from transcription_review_agent.desktop_orchestration.provisioning import (
    ProvisioningAdapters,
    provision_document_resources,
    provision_later_grok_attempt,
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
from transcription_review_agent.grok_desktop.registry import (
    ResourceKind,
    ResourceRegistry,
)
from transcription_review_agent.review.errors import ReviewError

BATCH = "pilot-batch"
DOC = 482
OTHER = 483
SOURCE = "bootstrap-source"


def _focus() -> FocusObservation:
    window = ForegroundWindow(hwnd=1, pid=2, executable=r"C:\other\app.exe")
    return FocusObservation(before=window, after=window)


class FakeCodexTransport:
    def __init__(self, responses: list[dict[str, object]] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[tuple[str, dict[str, object]]] = []

    def call(
        self, method: str, params: dict[str, object], *, timeout_s: float
    ) -> PipeCall:
        del timeout_s
        self.calls.append((method, params))
        if not self.responses:
            raise RuntimeError("no scripted create_thread response")
        return PipeCall(response=self.responses.pop(0), focus=_focus())


class ScriptedGrokSession:
    """Minimal CDP stand-in for the New Bot dialog path."""

    def __init__(self, *, crash_after_create: bool = False) -> None:
        self.crash_after_create = crash_after_create
        self.evals: list[str] = []
        self.closed = False
        self._phase = "roster"
        self._before = [
            {"id": "11111111-1111-4111-8111-111111111111", "name": "Other Bot"}
        ]
        self._agent = "22222222-2222-4222-8222-222222222222"
        self._name = ""

    def evaluate(self, expression: str) -> object:
        self.evals.append(expression)
        if "grok-desktop:select" in expression:
            return {"ok": True}
        if "grok-desktop:preflight" in expression:
            from test_grok_desktop import greeting

            return greeting(nameMatch=True)
        if (
            "/* grok-desktop:" not in expression
            and "button[data-agent-id]" in expression
        ):
            if self._phase == "after":
                return {
                    "count": 2,
                    "rows": self._before + [{"id": self._agent, "name": self._name}],
                }
            return {"count": 1, "rows": self._before}
        if "Bot חדש" in expression:
            self._phase = "dialog"
            return {"ok": True, "count": 1}
        if 'role="dialog"' in expression and "nameOnly" in expression:
            return {
                "dialog": True,
                "checks": 0,
                "inputCount": 1,
                "buttonCodes": [
                    [0x05D1, 0x05D9, 0x05D8, 0x05D5, 0x05DC],
                    [0x05D9, 0x05E6, 0x05D9, 0x05E8, 0x05D4],
                ],
                "menuCount": 0,
                "permissionText": False,
                "nameOnly": True,
            }
        if "HTMLInputElement" in expression and "set.call" in expression:
            marker = "set.call(el, "
            start = expression.find(marker) + len(marker)
            quote = expression[start]
            end = expression.find(quote, start + 1)
            self._name = expression[start + 1 : end]
            self._phase = "after"
            if self.crash_after_create:
                raise RuntimeError("session lost after create click")
            return {"ok": True}
        return {}

    def close(self) -> None:
        self.closed = True


def _ok_create(thread_id: str = "thread-doc-482") -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": "x",
        "result": {"threadId": thread_id, "hostId": "local"},
    }


def test_create_thread_params_match_the_live_tool_contract() -> None:
    request = ThreadCreationRequest(
        request_id="create.1",
        title="Doc 482",
        prompt=bootstrap_prompt(request_id="create.1", batch_id=BATCH, document_id=DOC),
        source_thread_id=SOURCE,
    )
    params = create_thread_params(request, call_id="abc")
    assert params["tool"] == "create_thread"
    assert params["namespace"] == "codex_app"
    assert params["callerSource"] == "codex"
    assert params["threadId"] == SOURCE
    assert params["threadId"] != request.request_id
    assert params["turnId"] == "abc-envelope"
    assert "hostId" not in params
    assert set(params["arguments"]) == {"prompt", "target", "title"}
    assert params["arguments"]["target"] == {"type": "projectless"}
    assert params["arguments"]["title"] == "Doc 482"
    assert "threadId" not in params["arguments"]
    assert "create.1" in params["arguments"]["prompt"]


def test_missing_bootstrap_fails_before_journal_or_pipe(tmp_path: Path) -> None:
    transport = FakeCodexTransport([_ok_create()])
    journal = ThreadCreationJournal(tmp_path / "codex-create.json")
    creator = CodexThreadCreator(transport, journal)
    request = ThreadCreationRequest(
        request_id="create.1",
        title="Doc 482",
        prompt=bootstrap_prompt(request_id="create.1", batch_id=BATCH, document_id=DOC),
        source_thread_id="  ",
    )
    with pytest.raises(CodexProtocolError, match="bootstrap thread id is required"):
        creator.create(request)
    assert transport.calls == []
    assert not journal.path.is_file()


def test_create_result_reads_thread_id_from_the_live_wrapper() -> None:
    document = "01a22c62-9688-7511-9fcf-bc00ccaa826b"
    bootstrap = "01a22c51-6f46-7470-8942-a1c6284e6f57"
    request_id = "create.batch-000001.482.1cae87a5"
    thread_id, host_id, client = parse_create_thread_result(
        {
            "success": True,
            "contentItems": [
                {
                    "type": "inputText",
                    "text": json.dumps({"threadId": document, "hostId": "local"}),
                }
            ],
        }
    )
    assert thread_id == document
    assert thread_id not in {bootstrap, request_id}
    assert host_id == "local"
    assert client == ""


def test_malformed_create_content_stays_unbound() -> None:
    missing, host_id, client = parse_create_thread_result(
        {"success": True, "contentItems": [{"type": "inputText", "text": "{"}]}
    )
    assert missing == "" and host_id == "" and client == ""
    thread_id, host_id, client = parse_create_thread_result(
        {
            "success": True,
            "contentItems": [
                {
                    "type": "inputText",
                    "text": json.dumps(
                        {"clientThreadId": "client-1", "hostId": "local"}
                    ),
                }
            ],
        }
    )
    assert thread_id == "" and client == "client-1" and host_id == "local"


def test_parse_create_thread_rejects_client_only_id() -> None:
    thread_id, host_id, client = parse_create_thread_result(
        {"clientThreadId": "client-1", "hostId": "local"}
    )
    assert thread_id == "" and client == "client-1" and host_id == "local"


def test_new_resources_for_both_providers(tmp_path: Path) -> None:
    transport = FakeCodexTransport([_ok_create()])
    sessions: list[ScriptedGrokSession] = []

    def open_session() -> ScriptedGrokSession:
        session = ScriptedGrokSession()
        sessions.append(session)
        return session

    registry = ResourceRegistry(tmp_path / "ownership.json")
    report = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=tmp_path / "resources",
        providers=("gpt", "grok"),
        codex_source_thread_id=SOURCE,
        adapters=ProvisioningAdapters(
            codex=CodexThreadCreator(
                transport, ThreadCreationJournal(tmp_path / "codex-create.json")
            ),
            grok=GrokBotCreator(
                open_session=open_session,
                journal=BotCreationJournal(tmp_path / "grok-create.json"),
                registry=registry,
                sleeper=lambda _s: None,
                roster_timeout=0.0,
                preflight_timeout=0.0,
            ),
            ownership_registry=registry,
        ),
    )
    assert report.outcome == "ready"
    assert set(report.created) == {"gpt", "grok"}
    assert report.resources.codex.provider_id == "thread-doc-482"
    assert report.resources.grok.provider_id.startswith("2222")
    assert transport.calls and transport.calls[0][1]["tool"] == "create_thread"
    assert transport.calls[0][1]["threadId"] == SOURCE
    assert transport.calls[0][1]["threadId"] != report.resources.codex.request_id
    assert report.resources.codex.provider_id != SOURCE
    assert sessions and sessions[0].closed
    owned = registry.get(f"grok-bot-{BATCH}-{DOC}")
    assert owned.kind is ResourceKind.GROK_BOT
    assert owned.source_document_id == str(DOC)
    assert "New Bot dialog" in owned.ownership_evidence
    codex = registry.get(f"codex-thread-{BATCH}-{DOC}")
    assert codex.kind is ResourceKind.CODEX_THREAD
    assert codex.provider_id == "thread-doc-482"


def test_ready_document_thread_is_reused_without_create(tmp_path: Path) -> None:
    document = "01a22c62-9688-7511-9fcf-bc00ccaa826b"
    store = DocumentResourceStore(resources_path(tmp_path / "resources", BATCH, DOC))
    store.save(
        DocumentResources(
            batch_id=BATCH,
            document_id=DOC,
            codex=ProviderResource(
                status="ready",
                request_id="create.batch-000001.482.1cae87a5",
                provider_id=document,
                display_name="VS Archive batch-000001 document 482",
                host_id="local",
                ownership_evidence="read_thread",
            ),
            grok=ProviderResource(status="absent"),
        )
    )
    transport = FakeCodexTransport([_ok_create("should-not-run")])
    report = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=tmp_path / "resources",
        providers=("gpt",),
        adapters=ProvisioningAdapters(
            codex=CodexThreadCreator(
                transport, ThreadCreationJournal(tmp_path / "codex-create.json")
            )
        ),
        codex_source_thread_id=SOURCE,
    )
    assert report.outcome == "ready"
    assert report.created == ()
    assert transport.calls == []
    assert report.resources.codex.provider_id == document
    assert report.resources.codex.provider_id != SOURCE
    assert report.resources.grok.status == "absent"
    assert not (tmp_path / "codex-create.json").is_file()


def test_ownership_and_persistence_round_trip(tmp_path: Path) -> None:
    transport = FakeCodexTransport([_ok_create("thread-A")])
    registry = ResourceRegistry(tmp_path / "ownership.json")
    report = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=tmp_path / "resources",
        providers=("gpt",),
        codex_source_thread_id=SOURCE,
        adapters=ProvisioningAdapters(
            codex=CodexThreadCreator(
                transport, ThreadCreationJournal(tmp_path / "codex-create.json")
            ),
            ownership_registry=registry,
        ),
    )
    path = resources_path(tmp_path / "resources", BATCH, DOC)
    loaded = DocumentResourceStore(path).load()
    assert loaded is not None
    assert loaded.codex.provider_id == "thread-A"
    assert loaded.codex.provider_id != SOURCE
    assert transport.calls[0][1]["threadId"] == SOURCE
    assert loaded.codex.request_id != SOURCE
    assert loaded.codex.ownership_evidence
    assert registry.get(f"codex-thread-{BATCH}-{DOC}").provider_id == "thread-A"
    assert report.resources.codex.request_id


def test_resume_does_not_create_again(tmp_path: Path) -> None:
    transport = FakeCodexTransport([_ok_create(), _ok_create("should-not-run")])
    opens = {"count": 0}

    def open_session() -> ScriptedGrokSession:
        opens["count"] += 1
        return ScriptedGrokSession()

    registry = ResourceRegistry(tmp_path / "ownership.json")
    adapters = ProvisioningAdapters(
        codex=CodexThreadCreator(
            transport, ThreadCreationJournal(tmp_path / "codex-create.json")
        ),
        grok=GrokBotCreator(
            open_session=open_session,
            journal=BotCreationJournal(tmp_path / "grok-create.json"),
            registry=registry,
            sleeper=lambda _s: None,
            roster_timeout=0.0,
            preflight_timeout=0.0,
        ),
        ownership_registry=registry,
    )
    first = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=tmp_path / "resources",
        providers=("gpt", "grok"),
        codex_source_thread_id=SOURCE,
        adapters=adapters,
    )
    second = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=tmp_path / "resources",
        providers=("gpt", "grok"),
        codex_source_thread_id=SOURCE,
        adapters=adapters,
    )
    assert first.outcome == second.outcome == "ready"
    assert first.created == ("gpt", "grok")
    assert second.created == ()
    assert len(transport.calls) == 1
    assert opens["count"] == 1
    assert first.resources.codex.provider_id == second.resources.codex.provider_id
    assert first.resources.grok.provider_id == second.resources.grok.provider_id


def test_uncertain_codex_creation_is_not_retried(tmp_path: Path) -> None:
    transport = FakeCodexTransport(
        [
            {
                "jsonrpc": "2.0",
                "id": "x",
                "result": {"clientThreadId": "pending-client"},
            }
        ]
    )
    creator = CodexThreadCreator(
        transport, ThreadCreationJournal(tmp_path / "codex-create.json")
    )
    first = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=tmp_path / "resources",
        providers=("gpt",),
        codex_source_thread_id=SOURCE,
        adapters=ProvisioningAdapters(codex=creator),
    )
    assert first.outcome == "uncertain"
    assert first.resources.codex.provider_id == ""
    second = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=tmp_path / "resources",
        providers=("gpt",),
        codex_source_thread_id=SOURCE,
        adapters=ProvisioningAdapters(
            codex=CodexThreadCreator(
                FakeCodexTransport([_ok_create("new")]),
                ThreadCreationJournal(tmp_path / "codex-create.json"),
            )
        ),
    )
    assert second.outcome == "uncertain"
    assert second.created == ()
    assert second.resources.codex.provider_id == ""


def test_uncertain_grok_creation_after_click_is_not_retried(tmp_path: Path) -> None:
    opens = {"count": 0}

    def open_session() -> ScriptedGrokSession:
        opens["count"] += 1
        return ScriptedGrokSession(crash_after_create=True)

    journal = BotCreationJournal(tmp_path / "grok-create.json")
    registry = ResourceRegistry(tmp_path / "ownership.json")
    first = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=tmp_path / "resources",
        providers=("grok",),
        adapters=ProvisioningAdapters(
            grok=GrokBotCreator(
                open_session=open_session,
                journal=journal,
                registry=registry,
                sleeper=lambda _s: None,
                roster_timeout=0.0,
                preflight_timeout=0.0,
            )
        ),
    )
    assert first.outcome == "uncertain"
    assert first.resources.grok.provider_id == ""
    second = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=tmp_path / "resources",
        providers=("grok",),
        adapters=ProvisioningAdapters(
            grok=GrokBotCreator(
                open_session=open_session,
                journal=journal,
                registry=registry,
                sleeper=lambda _s: None,
                roster_timeout=0.0,
                preflight_timeout=0.0,
            )
        ),
    )
    assert second.outcome == "uncertain"
    assert opens["count"] == 1


def test_provider_and_document_isolation(tmp_path: Path) -> None:
    transport = FakeCodexTransport([_ok_create("thread-482"), _ok_create("thread-483")])
    registry = ResourceRegistry(tmp_path / "ownership.json")
    journal = ThreadCreationJournal(tmp_path / "codex-create.json")
    one = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=tmp_path / "resources",
        providers=("gpt",),
        codex_source_thread_id=SOURCE,
        adapters=ProvisioningAdapters(
            codex=CodexThreadCreator(transport, journal),
            ownership_registry=registry,
        ),
    )
    two = provision_document_resources(
        batch_id=BATCH,
        document_id=OTHER,
        store_root=tmp_path / "resources",
        providers=("gpt",),
        codex_source_thread_id=SOURCE,
        adapters=ProvisioningAdapters(
            codex=CodexThreadCreator(transport, journal),
            ownership_registry=registry,
        ),
    )
    assert one.resources.codex.provider_id != two.resources.codex.provider_id
    assert one.resources.codex.request_id != two.resources.codex.request_id
    assert resources_path(tmp_path / "resources", BATCH, DOC) != resources_path(
        tmp_path / "resources", BATCH, OTHER
    )
    assert registry.get(f"codex-thread-{BATCH}-{DOC}").source_document_id == str(DOC)
    assert registry.get(f"codex-thread-{BATCH}-{OTHER}").source_document_id == str(
        OTHER
    )


def test_resources_reuse_across_first_pass_and_challenge_stages(tmp_path: Path) -> None:
    transport = FakeCodexTransport([_ok_create("shared-thread")])
    registry = ResourceRegistry(tmp_path / "ownership.json")
    adapters = ProvisioningAdapters(
        codex=CodexThreadCreator(
            transport, ThreadCreationJournal(tmp_path / "codex-create.json")
        ),
        ownership_registry=registry,
    )
    first_pass = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=tmp_path / "resources",
        providers=("gpt",),
        codex_source_thread_id=SOURCE,
        adapters=adapters,
    )
    # A later first-pass provision reuses the recorded thread. Challenge
    # rounds use a separate resource file and are covered on their own.
    challenge = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=tmp_path / "resources",
        providers=("gpt",),
        codex_source_thread_id=SOURCE,
        adapters=adapters,
    )
    assert first_pass.resources.codex.provider_id == "shared-thread"
    assert challenge.resources.codex.provider_id == "shared-thread"
    assert len(transport.calls) == 1


def test_challenge_resources_stay_distinct_and_resume(tmp_path: Path) -> None:
    transport = FakeCodexTransport(
        [_ok_create("first-thread"), _ok_create("challenge-thread")]
    )
    journal = ThreadCreationJournal(tmp_path / "codex-create.json")
    registry = ResourceRegistry(tmp_path / "ownership.json")
    root = tmp_path / "resources"
    recovered = tmp_path / "recovered-grok.raw.txt"
    recovered.write_bytes(b"operator-recovered grok first pass")

    def adapters(active: FakeCodexTransport) -> ProvisioningAdapters:
        return ProvisioningAdapters(
            codex=CodexThreadCreator(active, journal),
            ownership_registry=registry,
        )

    first = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=root,
        providers=("gpt",),
        codex_source_thread_id=SOURCE,
        adapters=adapters(transport),
    )
    first_bytes = resources_path(root, BATCH, DOC).read_bytes()
    challenge = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=root,
        providers=("gpt",),
        codex_source_thread_id=SOURCE,
        adapters=adapters(transport),
        stage="challenge",
        round_index=1,
    )
    resumed = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=root,
        providers=("gpt",),
        codex_source_thread_id=SOURCE,
        adapters=adapters(FakeCodexTransport([_ok_create("should-not-create")])),
        stage="challenge",
        round_index=1,
    )
    assert first.resources.codex.provider_id == "first-thread"
    assert challenge.resources.codex.provider_id == "challenge-thread"
    assert resumed.created == ()
    assert resumed.resources.codex.provider_id == "challenge-thread"
    assert resumed.resources.codex.request_id == challenge.resources.codex.request_id
    assert resources_path(root, BATCH, DOC).read_bytes() == first_bytes
    assert recovered.read_bytes() == b"operator-recovered grok first pass"
    assert resources_path(
        root, BATCH, DOC, stage="challenge", round_index=1
    ) != resources_path(root, BATCH, DOC, stage="challenge", round_index=2)
    assert len(transport.calls) == 2
    params = transport.calls[1][1]
    assert params["threadId"] == SOURCE
    assert params["arguments"]["title"].endswith("challenge r01")
    assert "challenge round 1" in params["arguments"]["prompt"]
    assert registry.get(f"codex-thread-{BATCH}-{DOC}").provider_id == "first-thread"
    assert (
        registry.get(f"codex-thread-{BATCH}-{DOC}-challenge-r01").provider_id
        == "challenge-thread"
    )


def test_uncertain_challenge_creation_does_not_duplicate(tmp_path: Path) -> None:
    root = tmp_path / "resources"
    first_path = resources_path(root, BATCH, DOC)
    DocumentResourceStore(first_path).save(
        DocumentResources(
            batch_id=BATCH,
            document_id=DOC,
            codex=ProviderResource(
                status="ready",
                provider_id="first-thread",
                request_id="create-first",
                display_name="first",
            ),
            grok=ProviderResource(status="absent"),
        )
    )
    before = first_path.read_bytes()
    journal = tmp_path / "codex-create.json"
    uncertain = FakeCodexTransport(
        [
            {
                "jsonrpc": "2.0",
                "id": "x",
                "result": {"clientThreadId": "pending-client"},
            }
        ]
    )
    first = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=root,
        providers=("gpt",),
        codex_source_thread_id=SOURCE,
        adapters=ProvisioningAdapters(
            codex=CodexThreadCreator(uncertain, ThreadCreationJournal(journal))
        ),
        stage="challenge",
        round_index=1,
    )
    assert first.outcome == "uncertain"
    assert first.resources.codex.provider_id == ""
    resources_path(root, BATCH, DOC, stage="challenge", round_index=1).unlink()
    duplicate = FakeCodexTransport([_ok_create("duplicate-thread")])
    second = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=root,
        providers=("gpt",),
        codex_source_thread_id=SOURCE,
        adapters=ProvisioningAdapters(
            codex=CodexThreadCreator(duplicate, ThreadCreationJournal(journal))
        ),
        stage="challenge",
        round_index=1,
    )
    assert second.outcome == "uncertain"
    assert second.resources.codex.provider_id == ""
    assert duplicate.calls == []
    assert len(uncertain.calls) == 1
    assert first_path.read_bytes() == before


def test_resumed_challenge_senders_use_recorded_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "resources"
    first_path = resources_path(root, BATCH, DOC)
    DocumentResourceStore(first_path).save(
        DocumentResources(
            batch_id=BATCH,
            document_id=DOC,
            codex=ProviderResource(
                status="ready",
                provider_id="first-thread",
                request_id="create-first",
                display_name="first",
            ),
            grok=ProviderResource(status="absent"),
        )
    )
    DocumentResourceStore(
        resources_path(root, BATCH, DOC, stage="challenge", round_index=1)
    ).save(
        DocumentResources(
            batch_id=BATCH,
            document_id=DOC,
            codex=ProviderResource(
                status="ready",
                provider_id="challenge-thread",
                request_id="create.pilot-batch.482.challenge.r01",
                display_name="challenge",
            ),
            grok=ProviderResource(status="absent"),
        )
    )
    before = first_path.read_bytes()
    recovered = tmp_path / "recovered-grok.raw.txt"
    recovered.write_bytes(b"operator-recovered grok first pass")
    seen: dict[str, object] = {}

    def fake_build(_args: object, **kwargs: object) -> dict[str, str]:
        seen.update(kwargs)
        return {"gpt": "challenge-sender"}

    monkeypatch.setattr(orchestration, "build_senders", fake_build)
    monkeypatch.setattr(
        orchestration,
        "CodexThreadCreator",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("created")),
    )
    args = orchestration._parser().parse_args(
        _resource_argv(
            tmp_path,
            "--providers",
            "gpt",
            "--codex-thread-id",
            "first-thread",
            "--codex-journal",
            str(tmp_path / "codex-attempts.json"),
            "--codex-bootstrap-thread-id",
            SOURCE,
        )
    )
    senders = orchestration.challenge_senders_for(args, 1)
    assert senders == {"gpt": "challenge-sender"}
    assert seen["codex_thread_id"] == "challenge-thread"
    assert first_path.read_bytes() == before
    assert recovered.read_bytes() == b"operator-recovered grok first pass"


def test_failure_before_dispatch_does_not_build_senders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from transcription_review_agent.review.errors import ReviewError

    built: list[str] = []

    def explode(_args: object) -> dict[str, object]:
        built.append("senders")
        raise AssertionError("senders must not be built")

    monkeypatch.setattr(orchestration, "build_senders", explode)
    monkeypatch.setattr(
        orchestration,
        "provision_if_needed",
        lambda _args: (_ for _ in ()).throw(
            ReviewError("resource provisioning uncertain: create_uncertain")
        ),
    )
    monkeypatch.setenv("DESKTOP_DISPATCH_CONFIRM", "1")
    monkeypatch.setenv("DESKTOP_RESOURCE_CONFIRM", "1")
    monkeypatch.setenv("GROK_ISO_CONFIRM", "1")
    monkeypatch.setenv("GROK_IMAGE_SUBMIT", "1")
    code = orchestration.main(
        [
            "run",
            "--batches-dir",
            str(tmp_path / "batches"),
            "--reviews-dir",
            str(tmp_path / "reviews"),
            "--batch-id",
            BATCH,
            "--document-id",
            str(DOC),
            "--queue-root",
            "D:\\queue",
            "--preservation-dir",
            str(tmp_path / "raw"),
            "--packet-dir",
            str(tmp_path / "pending"),
            "--resource-dir",
            str(tmp_path / "resources"),
            "--providers",
            "gpt",
            "--codex-journal",
            str(tmp_path / "codex-attempts.json"),
            "--codex-bootstrap-thread-id",
            SOURCE,
        ]
    )
    assert code == 1
    assert built == []


def test_live_command_refuses_resource_creation_without_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DESKTOP_DISPATCH_CONFIRM", "1")
    monkeypatch.delenv("DESKTOP_RESOURCE_CONFIRM", raising=False)
    code = orchestration.main(
        [
            "run",
            "--batches-dir",
            str(tmp_path / "batches"),
            "--reviews-dir",
            str(tmp_path / "reviews"),
            "--batch-id",
            BATCH,
            "--document-id",
            str(DOC),
            "--queue-root",
            "D:\\queue",
            "--preservation-dir",
            str(tmp_path / "raw"),
            "--packet-dir",
            str(tmp_path / "pending"),
            "--resource-dir",
            str(tmp_path / "resources"),
            "--providers",
            "gpt",
            "--codex-journal",
            str(tmp_path / "codex-attempts.json"),
        ]
    )
    assert code == 2
    monkeypatch.setenv("DESKTOP_RESOURCE_CONFIRM", "1")
    code = orchestration.main(
        [
            "run",
            "--batches-dir",
            str(tmp_path / "batches"),
            "--reviews-dir",
            str(tmp_path / "reviews"),
            "--batch-id",
            BATCH,
            "--document-id",
            str(DOC),
            "--queue-root",
            "D:\\queue",
            "--preservation-dir",
            str(tmp_path / "raw"),
            "--packet-dir",
            str(tmp_path / "pending"),
            "--resource-dir",
            str(tmp_path / "resources"),
            "--providers",
            "gpt",
            "--codex-journal",
            str(tmp_path / "codex-attempts.json"),
        ]
    )
    assert code == 2
    assert "bootstrap thread id" in capsys.readouterr().err


def test_grok_journal_reuses_ready_bot_without_opening_session(tmp_path: Path) -> None:
    journal = BotCreationJournal(tmp_path / "grok-create.json")
    request = BotCreationRequest(
        request_id="create-1",
        bot_name="VS Archive pilot doc 482",
        source_document_id=str(DOC),
    )
    journal.reserve(request)
    from transcription_review_agent.grok_desktop.create_bot import BotCreationResult

    journal.finish(
        BotCreationResult(
            status="ready",
            request_id="create-1",
            agent_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            bot_name=request.bot_name,
            reason="created",
            sent=True,
            ownership_evidence="test",
        )
    )
    opens = {"count": 0}

    def open_session() -> ScriptedGrokSession:
        opens["count"] += 1
        return ScriptedGrokSession()

    creator = GrokBotCreator(
        open_session=open_session,
        journal=journal,
        registry=ResourceRegistry(tmp_path / "ownership.json"),
    )
    result = creator.create(request)
    assert result.status == "ready"
    assert result.replayed is True
    assert opens["count"] == 0


def _save_ready(
    tmp_path: Path,
    *,
    codex_id: str = "",
    grok_id: str = "",
    grok_name: str = "",
) -> None:
    grok = (
        ProviderResource(
            status="ready",
            provider_id=grok_id,
            display_name=grok_name,
            request_id="prior",
            ownership_evidence="test",
        )
        if grok_id
        else ProviderResource(status="absent")
    )
    orchestration_resources = DocumentResources(
        batch_id=BATCH,
        document_id=DOC,
        codex=(
            ProviderResource(
                status="ready",
                provider_id=codex_id,
                request_id="prior",
                ownership_evidence="test",
            )
            if codex_id
            else ProviderResource(status="absent")
        ),
        grok=grok,
    )
    DocumentResourceStore(resources_path(tmp_path / "resources", BATCH, DOC)).save(
        orchestration_resources
    )


def _resource_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "run",
        "--batches-dir",
        str(tmp_path / "batches"),
        "--reviews-dir",
        str(tmp_path / "reviews"),
        "--batch-id",
        BATCH,
        "--document-id",
        str(DOC),
        "--queue-root",
        r"D:\queue\tasks",
        "--preservation-dir",
        str(tmp_path / "raw"),
        "--packet-dir",
        str(tmp_path / "pending"),
        "--resource-dir",
        str(tmp_path / "resources"),
        *extra,
    ]


def test_conflicting_codex_thread_id_fails_before_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_ready(tmp_path, codex_id="thread-recorded")
    monkeypatch.setattr(
        orchestration,
        "CodexThreadCreator",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("thread created")),
    )
    args = orchestration._parser().parse_args(
        _resource_argv(
            tmp_path,
            "--providers",
            "gpt",
            "--codex-thread-id",
            "thread-other",
            "--codex-journal",
            str(tmp_path / "codex-attempts.json"),
        )
    )
    with pytest.raises(ReviewError, match="codex thread id conflicts"):
        orchestration.provision_if_needed(args)
    stored = DocumentResourceStore(
        resources_path(tmp_path / "resources", BATCH, DOC)
    ).load()
    assert stored is not None
    assert stored.codex.provider_id == "thread-recorded"


def test_missing_grok_name_reuses_recorded_bot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_ready(
        tmp_path,
        grok_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        grok_name="VS Archive pilot doc 482",
    )
    monkeypatch.setattr(
        orchestration,
        "GrokBotCreator",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("bot created")),
    )
    args = orchestration._parser().parse_args(
        _resource_argv(
            tmp_path,
            "--providers",
            "grok",
            "--grok-agent-id",
            "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        )
    )
    report = orchestration.provision_if_needed(args)
    assert report["created"] == []
    assert args.grok_agent_id == "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    assert args.grok_bot_name == "VS Archive pilot doc 482"


def test_explicit_grok_id_without_a_name_does_not_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        orchestration,
        "GrokBotCreator",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("bot created")),
    )
    args = orchestration._parser().parse_args(
        _resource_argv(
            tmp_path,
            "--providers",
            "grok",
            "--grok-agent-id",
            "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        )
    )
    with pytest.raises(ReviewError, match="no recorded resource supplies it"):
        orchestration.provision_if_needed(args)


def test_malformed_create_result_is_not_retried(tmp_path: Path) -> None:
    class MalformedSession(ScriptedGrokSession):
        def evaluate(self, expression: str) -> object:
            if "HTMLInputElement" in expression and "set.call" in expression:
                self.evals.append(expression)
                return ["not-a-result"]
            return super().evaluate(expression)

    opens = {"count": 0}

    def open_session() -> MalformedSession:
        opens["count"] += 1
        return MalformedSession()

    journal = BotCreationJournal(tmp_path / "grok-create.json")
    creator = GrokBotCreator(
        open_session=open_session,
        journal=journal,
        registry=ResourceRegistry(tmp_path / "ownership.json"),
        sleeper=lambda _s: None,
        roster_timeout=0.0,
        preflight_timeout=0.0,
    )
    request = BotCreationRequest(
        request_id="create-malformed",
        bot_name="VS Archive pilot doc 482",
        source_document_id=str(DOC),
    )
    first = creator.create(request)
    second = creator.create(request)
    assert first.status == "uncertain"
    assert first.reason == "create_result_malformed"
    assert first.sent is True
    assert second.replayed is True
    assert second.status == "uncertain"
    assert opens["count"] == 1


def _confirm_desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESKTOP_DISPATCH_CONFIRM", "1")
    monkeypatch.setenv("DESKTOP_RESOURCE_CONFIRM", "1")


def _mounted_queue(tmp_path: Path) -> tuple[Path, str]:
    mount = tmp_path / "mnt"
    (mount / "d").mkdir(parents=True)
    return mount, r"D:\queue\tasks"


def test_missing_bundle_does_not_provision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _confirm_desktop(monkeypatch)
    constructed: list[str] = []
    monkeypatch.setattr(
        orchestration,
        "CodexThreadCreator",
        lambda *_a, **_k: constructed.append("codex"),
    )
    mount, queue = _mounted_queue(tmp_path)
    code = orchestration.main(
        _resource_argv(
            tmp_path,
            "--providers",
            "gpt",
            "--codex-journal",
            str(tmp_path / "codex-attempts.json"),
            "--codex-bootstrap-thread-id",
            SOURCE,
            "--mount-root",
            str(mount),
            "--queue-root",
            queue,
        )
    )
    assert code == 1
    assert constructed == []
    assert "manifest" in capsys.readouterr().err


def test_sealed_page_reaches_provision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_review_workflow import BATCH_ID, DOCUMENT_ID, _png, _seal

    _confirm_desktop(monkeypatch)
    _seal(tmp_path / "batches", [_png(8, 8)])
    seen: list[str] = []
    monkeypatch.setattr(
        orchestration,
        "provision_if_needed",
        lambda _args: seen.append("provision") or {"outcome": "ready", "created": []},
    )
    monkeypatch.setattr(
        orchestration,
        "build_senders",
        lambda _args: seen.append("senders") or {},
    )

    def _advance(*_args: object, **_kwargs: object) -> object:
        seen.append("advance")
        raise ReviewError("stop after preflight")

    monkeypatch.setattr(orchestration, "advance_document", _advance)
    mount, queue = _mounted_queue(tmp_path)
    code = orchestration.main(
        [
            "run",
            "--batches-dir",
            str(tmp_path / "batches"),
            "--reviews-dir",
            str(tmp_path / "reviews"),
            "--batch-id",
            BATCH_ID,
            "--document-id",
            str(DOCUMENT_ID),
            "--queue-root",
            queue,
            "--preservation-dir",
            str(tmp_path / "raw"),
            "--packet-dir",
            str(tmp_path / "pending"),
            "--resource-dir",
            str(tmp_path / "resources"),
            "--providers",
            "gpt",
            "--codex-journal",
            str(tmp_path / "codex-attempts.json"),
            "--codex-bootstrap-thread-id",
            SOURCE,
            "--mount-root",
            str(mount),
        ]
    )
    assert code == 1
    assert seen == ["provision", "senders", "advance"]


def test_multi_page_bundle_does_not_provision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from test_review_workflow import BATCH_ID, DOCUMENT_ID, _png, _seal

    _confirm_desktop(monkeypatch)
    _seal(tmp_path / "batches", [_png(8, 8), _png(8, 8)])
    seen: list[str] = []
    monkeypatch.setattr(
        orchestration,
        "provision_if_needed",
        lambda _args: seen.append("provision") or {},
    )
    mount, queue = _mounted_queue(tmp_path)
    code = orchestration.main(
        [
            "run",
            "--batches-dir",
            str(tmp_path / "batches"),
            "--reviews-dir",
            str(tmp_path / "reviews"),
            "--batch-id",
            BATCH_ID,
            "--document-id",
            str(DOCUMENT_ID),
            "--queue-root",
            queue,
            "--preservation-dir",
            str(tmp_path / "raw"),
            "--packet-dir",
            str(tmp_path / "pending"),
            "--resource-dir",
            str(tmp_path / "resources"),
            "--providers",
            "gpt",
            "--codex-journal",
            str(tmp_path / "codex-attempts.json"),
            "--codex-bootstrap-thread-id",
            SOURCE,
            "--mount-root",
            str(mount),
        ]
    )
    assert code == 1
    assert seen == []
    assert "one sealed page" in capsys.readouterr().err


def test_later_attempt_provisions_a_fresh_grok_bot(tmp_path: Path) -> None:
    agents = [
        "22222222-2222-4222-8222-222222222222",
        "33333333-3333-4333-8333-333333333333",
    ]
    opens = {"count": 0}

    def open_session() -> ScriptedGrokSession:
        session = ScriptedGrokSession()
        session._agent = agents[opens["count"]]
        opens["count"] += 1
        return session

    registry = ResourceRegistry(tmp_path / "ownership.json")
    journal = BotCreationJournal(tmp_path / "grok-create.json")
    adapters = ProvisioningAdapters(
        grok=GrokBotCreator(
            open_session=open_session,
            journal=journal,
            registry=registry,
            sleeper=lambda _seconds: None,
            roster_timeout=0.0,
            preflight_timeout=0.0,
        )
    )
    root = tmp_path / "resources"
    first = provision_document_resources(
        batch_id=BATCH,
        document_id=DOC,
        store_root=root,
        providers=("grok",),
        adapters=adapters,
    )
    original = resources_path(root, BATCH, DOC).read_bytes()
    occupied, later = provision_later_grok_attempt(
        batch_id=BATCH,
        document_id=DOC,
        store_root=root,
        attempt=2,
        adapters=adapters,
    )
    assert opens["count"] == 2
    assert occupied.provider_id == first.resources.grok.provider_id
    assert later.outcome == "ready"
    assert later.resources.grok.provider_id == agents[1]
    assert later.resources.grok.provider_id != occupied.provider_id
    assert later.resources.grok.display_name.endswith(" a02")
    assert later.resources.grok.request_id.endswith("-a02")
    assert resources_path(root, BATCH, DOC).read_bytes() == original
    reused_occupied, reused = provision_later_grok_attempt(
        batch_id=BATCH,
        document_id=DOC,
        store_root=root,
        attempt=2,
        adapters=ProvisioningAdapters(grok=None),
    )
    assert opens["count"] == 2
    assert reused.resources.grok.provider_id == later.resources.grok.provider_id
    assert reused.created == ()
    assert reused_occupied.provider_id == occupied.provider_id
    assert resources_path(root, BATCH, DOC).read_bytes() == original
