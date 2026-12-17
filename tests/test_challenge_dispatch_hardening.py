"""Challenge dispatch hardening. Providers and Desktop apps are mocked."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.codex_desktop.client import CodexDesktopClient
from transcription_review_agent.codex_desktop.journal import AttemptJournal
from transcription_review_agent.codex_desktop.thread_create import (
    CodexThreadCreator,
    ThreadCreationJournal,
)
from transcription_review_agent.desktop_orchestration.provisioning import (
    ProvisioningAdapters,
    provision_document_resources,
)
from transcription_review_agent.desktop_orchestration.resources import resources_path
from transcription_review_agent.desktop_orchestration.senders import (
    CodexDesktopSender,
    GrokDesktopSender,
    windows_attachment,
)
from transcription_review_agent.grok_desktop.adapter import GrokDesktopAdapter
from transcription_review_agent.grok_desktop.create_bot import (
    BotCreationJournal,
    GrokBotCreator,
)
from transcription_review_agent.grok_desktop.image_dispatch import (
    plan_grok_image_dispatch,
)
from transcription_review_agent.grok_desktop.models import (
    ExchangeRequest,
    ExchangeResult,
    ExchangeStatus,
)
from transcription_review_agent.grok_desktop.registry import ResourceRegistry
from transcription_review_agent.grok_desktop.transcript import poll_expression
from transcription_review_agent.review.desktop_dispatch import (
    DispatchReply,
    DispatchTask,
    PreparedSend,
    dispatch_challenge_batch,
    dispatch_task,
)
from transcription_review_agent.review.document_run import advance_document
from transcription_review_agent.review.errors import ReviewIntegrityError
from transcription_review_agent.review.jpegutil import encode_grayscale_dc_jpeg
from transcription_review_agent.review.models import WorkRequest
from test_desktop_dispatch import Rig, _challenge_root, _dispatch
from test_desktop_e2e import QUEUE, _mount
from test_desktop_provisioning import (
    FakeCodexTransport,
    ScriptedGrokSession,
    _ok_create,
)
from test_grok_desktop import (
    AGENT,
    REQUEST_ID,
    Clock,
    FakeSession,
    request,
    turn_poll,
)
from test_review_workflow import BATCH_ID, DOCUMENT_ID, _controller as _jpeg_controller
from test_grok_image_dispatch import _EXAMPLE, _RULES, _SCHEMA

SHA = "bd6795147000693795d2c0ca1993521c48970d615c68a91a467ac01a29ae4a59"
DERIVED = b"derived-page-bytes"


def _work(provider: str, *, document_id: int = 7) -> WorkRequest:
    task_id = f"batch-000903:{document_id}:challenge:r1:{provider}:a1"
    return WorkRequest(
        provider=provider,  # type: ignore[arg-type]
        provider_interface="GPT_WORK" if provider == "gpt" else "GROK",  # type: ignore[arg-type]
        task_id=task_id,
        job_id=f"job:{task_id}",
        batch_id="batch-000903",
        document_id=document_id,
        stage="challenge",
        round_index=1,
        attempt=1,
        source_bundle_sha256=SHA,
        output_relative_path=f"challenge_round_01/output/challenge_{provider}.json",
        page_ids=["page_002"],
        forbidden_inputs=["archive_transcription_of_this_document"],
    )


def _task_dir(root: Path, provider: str) -> DispatchTask:
    work = _work(provider)
    task = root / provider
    task.mkdir(parents=True)
    (task / "output").mkdir()
    return DispatchTask(
        request=work,
        task_dir=task,
        windows_task_dir=f"D:\\queue\\{provider}",
        output_path=task / "output" / f"challenge_{provider}.json",
        packet_dir=root / "packets" / provider,
        windows_packet_dir=f"D:\\packets\\{provider}",
        evidence_sha256=(),
        forbidden_texts=(),
    )


class _Order:
    def __init__(self, *, fail: str = "") -> None:
        self.events: list[tuple[str, str]] = []
        self.fail = fail

    def prepare(self, task: DispatchTask) -> PreparedSend:
        self.events.append(("prepare", task.provider))
        if task.provider == self.fail:
            raise ReviewIntegrityError("grok attachment preparation failed")
        return PreparedSend(
            request_id=task.request_id,
            message=f"request_id: {task.request_id}\n",
            attachments=(),
            mechanism="stub",
        )

    def send(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
        del prepared
        self.events.append(("send", task.provider))
        return DispatchReply("uncertain", "", "timeout_after_send", {})


def test_both_providers_are_prepared_before_either_is_sent(tmp_path: Path) -> None:
    sender = _Order()
    preservation = tmp_path / "raw"
    original = sender.prepare

    def prepare_sees_no_attempt(task: DispatchTask) -> PreparedSend:
        if task.provider == "grok":
            assert not list(preservation.rglob("*.attempt.json"))
        return original(task)

    sender.prepare = prepare_sees_no_attempt  # type: ignore[method-assign]
    records = dispatch_challenge_batch(
        [(sender, _task_dir(tmp_path, "gpt")), (sender, _task_dir(tmp_path, "grok"))],
        preservation_dir=preservation,
        validate=lambda _raw, _request: None,
    )
    assert [item.outcome for item in records] == ["uncertain", "uncertain"]
    assert sender.events == [
        ("prepare", "gpt"),
        ("prepare", "grok"),
        ("send", "gpt"),
        ("send", "grok"),
    ]


def test_grok_preparation_failure_submits_nothing(tmp_path: Path) -> None:
    sender = _Order(fail="grok")
    preservation = tmp_path / "raw"
    with pytest.raises(ReviewIntegrityError, match="grok attachment"):
        dispatch_challenge_batch(
            [
                (sender, _task_dir(tmp_path, "gpt")),
                (sender, _task_dir(tmp_path, "grok")),
            ],
            preservation_dir=preservation,
            validate=lambda _raw, _request: None,
        )
    assert sender.events == [("prepare", "gpt"), ("prepare", "grok")]
    assert not list(preservation.rglob("*.attempt.json"))
    assert not list(preservation.rglob("*.raw.txt"))


def test_uncertain_challenge_dispatch_does_not_resend(tmp_path: Path) -> None:
    registry = ResourceRegistry(tmp_path / "registry.json")
    submitted: list[str] = []

    class Journaled:
        def prepare(self, task: DispatchTask) -> PreparedSend:
            return PreparedSend(
                request_id=task.request_id,
                message=f"request_id: {task.request_id}\n",
                attachments=(),
                mechanism="stub",
            )

        def send(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
            exchange = ExchangeRequest(
                agent_id=AGENT,
                bot_name="pilot",
                message=prepared.message,
                request_id=prepared.request_id,
            )
            replay = registry.begin_attempt(exchange)
            if replay is not None:
                raise AssertionError("an existing attempt called send")
            submitted.append(task.request_id)
            registry.finish_attempt(
                ExchangeResult(
                    status=ExchangeStatus.UNCERTAIN,
                    sent=True,
                    request_id=exchange.request_id,
                    agent_id=exchange.agent_id,
                    reason="timeout_after_send",
                )
            )
            return DispatchReply("uncertain", "", "timeout_after_send", {})

        def recover(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
            del task
            exchange = ExchangeRequest(
                agent_id=AGENT,
                bot_name="pilot",
                message=prepared.message,
                request_id=prepared.request_id,
            )
            replay = registry.replay_attempt(exchange)
            reason = replay.reason if replay is not None else "recovery_without_attempt"
            return DispatchReply("uncertain", "", reason or "replayed", {})

    sender = Journaled()
    items = [(sender, _task_dir(tmp_path, "gpt"))]
    first = dispatch_challenge_batch(
        items,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    second = dispatch_challenge_batch(
        items,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert first[0].outcome == "uncertain"
    assert first[0].reason == "timeout_after_send"
    assert second[0].outcome == "uncertain"
    # The second pass recovers the sender journal. It does not call send.
    # The stored reason is the original uncertain submission, and the
    # transport list does not grow.
    assert second[0].reason == "timeout_after_send"
    assert submitted == [items[0][1].request_id]
    assert not list((tmp_path / "raw").rglob("*.provider-rejection.json"))


def test_confirmed_challenge_rejection_is_not_resent(tmp_path: Path) -> None:
    sends: list[str] = []

    class Rejects:
        def prepare(self, task: DispatchTask) -> PreparedSend:
            return PreparedSend(
                request_id=task.request_id,
                message=f"request_id: {task.request_id}\n",
                attachments=(),
                mechanism="stub",
            )

        def send(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
            del prepared
            sends.append(task.request_id)
            return DispatchReply("blocked", "", "generation_blocked", {})

    sender = Rejects()
    items = [(sender, _task_dir(tmp_path, "grok"))]
    first = dispatch_challenge_batch(
        items,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    second = dispatch_challenge_batch(
        items,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert first[0].outcome == "provider_rejected"
    assert second[0].outcome == "provider_rejected"
    assert second[0].reason == "generation_blocked"
    assert sends == [items[0][1].request_id]
    marker = next((tmp_path / "raw").rglob("*.provider-rejection.json"))
    body = json.loads(marker.read_text(encoding="utf-8"))
    assert body["reason"] == "generation_blocked"
    assert body["retry"] is False


def test_first_pass_dispatch_still_sends_one_provider(tmp_path: Path) -> None:
    task = _task_dir(tmp_path, "gpt")
    task = DispatchTask(
        request=task.request.model_copy(
            update={
                "stage": "first_pass",
                "round_index": 0,
                "task_id": "batch-000903:7:first_pass:r0:gpt:a1",
                "job_id": "job:batch-000903:7:first_pass:r0:gpt:a1",
                "output_relative_path": "first_pass/output/transcription_gpt.json",
            }
        ),
        task_dir=task.task_dir,
        windows_task_dir=task.windows_task_dir,
        output_path=task.output_path,
        packet_dir=task.packet_dir,
        windows_packet_dir=task.windows_packet_dir,
        evidence_sha256=(),
        forbidden_texts=(),
    )
    sender = _Order()
    record = dispatch_task(
        sender,
        task,
        preservation_dir=tmp_path / "raw",
        validate=lambda _raw, _request: None,
    )
    assert record.outcome == "uncertain"
    assert sender.events == [("prepare", "gpt"), ("send", "gpt")]


def _crop(page_id: str, filename: str, digest: str) -> dict[str, object]:
    return {
        "crop_id": "crop_full",
        "dispute_id": "dsp_23f02d5e3014d3f0",
        "page_id": page_id,
        "window_kind": "FULL_PAGE_FALLBACK",
        "reuses_page_pixels": True,
        "image_filename": filename,
        "source_mime_type": "image/jpeg",
        "crop_sha256": digest,
        "derived_png_sha256": digest,
    }


def _jpeg_task(tmp_path: Path, *, filename: str, image: bytes | None) -> Path:
    task = tmp_path / "grok"
    crops = task / "input" / "crops"
    crops.mkdir(parents=True)
    digest = hashlib.sha256(image or DERIVED).hexdigest()
    page_id = filename.split(".", 1)[0]
    (crops / "crop_full.json").write_text(
        json.dumps(_crop(page_id, filename, digest)),
        encoding="utf-8",
    )
    if image is not None:
        (task / "input" / filename).write_bytes(image)
    (task / "instructions_grok.txt").write_text(_RULES, encoding="utf-8")
    (task / "input" / "disputes.json").write_text(
        json.dumps(
            {
                "schema_version": "review-challenge-input-v3",
                "disputes": [
                    {
                        "dispute_id": "dsp_23f02d5e3014d3f0",
                        "page_id": page_id,
                        "candidate_x": "ONE",
                        "candidate_y": "TWO",
                    }
                ],
                "required_decision_ids": ["dsp_23f02d5e3014d3f0"],
            }
        ),
        encoding="utf-8",
    )
    (task / "output_schema.json").write_text(json.dumps(_SCHEMA), encoding="utf-8")
    (task / "output_example.json").write_text(json.dumps(_EXAMPLE), encoding="utf-8")
    (task / "work_request.json").write_text(
        _work("grok").model_dump_json(),
        encoding="utf-8",
    )
    return task


def test_jpeg_derived_full_page_is_the_grok_attachment(tmp_path: Path) -> None:
    task = _jpeg_task(tmp_path, filename="page_002.derived.png", image=DERIVED)
    before = sorted(path.name for path in (task / "input" / "crops").iterdir())
    plan = plan_grok_image_dispatch(
        task,
        packet_dir=tmp_path / "packet",
        transport_request_id="batch-000903.7.challenge.r1.grok.a2",
    )
    names = [path.name for path in plan.attachments if path.suffix.lower() == ".png"]
    assert names == ["page_002.derived.png"]
    assert plan.attachments[0].read_bytes() == DERIVED
    assert (
        sha256_bytes(plan.attachments[0].read_bytes())
        == hashlib.sha256(DERIVED).hexdigest()
    )
    assert len(plan.attachments) <= 8
    assert before == sorted(path.name for path in (task / "input" / "crops").iterdir())
    assert not (task / "input" / "crops" / "crop_full.png").exists()


def test_missing_or_mismatched_derived_image_is_rejected(tmp_path: Path) -> None:
    missing = _jpeg_task(
        tmp_path / "missing", filename="page_002.derived.png", image=None
    )
    (missing / "input" / "page_002.jpg").write_bytes(b"original-jpeg")
    with pytest.raises(ReviewIntegrityError, match="full-page"):
        plan_grok_image_dispatch(
            missing,
            packet_dir=tmp_path / "packet-missing",
            transport_request_id="batch-000903.7.challenge.r1.grok.a2",
        )
    assert not (tmp_path / "packet-missing").exists()

    mismatched = _jpeg_task(
        tmp_path / "mismatch", filename="page_002.derived.png", image=DERIVED
    )
    (mismatched / "input" / "page_002.derived.png").write_bytes(b"other-image")
    (mismatched / "input" / "page_002.jpg").write_bytes(b"original-jpeg")
    with pytest.raises(ReviewIntegrityError, match="does not match"):
        plan_grok_image_dispatch(
            mismatched,
            packet_dir=tmp_path / "packet-mismatch",
            transport_request_id="batch-000903.7.challenge.r1.grok.a2",
        )
    named_jpeg = _jpeg_task(
        tmp_path / "named-jpeg", filename="page_002.jpg", image=b"original-jpeg"
    )
    with pytest.raises(ReviewIntegrityError, match="published page image"):
        plan_grok_image_dispatch(
            named_jpeg,
            packet_dir=tmp_path / "packet-jpeg",
            transport_request_id="batch-000903.7.challenge.r1.grok.a2",
        )


def test_missing_marker_diagnostics_keep_attribution_evidence(tmp_path: Path) -> None:
    expression = poll_expression(AGENT, REQUEST_ID)
    assert "document.querySelectorAll('.sand-message')" in expression
    assert "document.querySelectorAll('.sand-transcript-row')" in expression
    assert "document.querySelectorAll('[data-row-key]')" in expression
    assert "markerInBody" in expression
    assert "else if (user.length === 1) attribution = 'turn'" in expression
    poll = turn_poll(
        ["finished"],
        "UNRELATED CONVERSATION TEXT",
        attribution="missing",
        userHits=0,
        replyStructure="absent",
        sandMessageCount=4,
        sandTranscriptRowCount=6,
        dataRowKeyCount=6,
        markerInBody=True,
        activeAgent=AGENT,
        streaming=False,
        pending=True,
    )
    adapter = GrokDesktopAdapter(
        registry=ResourceRegistry(tmp_path / "registry.json"),
        diagnostics_dir=tmp_path / "diag",
        open_session=lambda: FakeSession(polls=[poll] * 6),
        check_profile=lambda: None,
        clock=Clock(),
        poll_timeout=1,
    )
    result = adapter.exchange(request())
    assert result.status is ExchangeStatus.UNCERTAIN
    assert result.reason == "timeout_after_send"
    assert result.reply == ""
    assert result.request_id == REQUEST_ID
    for part in (
        "attribution=missing",
        "replyStructure=absent",
        "sandMessageCount=4",
        "sandTranscriptRowCount=6",
        "dataRowKeyCount=6",
        "markerInBody=true",
        f"activeAgent={AGENT}",
        "pending=true",
    ):
        assert part in result.detail
    assert "UNRELATED CONVERSATION TEXT" not in result.detail
    saved = json.loads(
        (tmp_path / "diag" / f"{REQUEST_ID}.json").read_text(encoding="utf-8")
    )
    assert saved["request_id"] == REQUEST_ID
    assert "sandMessageCount=4" in saved["result"]["detail"]
    assert "UNRELATED CONVERSATION TEXT" not in json.dumps(saved)


class _RecordingTransport:
    """Records the thread id on each real Codex send. Replies stay scripted."""

    def __init__(self, inner: object) -> None:
        self.inner = inner
        self.sent_thread_ids: list[str] = []

    def call(
        self, method: str, params: dict[str, object], *, timeout_s: float
    ) -> object:
        if params.get("tool") == "send_message_to_thread":
            arguments = params["arguments"]
            assert isinstance(arguments, dict)
            self.sent_thread_ids.append(str(arguments["threadId"]))
        return self.inner.call(method, params, timeout_s=timeout_s)  # type: ignore[attr-defined]


class _RecordingSession:
    def __init__(self, inner: object, selected: list[str]) -> None:
        self.inner = inner
        self.selected = selected
        self.agent = ""

    def evaluate(self, expression: str) -> object:
        if "grok-desktop:select" in expression:
            self.selected.append(expression)
            encoded = expression.split("const id = ", 1)[1].split(";", 1)[0]
            self.agent = json.loads(encoded)
        result = self.inner.evaluate(expression)  # type: ignore[attr-defined]
        if "grok-desktop:poll" in expression and isinstance(result, dict):
            result = dict(result)
            result["activeAgent"] = self.agent
        return result

    def insert_text(self, text: str) -> None:
        self.inner.insert_text(text)  # type: ignore[attr-defined]

    def set_input_files(self, selector: str, files: tuple[str, ...]) -> None:
        self.inner.set_input_files(selector, files)  # type: ignore[attr-defined]

    def close(self) -> None:
        self.inner.close()  # type: ignore[attr-defined]


class _OrderedSender:
    def __init__(
        self, inner: object, log: list[tuple[object, ...]], provider: str
    ) -> None:
        self._inner = inner
        self._log = log
        self._provider = provider

    def prepare(self, task: DispatchTask) -> PreparedSend:
        prepared = self._inner.prepare(task)  # type: ignore[attr-defined]
        self._log.append(
            (
                "prepare",
                self._provider,
                task.stage,
                tuple(path.name for path in prepared.attachments),
            )
        )
        return prepared

    def send(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
        self._log.append(("send", self._provider, task.stage))
        return self._inner.send(task, prepared)  # type: ignore[attr-defined]


def test_published_jpeg_challenge_provisions_binds_and_prepares_before_send(
    tmp_path: Path,
) -> None:
    """One resume: real JPEG publish, separate resources, then both prepares."""

    jpeg = encode_grayscale_dc_jpeg(16, 8, [0, 1])
    controller = _jpeg_controller(tmp_path, pages=[jpeg], mime="image/jpeg")
    rig = Rig(tmp_path, controller)
    store = tmp_path / "resources"
    codex_create = FakeCodexTransport(
        [_ok_create("first-thread"), _ok_create("challenge-thread")]
    )
    creation_journal = ThreadCreationJournal(tmp_path / "codex-create.json")
    bot_journal = BotCreationJournal(tmp_path / "grok-create.json")
    ownership = ResourceRegistry(tmp_path / "ownership.json")
    agent_ids = iter(
        (
            "22222222-2222-4222-8222-222222222222",
            "33333333-3333-4333-8333-333333333333",
        )
    )

    def open_creator() -> ScriptedGrokSession:
        session = ScriptedGrokSession()
        session._agent = next(agent_ids)
        return session

    def provision(stage: str, round_index: int):
        return provision_document_resources(
            batch_id=BATCH_ID,
            document_id=DOCUMENT_ID,
            store_root=store,
            providers=("gpt", "grok"),
            codex_source_thread_id="bootstrap-source",
            adapters=ProvisioningAdapters(
                codex=CodexThreadCreator(codex_create, creation_journal),
                grok=GrokBotCreator(
                    open_session=open_creator,
                    journal=bot_journal,
                    registry=ownership,
                    sleeper=lambda _seconds: None,
                    roster_timeout=0.0,
                    preflight_timeout=0.0,
                ),
                ownership_registry=ownership,
            ),
            stage=stage,  # type: ignore[arg-type]
            round_index=round_index,
        )

    first = provision("first_pass", 0)
    assert first.outcome == "ready"
    first_bytes = resources_path(store, BATCH_ID, DOCUMENT_ID).read_bytes()
    transport = _RecordingTransport(rig.codex)
    selected: list[str] = []

    def open_dispatch() -> _RecordingSession:
        return _RecordingSession(rig.grok.open(), selected)

    clock = {"now": 0.0}

    def sleep(seconds: float) -> None:
        clock["now"] += seconds

    codex = CodexDesktopClient(
        transport,  # type: ignore[arg-type]
        AttemptJournal(tmp_path / "codex-attempts.json"),
        completion_timeout_s=1,
        poll_s=1,
        sleeper=sleep,
        clock=lambda: clock["now"],
    )
    grok = GrokDesktopAdapter(
        registry=ResourceRegistry(tmp_path / "grok-registry.json"),
        diagnostics_dir=tmp_path / "grok-diagnostics",
        open_session=open_dispatch,
        check_profile=lambda: None,
        clock=Clock(),
    )
    log: list[tuple[object, ...]] = []
    bound: dict[str, object] = {}

    def senders_for(resources) -> dict[str, _OrderedSender]:
        def attachment(task: DispatchTask, path: Path) -> str:
            rig.windows_paths.append(windows_attachment(task, path))
            return str(path)

        return {
            "gpt": _OrderedSender(
                CodexDesktopSender(codex, thread_id=resources.codex.provider_id),
                log,
                "gpt",
            ),
            "grok": _OrderedSender(
                GrokDesktopSender(
                    grok,
                    agent_id=resources.grok.provider_id,
                    bot_name=resources.grok.display_name,
                    attachment_path=attachment,
                ),
                log,
                "grok",
            ),
        }

    calls: list[int] = []

    def challenge_senders(round_index: int) -> dict[str, _OrderedSender]:
        calls.append(round_index)
        report = provision("challenge", round_index)
        assert report.outcome == "ready"
        bound["challenge"] = report.resources
        return senders_for(report.resources)

    result = advance_document(
        controller,
        batch_id=BATCH_ID,
        document_id=DOCUMENT_ID,
        queue_root=QUEUE,
        preservation_dir=tmp_path / "raw",
        mount_root=_mount(tmp_path),
        packet_dir=tmp_path / "pending",
        senders=senders_for(first.resources),  # type: ignore[arg-type]
        challenge_senders=challenge_senders,
    )

    assert calls == [1]
    challenge = bound["challenge"]
    assert first.resources.codex.provider_id == "first-thread"
    assert challenge.codex.provider_id == "challenge-thread"
    assert challenge.grok.provider_id != first.resources.grok.provider_id
    assert resources_path(store, BATCH_ID, DOCUMENT_ID).read_bytes() == first_bytes
    assert transport.sent_thread_ids == [
        "first-thread",
        "challenge-thread",
        "first-thread",
    ]
    assert [item[:3] for item in log if item[2] == "localization"] == [
        ("prepare", "gpt", "localization"),
        ("send", "gpt", "localization"),
    ]
    assert first.resources.grok.provider_id in selected[0]
    assert challenge.grok.provider_id in selected[1]
    challenge_events = [item for item in log if item[2] == "challenge"]
    assert [item[:2] for item in challenge_events] == [
        ("prepare", "gpt"),
        ("prepare", "grok"),
        ("send", "gpt"),
        ("send", "grok"),
    ]
    attachments = challenge_events[1][3]
    assert "page_001.derived.png" in attachments
    assert "page_001.jpg" not in attachments
    assert "original.jpg" not in attachments
    published = json.loads(
        next(
            (_challenge_root(tmp_path) / "grok" / "input" / "crops").glob("*.json")
        ).read_text(encoding="utf-8")
    )
    assert published["reuses_page_pixels"] is True
    assert published["image_filename"] == "page_001.derived.png"
    assert published["source_mime_type"] == "image/jpeg"
    assert _dispatch(result)[("gpt", "challenge")] == "installed"
    assert _dispatch(result)[("grok", "challenge")] == "installed"
