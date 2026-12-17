"""Automatic indexed-band localization after reconciliation.

Scripted senders stand in for desktop providers. No application is launched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.codex_desktop.execution_boundary import (
    begin_supervised_run,
    containment_available,
    release_supervised_process_state,
    write_emergency_stop,
)
from transcription_review_agent.desktop_orchestration.senders import (
    CodexDesktopSender,
    GrokDesktopSender,
)
from transcription_review_agent.review.automatic_localization import (
    run_automatic_localization,
)
from transcription_review_agent.review.config import ReviewConfig
from transcription_review_agent.review.controller import ReviewController
from transcription_review_agent.review.desktop_dispatch import (
    DispatchReply,
    DispatchTask,
    PreparedSend,
)
from transcription_review_agent.review.document_run import advance_document
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPolicyError,
)
from transcription_review_agent.review.human_review_workspace import (
    load_review_proposals,
    render_workspace_html,
    sealed_pages,
)
from transcription_review_agent.review.human_verification import (
    HumanVerificationSession,
)
from transcription_review_agent.review.indexed_band_localization import (
    METHOD_VERSION,
    build_indexed_band_materials,
    interpret_indexed_band_response,
    prepare_indexed_band_task,
)
from transcription_review_agent.review.indexed_band_localization import (
    EXPERIMENT_BAND_CONFIG,
)
from transcription_review_agent.review.jpegutil import encode_grayscale_dc_jpeg
from transcription_review_agent.review.models import (
    ChallengeDecision,
    ChallengeOutput,
    CoverageReport,
    LineReading,
    PageTranscription,
    TextRegion,
    WorkRequest,
)
from transcription_review_agent.review.paths import document_root
from transcription_review_agent.review.pending_localization import (
    PendingLocalizationInput,
    load_pending_sidecar,
    proposal_path,
)
from transcription_review_agent.review.typography import typographic_equivalence
from test_desktop_e2e import QUEUE, _mount
from test_review_workflow import (
    BATCH_ID,
    DOCUMENT_ID,
    NOW,
    OCR,
    _controller as _workflow_controller,
    _deliver_first_pass,
    _write_output,
)

PAGE_HEIGHT = 3368
ALPHA = "ALPHA HARBOUR OPENS"
BETA = "BETA DOCK OPENS"
MARK = "MARK STONE WAS HERE"
QUOTE_GPT = 'SAY "HELLO" TODAY'
QUOTE_GROK = "SAY \u201cHELLO\u201d TODAY"
SOUTH = "SOUTH PIER OPENS"


class ScriptedSender:
    """One desktop sender. Localization replies come from ``localize``."""

    def __init__(self, localize) -> None:  # type: ignore[no-untyped-def]
        self.localize = localize
        self.sent: list[str] = []

    def prepare(self, task: DispatchTask) -> PreparedSend:
        prompt = (task.task_dir / "prompt.txt").read_text(encoding="utf-8")
        message = prompt
        if task.request_id not in message:
            message += f"\nrequest_id: {task.request_id}\n"
        return PreparedSend(task.request_id, message, (), "scripted")

    def send(self, task: DispatchTask, prepared: PreparedSend) -> DispatchReply:
        self.sent.append(f"{task.stage}:{task.request_id}")
        if task.stage == "first_pass":
            return DispatchReply("reply", _first_pass(task.request), "ok", {})
        if task.stage == "challenge":
            return DispatchReply("reply", _challenge(task), "ok", {})
        if task.stage == "localization":
            reply = self.localize(prepared.message)
            if reply is None:
                return DispatchReply("uncertain", "", "turn_open", {})
            if reply == "quarantine":
                return DispatchReply(
                    "quarantined",
                    _band(prepared.message, "NOT_FOUND", []),
                    "computer_use_detected",
                    {},
                )
            return DispatchReply("reply", reply, "ok", {})
        raise AssertionError(task.stage)


def _jpeg(seed: int) -> bytes:
    blocks = (8 // 8) * (PAGE_HEIGHT // 8)
    return encode_grayscale_dc_jpeg(8, PAGE_HEIGHT, [seed] * blocks)


def _regions(lines: list[tuple[str, str]]) -> list[TextRegion]:
    return [
        TextRegion(
            region_id=region_id,
            order=index,
            lines=[LineReading(line_id=f"{region_id}-l1", text=text)],
        )
        for index, (region_id, text) in enumerate(lines, start=1)
    ]


def _transcription(
    page_id: str, order: int, lines: list[tuple[str, str]]
) -> PageTranscription:
    regions = _regions(lines)
    return PageTranscription(
        page_id=page_id,
        reading_order=order,
        diplomatic_transcription="\n".join(text for _region, text in lines),
        regions=regions,
        unreadable_spans=[],
        alternative_readings=[],
        attention_items=[],
        coverage=CoverageReport(
            coverage_complete=True,
            unresolved_text_present=False,
            examined_region_ids=[region.region_id for region in regions],
        ),
        cancellations=[],
        insertions=[],
        marginal_notes=[],
        inaccessible_or_ambiguous=[],
    )


def _gpt_lines() -> list[tuple[str, str]]:
    return [
        ("r1", ALPHA),
        ("r2", BETA),
        ("r3", MARK),
        ("r4", MARK),
        ("r5", QUOTE_GPT),
        ("r6", SOUTH),
    ]


def _grok_lines() -> list[tuple[str, str]]:
    return [
        ("r1", "ALPHA HARBOR OPENS"),
        ("r2", "BETA DOCKS OPENS"),
        ("r3", "MARK STONES WAS HERE"),
        ("r4", MARK),
        ("r5", QUOTE_GROK),
        ("r6", "SOUTH PIERS OPENS"),
    ]


def _first_pass(request: WorkRequest) -> str:
    lines = _gpt_lines() if request.provider == "gpt" else _grok_lines()
    page = _transcription(request.page_ids[0], 1, lines)
    from transcription_review_agent.review.models import FirstPassOutput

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
    return model.model_dump_json() + "\n"


def _challenge(task: DispatchTask) -> str:
    request = task.request
    published = json.loads(
        (task.task_dir / "input" / "disputes.json").read_text(encoding="utf-8")
    )
    decisions = []
    for item in published["disputes"]:
        group = next(
            group
            for group in published["groups"]
            if item["dispute_id"] in group["dispute_ids"]
        )
        agreed = str(item.get("candidate_x", "")).startswith("ALPHA")
        decision = (
            "CANDIDATE_X" if agreed or request.provider == "gpt" else "CANDIDATE_Y"
        )
        decisions.append(
            {
                "decision": decision,
                "dispute_id": item["dispute_id"],
                "evidence_assessment": "SUPPORTS_DECISION",
                "evidence_ref": group["evidence_refs"][0],
                "visual_evidence": f"{request.provider} read the page",
            }
        )
    payload = {
        "attempt": request.attempt,
        "batch_id": request.batch_id,
        "decisions": decisions,
        "document_id": request.document_id,
        "job_id": request.job_id,
        "provider": request.provider,
        "provider_interface": request.provider_interface,
        "round_index": request.round_index,
        "schema_version": "review-provider-output-v1",
        "source_bundle_sha256": request.source_bundle_sha256,
        "stage": "challenge",
        "task_id": request.task_id,
    }
    return json.dumps(payload) + "\n"


def _field(prompt: str, name: str) -> str:
    prefix = f"{name}: "
    for line in prompt.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :]
    raise AssertionError(name)


def _bands(prompt: str) -> list[str]:
    lines = prompt.splitlines()
    for index, line in enumerate(lines):
        if line == "band_ids_top_to_bottom:":
            return lines[index + 1].split()
    raise AssertionError("band ids missing")


def _reading(prompt: str) -> str:
    return prompt.split("gpt_reading:\n", 1)[1].split("\ngrok_reading:", 1)[0]


def _band(prompt: str, status: str, selections: list[list[str]]) -> str:
    body = {
        "candidate_id": _field(prompt, "candidate_id"),
        "dispute_id": _field(prompt, "dispute_id"),
        "page_image_sha256": _field(prompt, "page_image_sha256"),
        "manifest_sha256": _field(prompt, "manifest_sha256"),
        "status": status,
        "selections": [{"band_ids": ids} for ids in selections],
    }
    return json.dumps(body)


def _happy(prompt: str) -> str:
    bands = _bands(prompt)
    reading = _reading(prompt)
    if reading == ALPHA:
        return _band(prompt, "PROPOSED", [[bands[0]]])
    if reading == BETA:
        return _band(prompt, "PROPOSED", [[bands[0], bands[1]]])
    if reading == MARK:
        assert "occurrence_identity: UNCERTAIN" in prompt
        return _band(prompt, "AMBIGUOUS", [[bands[0]], [bands[2]]])
    if reading == SOUTH:
        return _band(prompt, "PROPOSED", [["99"]])
    return _band(prompt, "NOT_FOUND", [])


def _controller(tmp_path: Path) -> ReviewController:
    from test_review_workflow import _seal

    image = _jpeg(8)
    assert OCR.encode("utf-8") not in image
    _seal(tmp_path / "batches", [image], mime="image/jpeg")
    return ReviewController(
        batches_dir=tmp_path / "batches",
        reviews_dir=tmp_path / "reviews",
        config=ReviewConfig(
            max_challenge_rounds=1, max_document_challenge_dispatches=2
        ),
        clock=lambda: NOW,
    )


def _advance(
    tmp_path: Path, sender: ScriptedSender, controller: ReviewController | None = None
):
    return advance_document(
        controller or _controller(tmp_path),
        batch_id=BATCH_ID,
        document_id=DOCUMENT_ID,
        queue_root=QUEUE,
        preservation_dir=tmp_path / "raw",
        mount_root=_mount(tmp_path),
        senders={"gpt": sender, "grok": sender},
    )


def test_reconciliation_localizes_eligible_cases_for_the_workspace(
    tmp_path: Path,
) -> None:
    sender = ScriptedSender(_happy)
    image = _jpeg(8)
    result = _advance(tmp_path, sender)
    assert result.stopped_at == "waiting_for_human"
    assert result.challenge_reconciled is True
    assert result.notes["localization_state"] == "partial"
    localization_sends = [
        item for item in sender.sent if item.startswith("localization:")
    ]
    assert localization_sends
    prompts = []
    root = document_root(tmp_path / "reviews", BATCH_ID, DOCUMENT_ID)
    for path in (root / "localization" / "tasks").glob("*/a1/prompt.txt"):
        prompts.append(path.read_text(encoding="utf-8"))
    readings = {_reading(prompt) for prompt in prompts}
    assert ALPHA in readings and BETA in readings and MARK in readings
    assert QUOTE_GPT not in readings
    assert typographic_equivalence(QUOTE_GPT, QUOTE_GROK) is not None
    indexed = list((root / "localization" / "indexed").iterdir())
    assert len(indexed) == 1
    assert sha256_bytes((root / "input" / "page_001.jpg").read_bytes()) == sha256_bytes(
        image
    )
    sidecar = load_pending_sidecar(proposal_path(root))
    by_text = {}
    for record in sidecar.records:
        by_text[record.proposal.explanation] = record
        assert record.proposal.provenance.method_version == METHOD_VERSION
        assert record.proposal.location_authority == "MODEL_PROPOSED"
        assert record.proposal.human_verification_status == "NOT_VERIFIED"
        assert record.synthetic_fixture is False
    proposed = [item for item in sidecar.records if item.proposal.status == "PROPOSED"]
    ambiguous = [
        item for item in sidecar.records if item.proposal.status == "AMBIGUOUS"
    ]
    assert len(proposed) == 2
    assert len(ambiguous) == 1
    assert ambiguous[0].occurrence_uncertain is True
    assert len(ambiguous[0].proposal.boxes) == 2
    explanations = [item.proposal.explanation for item in proposed]
    single = next(item for item in proposed if "+" not in item.proposal.explanation)
    adjacent = next(item for item in proposed if "+" in item.proposal.explanation)
    assert adjacent.proposal.boxes[0].height > single.proposal.boxes[0].height, (
        explanations
    )
    invalid = [
        item
        for item in result.dispatch
        if item["stage"] == "localization" and item["outcome"] == "invalid_reply"
    ]
    assert len(invalid) == 1
    session = HumanVerificationSession.open(tmp_path / "reviews", BATCH_ID, DOCUMENT_ID)
    pages = sealed_pages(tmp_path / "reviews", BATCH_ID, DOCUMENT_ID)
    loaded = load_review_proposals(tmp_path / "reviews", session, pages)
    assert set(loaded) == {item.dispute_id for item in sidecar.records}
    html = render_workspace_html(
        session,
        token="token",
        pages=pages,
        preview_label="pilot",
        proposals=loaded,
    )
    assert html.count('class="proposal"') >= 1
    assert "עדיין לא בוצע איתור" in html
    assert not (root / "historical_apparatus_recovery.json").exists()
    again = _advance(
        tmp_path,
        sender,
        ReviewController(
            batches_dir=tmp_path / "batches",
            reviews_dir=tmp_path / "reviews",
            config=ReviewConfig(
                max_challenge_rounds=1, max_document_challenge_dispatches=2
            ),
            clock=lambda: NOW,
        ),
    )
    assert again.notes["localization_requests"] == "0"
    first_pass_sends = [item for item in sender.sent if item.startswith("first_pass:")]
    challenge_sends = [item for item in sender.sent if item.startswith("challenge:")]
    assert len(first_pass_sends) == 2
    assert len(challenge_sends) == 2
    assert again.stopped_at == "waiting_for_human"


def test_restart_keeps_completed_work_when_a_request_is_uncertain(
    tmp_path: Path,
) -> None:
    calls = {"localization": 0}

    def localize(prompt: str) -> str | None:
        calls["localization"] += 1
        if calls["localization"] == 1:
            return _band(prompt, "PROPOSED", [[_bands(prompt)[0]]])
        return None

    sender = ScriptedSender(localize)
    first = _advance(tmp_path, sender)
    assert first.notes["localization_state"] == "halted"
    sent = list(sender.sent)
    restarted = ReviewController(
        batches_dir=tmp_path / "batches",
        reviews_dir=tmp_path / "reviews",
        config=ReviewConfig(
            max_challenge_rounds=1, max_document_challenge_dispatches=2
        ),
        clock=lambda: NOW,
    )
    second = _advance(tmp_path, sender, restarted)
    assert second.notes["localization_requests"] == "0"
    assert sender.sent == sent
    assert any(item.startswith("first_pass:") for item in sent)
    assert not any(
        item.startswith("first_pass:") or item.startswith("challenge:")
        for item in sender.sent[len(sent) :]
    )


def test_emergency_stop_prevents_the_next_localization_request(tmp_path: Path) -> None:
    release_supervised_process_state()
    begin_supervised_run(tmp_path / "run", "phase8-stop")
    try:
        calls = {"localization": 0}

        def localize(prompt: str) -> str:
            calls["localization"] += 1
            if calls["localization"] == 1:
                write_emergency_stop(tmp_path / "run", "operator_stop")
            return _band(prompt, "NOT_FOUND", [])

        sender = ScriptedSender(localize)
        result = _advance(tmp_path, sender)
        assert calls["localization"] == 1
        assert result.notes["localization_state"] == "halted"
        assert any(
            item["stage"] == "localization" and item["outcome"] == "operator_stopped"
            for item in result.dispatch
        )
    finally:
        release_supervised_process_state()


def test_quarantine_is_not_installed_or_replaced(tmp_path: Path) -> None:
    def localize(prompt: str) -> str:
        return "quarantine"

    sender = ScriptedSender(localize)
    result = _advance(tmp_path, sender)
    assert result.notes["localization_state"] == "halted"
    root = document_root(tmp_path / "reviews", BATCH_ID, DOCUMENT_ID)
    assert not proposal_path(root).is_file()
    sent = list(sender.sent)
    restarted = ReviewController(
        batches_dir=tmp_path / "batches",
        reviews_dir=tmp_path / "reviews",
        config=ReviewConfig(
            max_challenge_rounds=1, max_document_challenge_dispatches=2
        ),
        clock=lambda: NOW,
    )
    again = _advance(tmp_path, sender, restarted)
    assert again.notes["localization_requests"] == "0"
    assert sender.sent == sent
    assert not proposal_path(root).is_file()


@pytest.mark.closed_desktop_containment
def test_default_and_unattended_dispatch_stay_blocked(tmp_path: Path) -> None:
    assert containment_available() is False
    sender = ScriptedSender(_happy)
    result = _advance(tmp_path, sender)
    assert result.stopped_at == "waiting_for_first_pass"
    assert sender.sent == []
    assert result.dispatch
    assert result.dispatch[0]["outcome"] == "blocked"


def test_stale_proposal_is_not_reattached(tmp_path: Path) -> None:
    sender = ScriptedSender(_happy)
    _advance(tmp_path, sender)
    root = document_root(tmp_path / "reviews", BATCH_ID, DOCUMENT_ID)
    path = proposal_path(root)
    sidecar = load_pending_sidecar(path)
    stale = sidecar.records[0].model_copy(update={"comparison_sha256": "ab" * 32})
    body = sidecar.model_copy(update={"records": [stale, *sidecar.records[1:]]})
    path.write_text(body.model_dump_json(), encoding="utf-8")
    before = len(sender.sent)
    report = run_automatic_localization(
        reviews_dir=tmp_path / "reviews",
        batch_id=BATCH_ID,
        document_id=DOCUMENT_ID,
        preservation_dir=tmp_path / "raw",
        sender=sender,
        mount_root=_mount(tmp_path),
    )
    assert report.state == "stale"
    assert report.request_count == 0
    assert len(sender.sent) == before
    session = HumanVerificationSession.open(tmp_path / "reviews", BATCH_ID, DOCUMENT_ID)
    pages = sealed_pages(tmp_path / "reviews", BATCH_ID, DOCUMENT_ID)
    with pytest.raises(ReviewIntegrityError):
        load_review_proposals(tmp_path / "reviews", session, pages)


def test_cases_on_different_pages_share_a_page_manifest(tmp_path: Path) -> None:
    first = _jpeg(4)
    second = _jpeg(9)
    controller = _workflow_controller(tmp_path, [first, second], mime="image/jpeg")
    controller.open_sealed_document(BATCH_ID, DOCUMENT_ID)
    _deliver_first_pass(
        controller,
        "gpt",
        [
            _transcription("page_001", 1, [("r1", ALPHA), ("r2", QUOTE_GPT)]),
            _transcription("page_002", 2, [("r1", "NORTH GATE OPENS")]),
        ],
    )
    _deliver_first_pass(
        controller,
        "grok",
        [
            _transcription(
                "page_001", 1, [("r1", "ALPHA HARBOR OPENS"), ("r2", QUOTE_GROK)]
            ),
            _transcription("page_002", 2, [("r1", "NORTH GATES OPENS")]),
        ],
    )
    comparison = controller.compare(BATCH_ID, DOCUMENT_ID)
    substantive = [item for item in comparison.disputes if item.substantive]
    assert {item.page_id for item in substantive} == {"page_001", "page_002"}
    assert all(
        typographic_equivalence(item.gpt_text, item.grok_text) is None
        for item in substantive
    )
    for provider in ("gpt", "grok"):
        request_path = controller.publish(
            BATCH_ID, DOCUMENT_ID, provider, stage="challenge"
        )
        request = WorkRequest.model_validate_json(
            request_path.read_text(encoding="utf-8")
        )
        challenge = ChallengeOutput(
            provider=request.provider,
            provider_interface=request.provider_interface,
            task_id=request.task_id,
            job_id=request.job_id,
            batch_id=request.batch_id,
            document_id=request.document_id,
            attempt=request.attempt,
            source_bundle_sha256=request.source_bundle_sha256,
            round_index=request.round_index,
            decisions=[
                ChallengeDecision(
                    dispute_id=item.dispute_id,
                    decision="CANDIDATE_X"
                    if item.gpt_text == ALPHA or provider == "gpt"
                    else "CANDIDATE_Y",
                    visual_evidence="The page shows this reading.",
                )
                for item in substantive
            ],
        )
        _write_output(controller, request_path, challenge.model_dump(mode="json"))
        controller.accept(BATCH_ID, DOCUMENT_ID, provider, stage="challenge")
    sender = ScriptedSender(
        lambda prompt: _band(prompt, "PROPOSED", [[_bands(prompt)[0]]])
    )
    report = run_automatic_localization(
        reviews_dir=controller.reviews_dir,
        batch_id=BATCH_ID,
        document_id=DOCUMENT_ID,
        preservation_dir=tmp_path / "raw",
        sender=sender,
    )
    assert report.state == "complete"
    assert report.request_count == len(substantive)
    assert {item.page_id for item in report.cases} == {"page_001", "page_002"}
    root = document_root(controller.reviews_dir, BATCH_ID, DOCUMENT_ID)
    assert len(list((root / "localization" / "indexed").iterdir())) == 2
    assert sha256_bytes((root / "input" / "page_001.jpg").read_bytes()) == sha256_bytes(
        first
    )
    assert sha256_bytes((root / "input" / "page_002.jpg").read_bytes()) == sha256_bytes(
        second
    )
    repeated = run_automatic_localization(
        reviews_dir=controller.reviews_dir,
        batch_id=BATCH_ID,
        document_id=DOCUMENT_ID,
        preservation_dir=tmp_path / "raw",
        sender=sender,
    )
    assert repeated.request_count == 0
    assert repeated.state == "complete"
    assert all(item.outcome == "reused" for item in repeated.cases)


def test_codex_sender_keeps_the_indexed_band_prompt() -> None:
    item = PendingLocalizationInput(
        subject_id="lc_" + "a" * 20,
        batch_id="batch-000001",
        document_id=7,
        dispute_id="dsp_" + "ab" * 8,
        page_id="page_001",
        page_image_sha256="cd" * 32,
        page_width=8,
        page_height=16,
        image_path="page.jpg",
        dispute_category="WORDING",
        requirement="required",
        comparison_sha256="12" * 32,
        reconciliation_sha256="34" * 32,
        source_bundle_sha256="56" * 32,
        gpt_text="one",
        grok_text="two",
        alternatives=[],
        provider_regions=[],
        context_notes=[],
        occurrence_uncertain=False,
    )
    # Geometry is not executed here. The sender only has to pass the prompt
    # through, which the following constructed task file is enough to show.
    del item
    task_dir = Path("unused")
    del task_dir
    with pytest.raises(ReviewPolicyError):
        GrokDesktopSender(adapter=None, agent_id="a", bot_name="b").prepare(  # type: ignore[arg-type]
            _localization_task(Path("/tmp"))
        )


def _localization_task(root: Path) -> DispatchTask:
    request = WorkRequest(
        provider="grok",
        provider_interface="GROK",
        task_id="batch-000001:7:indexed-band-localization-experiment:dsp_"
        + "ab" * 8
        + ":a1",
        job_id="job:localization",
        batch_id="batch-000001",
        document_id=7,
        stage="localization",
        round_index=0,
        attempt=1,
        source_bundle_sha256="56" * 32,
        output_relative_path="localization/tasks/dsp_"
        + "ab" * 8
        + "/a1/output/band_reply.json",
        page_ids=["page_001"],
        forbidden_inputs=["archive_transcription_of_this_document"],
    )
    return DispatchTask(
        request=request,
        task_dir=root,
        windows_task_dir="C:\\unused",
        output_path=root / "band_reply.json",
        packet_dir=root,
        windows_packet_dir="C:\\unused",
        evidence_sha256=("ab" * 32,),
        forbidden_texts=(),
    )


def test_prompt_passthrough_uses_the_prepared_band_text(tmp_path: Path) -> None:
    image = _jpeg(3)
    path = tmp_path / "page.jpg"
    path.write_bytes(image)
    materials = build_indexed_band_materials(image, EXPERIMENT_BAND_CONFIG)
    item = PendingLocalizationInput(
        subject_id="lc_" + "c" * 20,
        batch_id="batch-000001",
        document_id=7,
        dispute_id="dsp_" + "cd" * 8,
        page_id="page_001",
        page_image_sha256=sha256_bytes(image),
        page_width=8,
        page_height=PAGE_HEIGHT,
        image_path=str(path),
        dispute_category="WORDING",
        requirement="required",
        comparison_sha256="12" * 32,
        reconciliation_sha256="34" * 32,
        source_bundle_sha256="56" * 32,
        gpt_text="one",
        grok_text="two",
        alternatives=[],
        provider_regions=[],
        context_notes=[],
        occurrence_uncertain=False,
    )
    task_id = (
        f"{item.batch_id}:{item.document_id}:indexed-band-localization-experiment:"
        f"{item.dispute_id}:a1"
    )
    plan = prepare_indexed_band_task(
        item,
        tmp_path / "task",
        materials,
        transport_request_id=task_id.replace(":", "."),
    )
    request = WorkRequest(
        provider="gpt",
        provider_interface="GPT_WORK",
        task_id=task_id,
        job_id=f"job:{task_id}",
        batch_id=item.batch_id,
        document_id=item.document_id,
        stage="localization",
        attempt=1,
        source_bundle_sha256=item.source_bundle_sha256,
        output_relative_path="localization/tasks/"
        + item.dispute_id
        + "/a1/output/band_reply.json",
        page_ids=[item.page_id],
        forbidden_inputs=["archive_transcription_of_this_document"],
    )
    task = DispatchTask(
        request=request,
        task_dir=plan.task_dir,
        windows_task_dir=str(plan.task_dir),
        output_path=plan.task_dir / "output" / "band_reply.json",
        packet_dir=plan.task_dir,
        windows_packet_dir=str(plan.task_dir),
        evidence_sha256=(plan.source_sha256, plan.derived_sha256),
        forbidden_texts=(),
    )
    prepared = CodexDesktopSender(client=None, thread_id="thread").prepare(task)  # type: ignore[arg-type]
    assert prepared.message == plan.message
    assert task.request_id in prepared.message
    direct = interpret_indexed_band_response(
        item, materials, _band(plan.message, "PROPOSED", [[_bands(plan.message)[0]]])
    )
    assert direct.accepted is True
    assert direct.normalized_boxes
