"""Pending-review localization inputs, proposal binding, and Desktop task prep."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription_review_agent.bundling.hashing import sha256_bytes, sha256_text
from transcription_review_agent.codex_desktop.localization import (
    LOCALIZATION_STAGE,
    accept_localization_reply,
    format_trial_command,
    localization_desktop_request,
    prepare_localization_task,
)
from transcription_review_agent.review.desktop_dispatch import reply_delivery_prompt
from transcription_review_agent.review.desktop_execution import assess_review_dispatch
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPathError,
    ReviewPolicyError,
    ReviewUsageError,
)
from transcription_review_agent.review.human_review_workspace import (
    render_workspace_html,
)
from transcription_review_agent.review.human_verification import (
    HumanDecisionSubmission,
    HumanVerificationSession,
)
from transcription_review_agent.review.localization import is_pilot_dispute
from transcription_review_agent.review.models import (
    ApparatusNote,
    ComparisonFile,
    CoverageReport,
    Dispute,
    DisputeCategory,
    FirstPassOutput,
    LineReading,
    PageTranscription,
    ReconciledDecision,
    TextRegion,
    WorkRequest,
)
from transcription_review_agent.review.paths import controller_dir, document_root
from transcription_review_agent.review.pending_localization import (
    build_pending_localization_inputs,
    interpret_pending_output,
    load_pending_sidecar,
    proposals_for_workspace,
    render_pending_prompt,
    store_pending_proposal,
)
from transcription_review_agent.review.pngutil import encode_png
from transcription_review_agent.review.reproducible_localization import (
    ModelResponse,
    PilotCase,
    interpret_model_output,
    render_prompt,
)
from transcription_review_agent.review.runtime import (
    ChallengeRoundState,
    DocumentReviewState,
    PageAsset,
    ReviewBatchState,
)
from transcription_review_agent.review.visual_localization import (
    ProposalBinding,
    VisualProposalSidecar,
    bind_visual_proposals,
    normalize_measured_pixels,
)

BATCH = "batch-000001"
DOCUMENT_ID = 482
PHRASE = "dsp_6b319f0ea344747c"
OPTIONAL = "dsp_5c7117c0ef22ae1b"
A_GRAVE = "dsp_5e13a40e85916f80"
TECHNICAL = "dsp_d136a74dc363fcfc"
GPT_PHRASE = "ci-joints dans un Canard enchaîné à l'adresse"
GROK_PHRASE = "ci-jointes dans un canard enchaîné à l'adresse"
THIRD = "ci-joints dans un canard enchaîné à l'adresse"
OPTIONAL_X = "(Mony), lis-la, tu auras ainsi quelques nouvelles"
OPTIONAL_Y = "(Mouy), lis-la, tu auras ainsi quelques nouvelles"
LIVE = Path(
    "/mnt/c/Users/User/vs-archive-transcription-review-agent/desktop_pilot/doc482_e2e_01"
)


def _png() -> bytes:
    return encode_png(8, 6, [bytearray(b"\x10" * 8) for _ in range(6)], 1)


def _region(region_id: str, order: int, text: str) -> TextRegion:
    return TextRegion(
        region_id=region_id,
        order=order,
        lines=[LineReading(line_id=f"{region_id}-l01", text=text)],
    )


def _page(
    text: str, regions: list[TextRegion], insertions: list[ApparatusNote]
) -> PageTranscription:
    return PageTranscription(
        page_id="page_001",
        reading_order=1,
        diplomatic_transcription=text,
        regions=regions,
        unreadable_spans=[],
        alternative_readings=[],
        attention_items=[],
        coverage=CoverageReport(
            coverage_complete=True,
            unresolved_text_present=True,
            examined_region_ids=[region.region_id for region in regions],
        ),
        cancellations=[],
        insertions=insertions,
        marginal_notes=[],
        inaccessible_or_ambiguous=[],
    )


def _pass(provider: str, page: PageTranscription, bundle: str) -> FirstPassOutput:
    return FirstPassOutput(
        provider=provider,  # type: ignore[arg-type]
        provider_interface="GPT_WORK" if provider == "gpt" else "GROK",
        task_id=f"task-{provider}",
        job_id=f"job-{provider}",
        batch_id=BATCH,
        document_id=DOCUMENT_ID,
        attempt=1,
        source_bundle_sha256=bundle,
        pages=[page],
    )


def _decision(
    dispute_id: str,
    gpt_text: str,
    grok_text: str,
    *,
    result_class: str = "UNRESOLVED",
    grok_third: str | None = None,
) -> ReconciledDecision:
    return ReconciledDecision(
        dispute_id=dispute_id,
        decision="CANDIDATE_Y"
        if result_class == "AUTOMATICALLY_SUPPORTED"
        else "UNRESOLVED",  # type: ignore[arg-type]
        agreed=result_class == "AUTOMATICALLY_SUPPORTED",
        result_class=result_class,  # type: ignore[arg-type]
        basis="DUAL_MODEL_VISUAL_SUPPORT"
        if result_class == "AUTOMATICALLY_SUPPORTED"
        else "PROVIDER_DISAGREEMENT",  # type: ignore[arg-type]
        selected_reading=grok_text
        if result_class == "AUTOMATICALLY_SUPPORTED"
        else None,
        candidate_x_text=gpt_text,
        candidate_y_text=grok_text,
        grok_third_reading=grok_third,
        gpt_visual_evidence="seen",
        grok_visual_evidence="seen",
    )


def _write(root: Path) -> Path:
    reviews = root / "reviews"
    image = _png()
    bundle = sha256_text("bundle")
    gpt_text = (
        "J'attends toujours ta réponse à ma lettre. " + GPT_PHRASE + " à Méira à Raoul"
    )
    grok_text = "Salutations ^à^ tout le monde à Méira à Raoul " + GROK_PHRASE
    gpt = _pass(
        "gpt",
        _page(
            gpt_text,
            [
                _region(
                    "page_001-r04", 1, "J'attends toujours ta réponse à ma lettre."
                ),
                _region("page_001-r06", 2, GPT_PHRASE),
            ],
            [],
        ),
        bundle,
    )
    grok = _pass(
        "grok",
        _page(
            grok_text,
            [
                _region("page_001-r02", 1, GROK_PHRASE),
                _region("page_001-r04", 2, "Salutations ^à^ tout le monde"),
            ],
            [ApparatusNote(region_id="page_001-r04", text="à")],
        ),
        bundle,
    )
    disputes = [
        Dispute(
            dispute_id=PHRASE,
            category=DisputeCategory.NAME_OR_ENTITY,
            page_id="page_001",
            region_id="page_001-r06",
            gpt_region_ids=["page_001-r06"],
            grok_region_ids=["page_001-r02"],
            gpt_text=GPT_PHRASE,
            grok_text=GROK_PHRASE,
            substantive=True,
        ),
        Dispute(
            dispute_id=OPTIONAL,
            category=DisputeCategory.NAME_OR_ENTITY,
            page_id="page_001",
            region_id="page_001-r06",
            gpt_region_ids=["page_001-r06"],
            grok_region_ids=["page_001-r04"],
            gpt_text=OPTIONAL_X,
            grok_text=OPTIONAL_Y,
            substantive=True,
        ),
        Dispute(
            dispute_id=A_GRAVE,
            category=DisputeCategory.CANCELLATION_OR_INSERTION,
            page_id="page_001",
            region_id="page_001-r04",
            gpt_region_ids=["page_001-r04"],
            grok_region_ids=["page_001-r02"],
            gpt_text="",
            grok_text="à",
            substantive=True,
        ),
        Dispute(
            dispute_id=TECHNICAL,
            category=DisputeCategory.CANCELLATION_OR_INSERTION,
            page_id="page_001",
            region_id="page_001-r01",
            gpt_region_ids=["page_001-r01"],
            grok_region_ids=["page_001-r01"],
            gpt_text="ב״ה",
            grok_text='ב"ה',
            substantive=True,
        ),
        Dispute(
            dispute_id="dsp_aaaaaaaaaaaaaaaa",
            category=DisputeCategory.WORDING,
            page_id="page_001",
            gpt_text="kept aside",
            grok_text="left aside",
            substantive=False,
        ),
    ]
    decisions = [
        _decision(PHRASE, GPT_PHRASE, GROK_PHRASE, grok_third=THIRD),
        _decision(
            OPTIONAL, OPTIONAL_X, OPTIONAL_Y, result_class="AUTOMATICALLY_SUPPORTED"
        ),
        _decision(A_GRAVE, "", "à"),
        _decision(TECHNICAL, "ב״ה", 'ב"ה'),
    ]
    comparison = ComparisonFile(
        schema_version="review-comparison-v1",
        batch_id=BATCH,
        document_id=DOCUMENT_ID,
        source_bundle_sha256=bundle,
        gpt_output_sha256=sha256_text("gpt"),
        grok_output_sha256=sha256_text("grok"),
        page_originals=[],
        alignments=[],
        disputes=disputes,
        unresolved_text_page_ids=[],
    )
    payload = (comparison.model_dump_json() + "\n").encode("utf-8")
    doc = document_root(reviews, BATCH, DOCUMENT_ID)
    (doc / "comparison").mkdir(parents=True)
    (doc / "comparison" / "comparison.json").write_bytes(payload)
    (doc / "input").mkdir()
    (doc / "input" / "page_001.png").write_bytes(image)
    output = doc / "first_pass" / "output"
    output.mkdir(parents=True)
    (output / "transcription_gpt.json").write_text(
        gpt.model_dump_json(), encoding="utf-8"
    )
    (output / "transcription_grok.json").write_text(
        grok.model_dump_json(), encoding="utf-8"
    )
    document = DocumentReviewState(
        document_id=DOCUMENT_ID,
        language="fr",
        source_bundle_sha256=bundle,
        archive_transcription_sha256=sha256_text("archive"),
        pages=[
            PageAsset(
                page_id="page_001",
                reading_order=1,
                sha256=sha256_bytes(image),
                width=8,
                height=6,
                mime_type="image/png",
                original_filename="page_001.png",
            )
        ],
        first_pass=[],
        research=[],
        challenge_rounds=[
            ChallengeRoundState(
                round_index=1,
                providers=[],
                reconciled=True,
                challenge_contract="EVIDENCE_BOUND_V1",
            )
        ],
        comparison_sha256=sha256_bytes(payload),
        substantive_dispute_ids=[PHRASE, OPTIONAL, A_GRAVE, TECHNICAL],
        reconciled_decisions=decisions,
        estimated_work_units=1,
        execution_state="IN_PROGRESS",
        finalized=False,
    )
    state = ReviewBatchState(batch_id=BATCH, documents=[document])
    state_path = controller_dir(reviews, BATCH) / "state.json"
    state_path.parent.mkdir(parents=True)
    state_path.write_text(state.model_dump_json(), encoding="utf-8")
    return reviews


def _inputs(tmp_path: Path):
    return build_pending_localization_inputs(_write(tmp_path), BATCH, DOCUMENT_ID)


def _reply(item, status: str, boxes: list[dict[str, int]]) -> str:
    return json.dumps(
        {
            "candidate_id": item.subject_id,
            "page_image_sha256": item.page_image_sha256,
            "status": status,
            "boxes": boxes,
        }
    )


def test_pending_inputs_skip_equivalence_and_keep_alternatives(tmp_path: Path) -> None:
    items = _inputs(tmp_path)
    by_id = {item.dispute_id: item for item in items}
    assert set(by_id) == {PHRASE, OPTIONAL, A_GRAVE}
    assert by_id[PHRASE].requirement == "required"
    assert by_id[OPTIONAL].requirement == "optional"
    assert by_id[A_GRAVE].requirement == "required"
    assert by_id[PHRASE].finalized is False
    assert by_id[PHRASE].learning_candidate_required is False
    roles = {role for role, _text in by_id[PHRASE].alternatives}
    assert "original_gpt" in roles or "candidate_x" in roles
    assert THIRD in {text for _role, text in by_id[PHRASE].alternatives}
    assert by_id[PHRASE].gpt_text == GPT_PHRASE
    assert by_id[PHRASE].occurrence_uncertain is False
    assert {ref.provider for ref in by_id[PHRASE].provider_regions} == {"gpt", "grok"}


def test_agrave_context_keeps_both_provider_texts_uncertain(tmp_path: Path) -> None:
    item = next(row for row in _inputs(tmp_path) if row.dispute_id == A_GRAVE)
    assert item.occurrence_uncertain is True
    blob = "\n".join(note.text for note in item.context_notes)
    assert "Salutations" in blob
    assert "réponse à ma lettre" in blob
    assert all(note.established_location is False for note in item.context_notes)
    assert any(note.uncertain for note in item.context_notes)
    prompt = render_pending_prompt(item)
    assert prompt.startswith(render_prompt(item.as_pilot_case()))
    assert "occurrence_identity: UNCERTAIN" in prompt
    assert "Do not return PROPOSED" in prompt
    assert "not a pixel location" in prompt
    rejected = interpret_pending_output(
        item,
        _reply(item, "PROPOSED", [{"x": 1, "y": 1, "width": 2, "height": 2}]),
        tool="synthetic",
        model_id="fixture",
    )
    assert rejected.status == "ERROR"
    assert rejected.boxes == []


def test_validation_keeps_historical_geometry_rules(tmp_path: Path) -> None:
    item = next(row for row in _inputs(tmp_path) if row.dispute_id == PHRASE)
    proposed = interpret_pending_output(
        item,
        _reply(item, "PROPOSED", [{"x": 1, "y": 1, "width": 3, "height": 2}]),
        tool="synthetic",
        model_id="fixture",
    )
    assert proposed.status == "PROPOSED"
    assert proposed.boxes[0] == normalize_measured_pixels(
        x=1, y=1, width=3, height=2, page_width=8, page_height=6
    )
    ambiguous = interpret_pending_output(
        item,
        _reply(
            item,
            "AMBIGUOUS",
            [
                {"x": 0, "y": 0, "width": 2, "height": 2},
                {"x": 3, "y": 1, "width": 2, "height": 2},
            ],
        ),
        tool="synthetic",
        model_id="fixture",
    )
    assert ambiguous.status == "AMBIGUOUS"
    assert len(ambiguous.boxes) == 2
    missing = interpret_pending_output(
        item, _reply(item, "NOT_FOUND", []), tool="synthetic", model_id="fixture"
    )
    assert missing.status == "NOT_FOUND"
    assert missing.boxes == []
    invalid = interpret_pending_output(
        item, "{not json", tool="synthetic", model_id="fixture"
    )
    assert invalid.status == "ERROR"
    outside = interpret_pending_output(
        item,
        _reply(item, "PROPOSED", [{"x": 7, "y": 1, "width": 3, "height": 2}]),
        tool="synthetic",
        model_id="fixture",
    )
    assert outside.status == "ERROR"
    full = interpret_pending_output(
        item,
        _reply(item, "PROPOSED", [{"x": 0, "y": 0, "width": 8, "height": 6}]),
        tool="synthetic",
        model_id="fixture",
    )
    assert full.status == "ERROR"
    wrong_image = interpret_pending_output(
        item,
        json.dumps(
            {
                "candidate_id": item.subject_id,
                "page_image_sha256": "a" * 64,
                "status": "NOT_FOUND",
                "boxes": [],
            }
        ),
        tool="synthetic",
        model_id="fixture",
    )
    assert wrong_image.status == "ERROR"


def test_store_refuses_replacement_and_workspace_rejects_wrong_image(
    tmp_path: Path,
) -> None:
    reviews = _write(tmp_path)
    item = next(
        row
        for row in build_pending_localization_inputs(reviews, BATCH, DOCUMENT_ID)
        if row.dispute_id == PHRASE
    )
    proposal = interpret_pending_output(
        item,
        _reply(item, "PROPOSED", [{"x": 1, "y": 1, "width": 2, "height": 2}]),
        tool="synthetic",
        model_id="fixture",
    )
    from transcription_review_agent.review.pending_localization import bind_record

    record = bind_record(item, proposal, synthetic=True)
    path = tmp_path / "localization" / "pending_visual_proposals.json"
    store_pending_proposal(path, record)
    store_pending_proposal(path, record)
    changed = record.model_copy(update={"synthetic_fixture": False})
    with pytest.raises(ReviewIntegrityError, match="replace"):
        store_pending_proposal(path, changed)
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    loaded = proposals_for_workspace(
        path,
        [case.case for case in session.cases()],
        page_sha256=item.page_image_sha256,
        page_width=8,
        page_height=6,
        comparison_sha256=item.comparison_sha256,
    )
    assert loaded[PHRASE].synthetic_fixture is True
    sidecar = load_pending_sidecar(path)
    sidecar.records[0] = sidecar.records[0].model_copy(
        update={"comparison_sha256": sha256_text("other")}
    )
    mismatched = tmp_path / "mismatch.json"
    mismatched.write_text(sidecar.model_dump_json(), encoding="utf-8")
    with pytest.raises(ReviewIntegrityError, match="displayed page"):
        proposals_for_workspace(
            mismatched,
            [case.case for case in session.cases()],
            page_sha256=item.page_image_sha256,
            page_width=8,
            page_height=6,
            comparison_sha256=item.comparison_sha256,
        )


def test_historical_prompt_and_pilot_binding_stay_unchanged() -> None:
    case = PilotCase(
        candidate_id="lc_" + "ab" * 10,
        dispute_id="dsp_" + "cd" * 8,
        document_id=105,
        page_id="page_001",
        page_image_sha256="e" * 64,
        page_width=10,
        page_height=10,
        dispute_category="MISSING_CONTENT",
        gpt_text="left",
        grok_text="right",
        image_path="page.jpg",
    )
    historical = render_prompt(case)
    assert "pending-review-localization-context-1" not in historical
    assert is_pilot_dispute(105, "page_001", "MISSING_CONTENT")
    proposal = interpret_model_output(
        case,
        json.dumps(
            {
                "candidate_id": case.candidate_id,
                "page_image_sha256": case.page_image_sha256,
                "status": "NOT_FOUND",
                "boxes": [],
            }
        ),
        ModelResponse(text="{}", model_id="fixture", tool="synthetic"),
    )
    with pytest.raises(ReviewIntegrityError, match="pilot"):
        bind_visual_proposals(
            VisualProposalSidecar(results=[proposal]),
            [
                ProposalBinding(
                    candidate_id=case.candidate_id,
                    dispute_id=case.dispute_id,
                    document_id=482,
                    page_id="page_001",
                    page_image_sha256=case.page_image_sha256,
                    page_width=10,
                    page_height=10,
                    dispute_category="WORDING",
                    pilot=False,
                )
            ],
        )


def test_desktop_task_is_separate_and_accepts_only_synthetic_replies(
    tmp_path: Path,
) -> None:
    reviews = _write(tmp_path)
    before = {
        path: sha256_bytes(path.read_bytes())
        for path in (document_root(reviews, BATCH, DOCUMENT_ID) / "first_pass").rglob(
            "*.json"
        )
    }
    item = next(
        row
        for row in build_pending_localization_inputs(reviews, BATCH, DOCUMENT_ID)
        if row.dispute_id == PHRASE
    )
    plan = prepare_localization_task(item, tmp_path / "task")
    assert plan.stage == LOCALIZATION_STAGE
    assert plan.executed is False
    assert ":localization:" in plan.task_id
    assert "first_pass" not in plan.task_id
    assert sha256_bytes(plan.image_path.read_bytes()) == item.page_image_sha256
    assert "Do not choose which reading is correct" in plan.message
    assert "Do not transcribe the page" in plan.message
    assert "windows_image_path:" not in plan.message
    addressed = prepare_localization_task(
        item,
        tmp_path / "addressed",
        windows_image_path=r"C:\loc\page_001.png",
    )
    assert r"windows_image_path: C:\loc\page_001.png" in addressed.message
    assert "Read that image by its absolute Windows path." in addressed.message
    assert addressed.request_sha256 == plan.request_sha256
    schema = json.loads((plan.task_dir / "model_output_schema.json").read_text())
    assert schema["properties"]["status"]["enum"] == [
        "PROPOSED",
        "AMBIGUOUS",
        "NOT_FOUND",
    ]
    request = localization_desktop_request(
        plan, thread_id="thread-1", transport_request_id="transport-1"
    )
    assert request.image_sha256 == (item.page_image_sha256,)
    assert "transport_request_id: transport-1" in request.message
    destination = tmp_path / "out" / "pending_visual_proposals.json"
    record = accept_localization_reply(
        item,
        plan,
        _reply(item, "PROPOSED", [{"x": 1, "y": 1, "width": 2, "height": 2}]).encode(),
        destination,
        synthetic=True,
    )
    assert record.synthetic_fixture is True
    assert record.proposal.status == "PROPOSED"
    after = {
        path: sha256_bytes(path.read_bytes())
        for path in (document_root(reviews, BATCH, DOCUMENT_ID) / "first_pass").rglob(
            "*.json"
        )
    }
    assert before == after
    with pytest.raises(ReviewPolicyError):
        reply_delivery_prompt(plan.message, "localization")
    with pytest.raises(ReviewUsageError):
        assess_review_dispatch("gpt", "localization")
    dispatched = WorkRequest(
        provider="gpt",
        provider_interface="GPT_WORK",
        task_id="t",
        job_id="j",
        batch_id=BATCH,
        document_id=1,
        stage="localization",
        attempt=1,
        source_bundle_sha256="a" * 64,
        output_relative_path="out.json",
        page_ids=["page_001"],
        forbidden_inputs=[],
    )
    assert dispatched.stage == "localization"
    with pytest.raises(ReviewPathError):
        prepare_localization_task(
            item,
            Path("/tmp/doc482_phase4_preview/acceptance/task"),
        )


def test_workspace_draws_one_proposal_and_keeps_ambiguity(tmp_path: Path) -> None:
    reviews = _write(tmp_path)
    items = {
        row.dispute_id: row
        for row in build_pending_localization_inputs(reviews, BATCH, DOCUMENT_ID)
    }
    from transcription_review_agent.review.pending_localization import bind_record

    phrase = interpret_pending_output(
        items[PHRASE],
        _reply(items[PHRASE], "PROPOSED", [{"x": 1, "y": 1, "width": 2, "height": 2}]),
        tool="synthetic",
        model_id="fixture",
    )
    ambiguous = interpret_pending_output(
        items[A_GRAVE],
        _reply(
            items[A_GRAVE],
            "AMBIGUOUS",
            [
                {"x": 0, "y": 0, "width": 2, "height": 2},
                {"x": 3, "y": 1, "width": 2, "height": 2},
            ],
        ),
        tool="synthetic",
        model_id="fixture",
    )
    path = (
        document_root(reviews, BATCH, DOCUMENT_ID)
        / "localization"
        / "pending_visual_proposals.json"
    )
    store_pending_proposal(path, bind_record(items[PHRASE], phrase, synthetic=True))
    store_pending_proposal(path, bind_record(items[A_GRAVE], ambiguous, synthetic=True))
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    from transcription_review_agent.review.human_review_workspace import (
        load_review_proposals,
        sealed_pages,
    )

    pages = sealed_pages(reviews, BATCH, DOCUMENT_ID)
    loaded = load_review_proposals(reviews, session, pages)
    html = render_workspace_html(
        session,
        token="token",
        pages=pages,
        preview_label="בדיקה",
        proposals=loaded,
    )
    phrase_html = html.split(f'id="case-{PHRASE}"', 1)[1].split("</article>", 1)[0]
    grave_html = html.split(f'id="case-{A_GRAVE}"', 1)[1].split("</article>", 1)[0]
    assert 'data-auto-focus="1"' in phrase_html
    assert 'data-provenance="MODEL_PROPOSED"' in phrase_html
    assert "נתון בדיקה" in phrase_html
    assert 'data-location-status="AMBIGUOUS"' in grave_html
    assert 'data-auto-focus="0"' in grave_html
    assert grave_html.count('class="proposal"') == 2
    assert "הצעה 1" in grave_html and "הצעה 2" in grave_html
    assert "האזור המדויק לא נקבע" in html or "אף אחת לא נבחרה" in grave_html
    assert 'id="fit-page"' in html
    assert 'id="zoom-in"' in html
    assert "שמירת ההחלטה אינה מאשרת מיקום" in html
    missing = render_workspace_html(
        session, token="token", pages=pages, preview_label="בדיקה", proposals={}
    )
    assert 'data-location-status="MISSING"' in missing
    assert "עדיין לא בוצע איתור" in missing


def test_occurrence_withholding_is_not_called_a_technical_failure(
    tmp_path: Path,
) -> None:
    reviews = _write(tmp_path)
    items = {
        row.dispute_id: row
        for row in build_pending_localization_inputs(reviews, BATCH, DOCUMENT_ID)
    }
    from transcription_review_agent.review.pending_localization import bind_record

    withheld = interpret_pending_output(
        items[A_GRAVE],
        _reply(items[A_GRAVE], "PROPOSED", [{"x": 1, "y": 1, "width": 2, "height": 2}]),
        tool="synthetic",
        model_id="fixture",
    )
    failed = interpret_pending_output(
        items[PHRASE], "{not json", tool="synthetic", model_id="fixture"
    )
    absent = interpret_pending_output(
        items[OPTIONAL],
        _reply(items[OPTIONAL], "NOT_FOUND", []),
        tool="synthetic",
        model_id="fixture",
    )
    path = (
        document_root(reviews, BATCH, DOCUMENT_ID)
        / "localization"
        / "pending_visual_proposals.json"
    )
    store_pending_proposal(path, bind_record(items[A_GRAVE], withheld, synthetic=True))
    store_pending_proposal(path, bind_record(items[PHRASE], failed, synthetic=True))
    store_pending_proposal(path, bind_record(items[OPTIONAL], absent, synthetic=True))
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    from transcription_review_agent.review.human_review_workspace import (
        load_review_proposals,
        sealed_pages,
    )

    pages = sealed_pages(reviews, BATCH, DOCUMENT_ID)
    html = render_workspace_html(
        session,
        token="token",
        pages=pages,
        preview_label="בדיקה",
        proposals=load_review_proposals(reviews, session, pages),
    )
    grave = html.split(f'id="case-{A_GRAVE}"', 1)[1].split("</article>", 1)[0]
    phrase = html.split(f'id="case-{PHRASE}"', 1)[1].split("</article>", 1)[0]
    optional = html.split(f'id="case-{OPTIONAL}"', 1)[1].split("</article>", 1)[0]
    assert 'data-location-status="ERROR"' in grave
    assert 'data-withheld-reason="occurrence_identity"' in grave
    assert "לא ניתן היה לזהות בוודאות לאיזה מופע בטקסט מתייחסת המחלוקת" in grave
    assert "בקשת המיקום נכשלה" not in grave
    assert 'class="proposal"' not in grave
    assert 'data-location-status="ERROR"' in phrase
    assert "data-withheld-reason" not in phrase
    assert "בקשת המיקום נכשלה" in phrase
    assert "זו תקלה טכנית" in phrase
    assert 'data-location-status="NOT_FOUND"' in optional
    assert "האיתור הושלם בלי אזור" in optional
    missing = render_workspace_html(
        session, token="token", pages=pages, preview_label="בדיקה", proposals={}
    )
    assert "עדיין לא בוצע איתור" in missing


def test_transcription_decision_does_not_change_localization(tmp_path: Path) -> None:
    reviews = _write(tmp_path)
    items = {
        row.dispute_id: row
        for row in build_pending_localization_inputs(reviews, BATCH, DOCUMENT_ID)
    }
    from transcription_review_agent.review.pending_localization import bind_record

    proposal = interpret_pending_output(
        items[PHRASE],
        _reply(items[PHRASE], "PROPOSED", [{"x": 1, "y": 1, "width": 2, "height": 2}]),
        tool="synthetic",
        model_id="fixture",
    )
    path = (
        document_root(reviews, BATCH, DOCUMENT_ID)
        / "localization"
        / "pending_visual_proposals.json"
    )
    store_pending_proposal(path, bind_record(items[PHRASE], proposal, synthetic=True))
    before = path.read_bytes()
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    case = next(item.case for item in session.cases() if item.case.dispute_id == PHRASE)
    session.submit(
        HumanDecisionSubmission(
            submission_id="keep-localization",
            dispute_id=PHRASE,
            action="select_alternative",
            alternative_id=case.alternatives[0].alternative_id,
            expected_comparison_sha256=case.comparison_sha256,
            expected_reconciliation_sha256=case.reconciliation_sha256,
            expected_source_bundle_sha256=case.source_bundle_sha256,
            expected_challenge_round_index=case.challenge_round_index,
            expected_challenge_contract=case.challenge_contract,
        )
    )
    assert path.read_bytes() == before
    assert load_pending_sidecar(path).records[0].proposal.status == "PROPOSED"
    assert (
        load_pending_sidecar(path).records[0].proposal.human_verification_status
        == "NOT_VERIFIED"
    )


def test_trial_command_is_text_only() -> None:
    command = format_trial_command(
        reviews_dir=LIVE / "reviews",
        batch_id=BATCH,
        document_id=482,
        dispute_id=PHRASE,
        output_dir=Path("/tmp/doc482_localization_trial_canard"),
        thread_id="THREAD",
    )
    assert "CodexDesktopClient.send" not in command.split("The authorized live step")[0]
    assert PHRASE in command
    assert "prepared_only" in command


def test_live_document_482_eligibility_when_present() -> None:
    reviews = LIVE / "reviews"
    if not (reviews / "batch_batch-000001").is_dir():
        pytest.skip("live document 482 review is not on this machine")
    items = build_pending_localization_inputs(reviews, BATCH, 482)
    by_id = {item.dispute_id: item for item in items}
    assert len(items) == 7
    assert sum(item.requirement == "required" for item in items) == 4
    assert sum(item.requirement == "optional" for item in items) == 3
    assert TECHNICAL not in by_id
    grave = by_id[A_GRAVE]
    assert grave.occurrence_uncertain is True
    blob = "\n".join(note.text for note in grave.context_notes)
    assert "Salutations" in blob
    assert grave.page_width == 3000
    assert grave.page_height == 4000
    assert grave.page_image_sha256 == sha256_bytes(Path(grave.image_path).read_bytes())
