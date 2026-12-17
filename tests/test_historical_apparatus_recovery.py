"""Salutations recovery subject, display selection, and overlay controls."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.bundling.publish import canonical_json
from transcription_review_agent.review.display_proposal_selection import (
    SourcedProposal,
    choose_display_proposals,
)
from transcription_review_agent.review.errors import ReviewIntegrityError
from transcription_review_agent.review.historical_apparatus_recovery import (
    DIPLOMATIC_GPT,
    DIPLOMATIC_GROK,
    assemble_recovery_subject,
    write_recovery_file,
)
from transcription_review_agent.review.human_review_workspace import (
    _OVERLAY_SCRIPT,
    render_workspace_html,
)
from transcription_review_agent.review.human_verification import (
    HumanDecisionSubmission,
    HumanVerificationIntegrityError,
    HumanVerificationRejected,
    HumanVerificationSession,
)
from transcription_review_agent.review.human_verification_packet import (
    _proposal_overlay,
)
from transcription_review_agent.review.models import (
    ApparatusNote,
    ChallengeDecision,
    ChallengeOutput,
    ComparisonFile,
    CoverageReport,
    Dispute,
    DisputeCategory,
    EvidenceReference,
    FirstPassOutput,
    LineReading,
    PageTranscription,
    ReconciledDecision,
    RegionAlignment,
    TextRegion,
)
from transcription_review_agent.review.paths import controller_dir, document_root
from transcription_review_agent.review.pending_localization import PendingProposalRecord
from transcription_review_agent.review.runtime import (
    ChallengeRoundState,
    DocumentReviewState,
    PageAsset,
    ReviewBatchState,
)
from transcription_review_agent.review.visual_localization import (
    ProposalProvenance,
    VisualProposal,
    normalize_measured_pixels,
)

BATCH = "batch-000001"
DOCUMENT_ID = 7
HISTORICAL_ID = "dsp_5e13a40e85916f80"
OTHER_ID = "dsp_1111111111111111"
ALIGNMENT_ID = "aln_d72ef65fd19ef3d4"
PAGE = b"synthetic-page-image"


def _page(provider: str) -> PageTranscription:
    insertions = []
    regions = [
        TextRegion(
            region_id="page_001-r07",
            order=1,
            lines=[LineReading(line_id="g", text=DIPLOMATIC_GPT)],
        )
    ]
    if provider == "grok":
        regions = [
            TextRegion(
                region_id="page_001-r04",
                order=1,
                lines=[LineReading(line_id="k", text=DIPLOMATIC_GROK)],
            )
        ]
        insertions = [ApparatusNote(region_id="page_001-r04", text="à")]
    return PageTranscription(
        page_id="page_001",
        reading_order=1,
        diplomatic_transcription=DIPLOMATIC_GPT,
        regions=regions,
        unreadable_spans=[],
        alternative_readings=[],
        attention_items=[],
        coverage=CoverageReport(
            coverage_complete=True,
            unresolved_text_present=False,
            examined_region_ids=[regions[0].region_id],
        ),
        cancellations=[],
        insertions=insertions,
        marginal_notes=[],
        inaccessible_or_ambiguous=[],
    )


def _first(provider: str) -> FirstPassOutput:
    interface = "GPT_WORK" if provider == "gpt" else "GROK"
    return FirstPassOutput(
        provider=provider,  # type: ignore[arg-type]
        provider_interface=interface,  # type: ignore[arg-type]
        task_id=f"{BATCH}:{DOCUMENT_ID}:first_pass:r0:{provider}:a1",
        job_id=f"job:{BATCH}:{DOCUMENT_ID}:first_pass:r0:{provider}:a1",
        batch_id=BATCH,
        document_id=DOCUMENT_ID,
        attempt=1,
        source_bundle_sha256="11" * 32,
        pages=[_page(provider)],
    )


def _challenge(provider: str) -> ChallengeOutput:
    interface = "GPT_WORK" if provider == "gpt" else "GROK"
    return ChallengeOutput(
        provider=provider,  # type: ignore[arg-type]
        provider_interface=interface,  # type: ignore[arg-type]
        task_id=f"{BATCH}:{DOCUMENT_ID}:challenge:r1:{provider}:a1",
        job_id=f"job:{BATCH}:{DOCUMENT_ID}:challenge:r1:{provider}:a1",
        batch_id=BATCH,
        document_id=DOCUMENT_ID,
        attempt=1,
        source_bundle_sha256="11" * 32,
        round_index=1,
        decisions=[
            ChallengeDecision(
                dispute_id=HISTORICAL_ID,
                decision="UNRESOLVED",
                visual_evidence="The questioned insertion was not located on the page.",
                evidence_ref=EvidenceReference(
                    kind="GROUP",
                    evidence_id="grp_799862360cfac60e",
                    page_id="page_001",
                ),
                evidence_assessment="INSUFFICIENT",
            )
        ],
    )


def _alignment(*, gpt_regions: list[str], grok_regions: list[str]) -> RegionAlignment:
    return RegionAlignment(
        alignment_id=ALIGNMENT_ID,
        page_id="page_001",
        kind="matched",
        gpt_region_ids=gpt_regions,
        grok_region_ids=grok_regions,
        gpt_text=DIPLOMATIC_GPT,
        grok_text=DIPLOMATIC_GROK,
        sequence=19,
    )


def _comparison(
    *,
    gpt_sha: str,
    grok_sha: str,
    diagnostic: bool,
) -> ComparisonFile:
    historical = Dispute(
        dispute_id=HISTORICAL_ID if not diagnostic else "dsp_bc1859d4d7c89700",
        category=DisputeCategory.CANCELLATION_OR_INSERTION,
        page_id="page_001",
        gpt_region_ids=["page_001-r04"] if not diagnostic else ["page_001-r07"],
        grok_region_ids=["page_001-r02"] if not diagnostic else ["page_001-r04"],
        gpt_text="",
        grok_text="à",
        substantive=True,
    )
    disputes = [historical]
    if not diagnostic:
        disputes.append(
            Dispute(
                dispute_id=OTHER_ID,
                category=DisputeCategory.WORDING,
                page_id="page_001",
                gpt_text="alpha",
                grok_text="beta",
                substantive=True,
            )
        )
    return ComparisonFile(
        schema_version="review-comparison-v1",
        batch_id=BATCH,
        document_id=DOCUMENT_ID,
        source_bundle_sha256="11" * 32,
        gpt_output_sha256=gpt_sha,
        grok_output_sha256=grok_sha,
        page_originals=[],
        alignments=[
            _alignment(
                gpt_regions=["page_001-r07"],
                grok_regions=["page_001-r04"],
            )
        ],
        disputes=disputes,
        unresolved_text_page_ids=[],
    )


def _decision(dispute_id: str, gpt_text: str, grok_text: str) -> ReconciledDecision:
    return ReconciledDecision(
        dispute_id=dispute_id,
        decision="UNRESOLVED",
        agreed=False,
        result_class="UNRESOLVED",
        basis="PROVIDER_UNRESOLVED",
        candidate_x_text=gpt_text,
        candidate_y_text=grok_text,
        gpt_decision="UNRESOLVED",
        grok_decision="UNRESOLVED",
        gpt_evidence_assessment="INSUFFICIENT",
        grok_evidence_assessment="INSUFFICIENT",
    )


def _write_tree(root: Path) -> Path:
    reviews = root / "reviews"
    document = document_root(reviews, BATCH, DOCUMENT_ID)
    gpt = _first("gpt")
    grok = _first("grok")
    gpt_bytes = (canonical_json(gpt)).encode("utf-8")
    grok_bytes = (canonical_json(grok)).encode("utf-8")
    gpt_path = document / "first_pass" / "output" / "transcription_gpt.json"
    grok_path = document / "first_pass" / "output" / "transcription_grok.json"
    gpt_path.parent.mkdir(parents=True)
    gpt_path.write_bytes(gpt_bytes)
    grok_path.write_bytes(grok_bytes)
    for name, model in (
        ("challenge_gpt.json", _challenge("gpt")),
        ("challenge_grok.json", _challenge("grok")),
    ):
        path = document / "challenge_round_01" / "output" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(canonical_json(model), encoding="utf-8")
    diagnostic = _comparison(
        gpt_sha=sha256_bytes(gpt_bytes),
        grok_sha=sha256_bytes(grok_bytes),
        diagnostic=True,
    )
    diagnostic_path = document / "human_verification" / "diagnostic_comparison.json"
    diagnostic_path.parent.mkdir(parents=True)
    diagnostic_path.write_text(canonical_json(diagnostic), encoding="utf-8")
    comparison = _comparison(
        gpt_sha=sha256_bytes(gpt_bytes),
        grok_sha=sha256_bytes(grok_bytes),
        diagnostic=False,
    )
    comparison_bytes = canonical_json(comparison).encode("utf-8")
    comparison_path = document / "comparison" / "comparison.json"
    comparison_path.parent.mkdir(parents=True)
    comparison_path.write_bytes(comparison_bytes)
    image = document / "input" / "page_001.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(PAGE)
    state = ReviewBatchState(
        batch_id=BATCH,
        documents=[
            DocumentReviewState(
                document_id=DOCUMENT_ID,
                language="fr",
                source_bundle_sha256="11" * 32,
                archive_transcription_sha256="22" * 32,
                pages=[
                    PageAsset(
                        page_id="page_001",
                        reading_order=1,
                        sha256=sha256_bytes(PAGE),
                        width=20,
                        height=30,
                        original_filename="page_001.jpg",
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
                comparison_sha256=sha256_bytes(comparison_bytes),
                substantive_dispute_ids=[HISTORICAL_ID, OTHER_ID],
                reconciled_decisions=[
                    _decision(HISTORICAL_ID, "", "à"),
                    _decision(OTHER_ID, "alpha", "beta"),
                ],
                estimated_work_units=1,
            )
        ],
    )
    state_path = controller_dir(reviews, BATCH) / "state.json"
    state_path.parent.mkdir(parents=True)
    state_path.write_text(canonical_json(state), encoding="utf-8")
    return reviews


def _open(root: Path) -> HumanVerificationSession:
    reviews = _write_tree(root)
    subject = assemble_recovery_subject(reviews, BATCH, DOCUMENT_ID)
    write_recovery_file(
        document_root(reviews, BATCH, DOCUMENT_ID)
        / "human_verification"
        / "historical_apparatus_recovery.json",
        subject,
    )
    return HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)


def _submit(
    session: HumanVerificationSession,
    dispute_id: str,
    *,
    submission_id: str,
    action: str = "select_alternative",
    alternative_id: str | None = "original_gpt",
    revision_of: int | None = None,
) -> HumanDecisionSubmission:
    case = next(
        item for item in session.evidence.cases if item.dispute_id == dispute_id
    )
    return HumanDecisionSubmission(
        submission_id=submission_id,
        dispute_id=dispute_id,
        action=action,  # type: ignore[arg-type]
        alternative_id=None if action != "select_alternative" else alternative_id,
        expected_comparison_sha256=session.evidence.comparison_sha256,
        expected_reconciliation_sha256=case.reconciliation_sha256,
        expected_source_bundle_sha256=session.evidence.source_bundle_sha256,
        expected_challenge_round_index=session.evidence.challenge_round_index,
        expected_challenge_contract=session.evidence.challenge_contract,
        revision_of=revision_of,
    )


def test_recovery_subject_is_stable_and_distinct(tmp_path: Path) -> None:
    session = _open(tmp_path)
    recovery = next(
        item
        for item in session.evidence.cases
        if item.presentation == "apparatus_recovery"
    )
    historical = next(
        item for item in session.evidence.cases if item.dispute_id == HISTORICAL_ID
    )
    assert recovery.dispute_id.startswith("rcv_")
    assert recovery.dispute_id != HISTORICAL_ID
    assert recovery.dispute_id != "dsp_bc1859d4d7c89700"
    assert recovery.gpt_text == DIPLOMATIC_GPT
    assert recovery.grok_text == DIPLOMATIC_GROK
    assert recovery.historical_decision is None
    assert recovery.historical_result_class is None
    assert recovery.adjudicable is True
    assert historical.presentation == "historical_defective_occurrence"
    assert historical.adjudicable is False
    assert historical.historical_decision == "UNRESOLVED"
    assert historical.gpt_text == ""
    assert historical.grok_text == "à"
    progress = session.progress()
    assert progress.unresolved_historical_dependencies == 1
    assert progress.required_count == 2
    again = assemble_recovery_subject(session.reviews_dir, BATCH, DOCUMENT_ID)
    assert again.subject_id == recovery.dispute_id
    html = render_workspace_html(
        session, token="token", pages=[], preview_label="בדיקה מבודדת"
    )
    assert "הזזת מסגרת" in html
    assert "הסתרת מסגרת" in html
    assert "הצגת מסגרת" in html
    assert "החזרה למקום השמור" in html
    assert "השאלה היא אם כתב היד המקורי תומך בסימון ההוספה" in html
    assert "אין כאן טופס הכרעה" in html
    assert "תלות היסטורית שלא נפתרה" in html


def test_wrong_evidence_hash_and_wrong_identity_are_rejected(tmp_path: Path) -> None:
    session = _open(tmp_path)
    gpt = (
        document_root(session.reviews_dir, BATCH, DOCUMENT_ID)
        / "first_pass"
        / "output"
        / "transcription_gpt.json"
    )
    original = gpt.read_bytes()
    gpt.write_bytes(original + b" ")
    with pytest.raises(HumanVerificationIntegrityError, match="hash mismatch"):
        HumanVerificationSession.open(session.reviews_dir, BATCH, DOCUMENT_ID)
    gpt.write_bytes(original)
    path = (
        document_root(session.reviews_dir, BATCH, DOCUMENT_ID)
        / "human_verification"
        / "historical_apparatus_recovery.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["subjects"][0]["subject_id"] = "rcv_" + "ab" * 8
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(HumanVerificationIntegrityError, match="subject id"):
        HumanVerificationSession.open(session.reviews_dir, BATCH, DOCUMENT_ID)


def test_recovery_decision_cannot_target_the_historical_dispute(tmp_path: Path) -> None:
    session = _open(tmp_path)
    recovery = next(
        item
        for item in session.evidence.cases
        if item.presentation == "apparatus_recovery"
    )
    with pytest.raises(HumanVerificationRejected, match="not the recovery subject"):
        session.submit(
            _submit(session, HISTORICAL_ID, submission_id="historical-target")
        )
    selected = session.submit(
        _submit(
            session,
            recovery.dispute_id,
            submission_id="recovery-reading",
            alternative_id="original_grok",
        )
    )
    assert selected.dispute_id == recovery.dispute_id
    assert selected.dispute_id != HISTORICAL_ID
    assert selected.selected_text == DIPLOMATIC_GROK
    assert selected.closes_challenge is False
    abstained = session.submit(
        _submit(
            session,
            recovery.dispute_id,
            submission_id="recovery-abstain",
            action="abstain",
            revision_of=1,
        )
    )
    assert abstained.action == "abstain"
    assert abstained.dispute_id == recovery.dispute_id
    journal = (
        document_root(session.reviews_dir, BATCH, DOCUMENT_ID)
        / "human_verification"
        / "decisions.jsonl"
    )
    stored = journal.read_text(encoding="utf-8")
    assert HISTORICAL_ID not in stored
    assert recovery.historical_decision is None
    reopened = HumanVerificationSession.open(session.reviews_dir, BATCH, DOCUMENT_ID)
    historical = next(
        item for item in reopened.evidence.cases if item.dispute_id == HISTORICAL_ID
    )
    assert historical.historical_decision == "UNRESOLVED"
    assert historical.adjudicable is False


def _record(
    dispute_id: str, request: str, *, boxes: bool, status: str = "PROPOSED"
) -> PendingProposalRecord:
    image = "cd" * 32
    visual_boxes = []
    if boxes:
        visual_boxes.append(
            normalize_measured_pixels(
                x=10, y=20, width=30, height=40, page_width=100, page_height=200
            )
        )
    proposal = VisualProposal(
        candidate_id="lc_" + request[:20],
        dispute_id=dispute_id,
        document_id=DOCUMENT_ID,
        page_id="page_001",
        page_image_sha256=image,
        page_width=100,
        page_height=200,
        dispute_category="WORDING",
        status=status,  # type: ignore[arg-type]
        method="MODEL_PROPOSAL",
        provenance=ProposalProvenance(
            image_sha256=image,
            method_version="indexed-overlapping-horizontal-bands-1",
            model_id="codex-desktop",
            tool="codex-desktop",
            request_sha256=request,
            executed=True,
        ),
        boxes=visual_boxes,
        explanation="stored localization record",
    )
    return PendingProposalRecord(
        batch_id=BATCH,
        document_id=DOCUMENT_ID,
        dispute_id=dispute_id,
        comparison_sha256="aa" * 32,
        reconciliation_sha256="bb" * 32,
        source_bundle_sha256="cc" * 32,
        request_sha256=request,
        prompt_sha256="dd" * 32,
        occurrence_uncertain=False,
        proposal=proposal,
    )


def test_display_selection_keeps_accepted_records_and_hides_rejected_rectangles() -> (
    None
):
    accepted = _record(OTHER_ID, "12" * 32, boxes=True)
    old = _record(HISTORICAL_ID, "34" * 32, boxes=True)
    fresh = _record(HISTORICAL_ID, "56" * 32, boxes=True)
    rejected = _record("dsp_2222222222222222", "78" * 32, boxes=False, status="ERROR")
    chosen, selection = choose_display_proposals(
        [
            SourcedProposal(
                source_label="accepted-direct", role="accepted", record=accepted
            ),
            SourcedProposal(source_label="old-direct", role="superseded", record=old),
            SourcedProposal(source_label="new-band", role="new", record=fresh),
            SourcedProposal(
                source_label="rejected-raw", role="rejected", record=rejected
            ),
        ]
    )
    assert [item.request_sha256 for item in chosen] == [
        accepted.request_sha256,
        fresh.request_sha256,
    ]
    assert old.request_sha256 not in {item.request_sha256 for item in chosen}
    assert rejected.request_sha256 not in {item.request_sha256 for item in chosen}
    replacement = next(
        item for item in selection.choices if item.dispute_id == HISTORICAL_ID
    )
    assert replacement.supersedes_request_sha256 == old.request_sha256
    assert replacement.effect == "display_only"
    assert "לתצוגה בלבד" in replacement.operator_note_he
    assert {item.role for item in selection.withheld} == {"superseded", "rejected"}
    with pytest.raises(ReviewIntegrityError, match="accepted"):
        choose_display_proposals(
            [
                SourcedProposal(
                    source_label="accepted", role="accepted", record=accepted
                ),
                SourcedProposal(
                    source_label="new",
                    role="new",
                    record=_record(OTHER_ID, "90" * 32, boxes=True),
                ),
            ]
        )
    with pytest.raises(ReviewIntegrityError, match="retained"):
        choose_display_proposals(
            [
                SourcedProposal(
                    source_label="kept",
                    role="retained",
                    record=_record("dsp_3333333333333333", "91" * 32, boxes=True),
                )
            ]
        )


def test_overlay_controls_are_display_only() -> None:
    box = normalize_measured_pixels(
        x=10, y=20, width=30, height=40, page_width=100, page_height=200
    )
    proposal = VisualProposal(
        candidate_id="lc_" + "a" * 20,
        dispute_id=OTHER_ID,
        document_id=DOCUMENT_ID,
        page_id="page_001",
        page_image_sha256="cd" * 32,
        page_width=100,
        page_height=200,
        dispute_category="WORDING",
        status="PROPOSED",
        method="MODEL_PROPOSAL",
        provenance=ProposalProvenance(
            image_sha256="cd" * 32,
            method_version="test",
            model_id="test",
            tool="test",
            request_sha256="12" * 32,
            executed=True,
        ),
        boxes=[box],
    )
    drawn = _proposal_overlay(proposal)
    assert 'data-original-left="' in drawn
    assert 'data-ox="' in drawn
    assert "fetch(" not in _OVERLAY_SCRIPT
    assert "localStorage" not in _OVERLAY_SCRIPT
    assert "data-moved" in _OVERLAY_SCRIPT
    assert "data-original-left" in _OVERLAY_SCRIPT
    assert "try { hit.box.setPointerCapture(event.pointerId); }" in _OVERLAY_SCRIPT
    assert (
        'window.vsGesture = {owner: "overlay", pointerId: event.pointerId}'
        in _OVERLAY_SCRIPT
    )
