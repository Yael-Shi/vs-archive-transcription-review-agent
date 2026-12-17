"""Human-decision integration, closure readiness, and isolated finalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_historical_apparatus_recovery import (
    DIPLOMATIC_GPT,
    DIPLOMATIC_GROK,
    HISTORICAL_ID,
    _first,
    _open as _open_recovery,
    _submit as _submit_recovery,
)
from test_review_challenge_closure import REASON
from test_review_challenge_selection import (
    _answer_and_accept,
    _publish,
    _setup,
)
from transcription_review_agent.bundling.hashing import sha256_bytes, sha256_text
from transcription_review_agent.codex_desktop.execution_boundary import (
    require_desktop_dispatch_containment,
)
from transcription_review_agent.codex_desktop.execution_boundary import (
    DesktopContainmentBlocked,
)
from transcription_review_agent.review.decision_integration import (
    HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
    assess_integration,
    render_integrated_transcription,
)
from transcription_review_agent.review.errors import ReviewPolicyError
from transcription_review_agent.review.human_verification import (
    HumanDecisionSubmission,
    HumanVerificationSession,
    human_ledger_path,
)
from transcription_review_agent.review.models import (
    ChallengeClosureRecord,
    ComparisonFile,
    CoverageReport,
    Dispute,
    DisputeCategory,
    EvidenceReference,
    FirstPassOutput,
    LineReading,
    PageTranscription,
    PartialAgreementSpan,
    ReconciledDecision,
    RegionAlignment,
    TextRegion,
)
from transcription_review_agent.review.paths import controller_dir, document_root
from transcription_review_agent.review.runtime import (
    ChallengeRoundState,
    DocumentReviewState,
    PageAsset,
    ReviewBatchState,
    ReviewStore,
)

BATCH = "batch-000001"
DOCUMENT_ID = 7


def _digest(seed: int) -> str:
    return f"{seed:064x}"


def _page(text: str) -> PageTranscription:
    return PageTranscription(
        page_id="page_001",
        reading_order=1,
        diplomatic_transcription=text,
        regions=[
            TextRegion(
                region_id="page_001-r1",
                order=1,
                lines=[LineReading(line_id="l1", text=text)],
            )
        ],
        unreadable_spans=[],
        alternative_readings=[],
        attention_items=[],
        coverage=CoverageReport(
            coverage_complete=True,
            unresolved_text_present=False,
            examined_region_ids=["page_001-r1"],
        ),
        cancellations=[],
        insertions=[],
        marginal_notes=[],
        inaccessible_or_ambiguous=[],
    )


def _output(provider: str, text: str) -> FirstPassOutput:
    interface = "GPT_WORK" if provider == "gpt" else "GROK"
    return FirstPassOutput(
        provider=provider,  # type: ignore[arg-type]
        provider_interface=interface,  # type: ignore[arg-type]
        task_id=f"task-{provider}",
        job_id=f"job-{provider}",
        batch_id=BATCH,
        document_id=DOCUMENT_ID,
        attempt=1,
        source_bundle_sha256=_digest(1),
        pages=[_page(text)],
    )


def _decision(
    dispute_id: str,
    gpt_text: str,
    grok_text: str,
    *,
    result_class: str = "UNRESOLVED",
    decision: str = "UNRESOLVED",
    selected: str | None = None,
    partial: list[PartialAgreementSpan] | None = None,
) -> ReconciledDecision:
    supported = result_class == "AUTOMATICALLY_SUPPORTED"
    return ReconciledDecision(
        dispute_id=dispute_id,
        decision=decision,  # type: ignore[arg-type]
        agreed=supported,
        result_class=result_class,  # type: ignore[arg-type]
        basis="DUAL_MODEL_VISUAL_SUPPORT" if supported else "PROVIDER_DISAGREEMENT",
        selected_reading=selected,
        candidate_x_text=gpt_text,
        candidate_y_text=grok_text,
        gpt_decision="CANDIDATE_X",
        grok_decision="CANDIDATE_Y",
        gpt_evidence_assessment="SUPPORTS_DECISION" if partial else None,
        grok_evidence_assessment="SUPPORTS_DECISION" if partial else None,
        gpt_evidence_ref=(
            None
            if partial is None
            else EvidenceReference(
                kind="GROUP", evidence_id="grp_test", page_id="page_001"
            )
        ),
        grok_evidence_ref=(
            None
            if partial is None
            else EvidenceReference(
                kind="GROUP", evidence_id="grp_test", page_id="page_001"
            )
        ),
        partial_agreements=partial,
    )


def _write(
    root: Path,
    disputes: list[Dispute],
    decisions: list[ReconciledDecision],
    alignments: list[RegionAlignment],
) -> Path:
    reviews = root / "reviews"
    comparison = ComparisonFile(
        schema_version="review-comparison-v1",
        batch_id=BATCH,
        document_id=DOCUMENT_ID,
        source_bundle_sha256=_digest(1),
        gpt_output_sha256=_digest(2),
        grok_output_sha256=_digest(3),
        page_originals=[],
        alignments=alignments,
        disputes=disputes,
        unresolved_text_page_ids=[],
    )
    payload = (comparison.model_dump_json() + "\n").encode("utf-8")
    comparison_path = (
        document_root(reviews, BATCH, DOCUMENT_ID) / "comparison" / "comparison.json"
    )
    comparison_path.parent.mkdir(parents=True)
    comparison_path.write_bytes(payload)
    document = DocumentReviewState(
        document_id=DOCUMENT_ID,
        language="fr",
        source_bundle_sha256=_digest(1),
        archive_transcription_sha256=_digest(4),
        pages=[
            PageAsset(
                page_id="page_001",
                reading_order=1,
                sha256=_digest(5),
                width=10,
                height=10,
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
        substantive_dispute_ids=[
            item.dispute_id for item in disputes if item.substantive
        ],
        reconciled_decisions=decisions,
        estimated_work_units=1,
    )
    state = ReviewBatchState(batch_id=BATCH, documents=[document])
    state_path = controller_dir(reviews, BATCH) / "state.json"
    state_path.parent.mkdir(parents=True)
    state_path.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return reviews


def _alignment(
    alignment_id: str, gpt_text: str, grok_text: str, regions: list[str], sequence: int
) -> RegionAlignment:
    return RegionAlignment(
        alignment_id=alignment_id,
        page_id="page_001",
        kind="matched",
        gpt_region_ids=list(regions),
        grok_region_ids=list(regions),
        gpt_text=gpt_text,
        grok_text=grok_text,
        sequence=sequence,
    )


def _dispute(
    dispute_id: str,
    gpt_text: str,
    grok_text: str,
    regions: list[str],
    *,
    category: DisputeCategory = DisputeCategory.WORDING,
) -> Dispute:
    return Dispute(
        dispute_id=dispute_id,
        category=category,
        page_id="page_001",
        gpt_region_ids=list(regions),
        grok_region_ids=list(regions),
        gpt_text=gpt_text,
        grok_text=grok_text,
        substantive=True,
    )


def _submission(
    session: HumanVerificationSession, dispute_id: str, **overrides: object
):
    case = next(
        item for item in session.evidence.cases if item.dispute_id == dispute_id
    )
    payload = {
        "submission_id": f"sub-{dispute_id}",
        "dispute_id": dispute_id,
        "action": "select_alternative",
        "alternative_id": "candidate_y",
        "expected_comparison_sha256": case.comparison_sha256,
        "expected_reconciliation_sha256": case.reconciliation_sha256,
        "expected_source_bundle_sha256": case.source_bundle_sha256,
        "expected_challenge_round_index": case.challenge_round_index,
        "expected_challenge_contract": case.challenge_contract,
    }
    payload.update(overrides)
    return HumanDecisionSubmission.model_validate(payload)


def _pair_fixture(root: Path) -> HumanVerificationSession:
    required = _dispute("dsp_required", "alpha one", "beta one", ["r-a"])
    optional = _dispute("dsp_optional", "model line", "other line", ["r-b"])
    repeated = _dispute("dsp_repeated", "token", "token-b", [])
    repeated = repeated.model_copy(
        update={"region_id": "r-repeat", "gpt_region_ids": [], "grok_region_ids": []}
    )
    disputes = [required, optional, repeated]
    decisions = [
        _decision("dsp_required", "alpha one", "beta one"),
        _decision(
            "dsp_optional",
            "model line",
            "other line",
            result_class="AUTOMATICALLY_SUPPORTED",
            decision="CANDIDATE_X",
            selected="model line",
        ),
        _decision("dsp_repeated", "token", "token-b"),
    ]
    alignments = [
        _alignment("aln_a", "alpha one", "beta one", ["r-a"], 1),
        _alignment("aln_b", "model line", "other line", ["r-b"], 2),
        _alignment("aln_c", "token extra", "token extra", ["r-repeat"], 3),
        _alignment("aln_d", "token extra", "token extra", ["r-repeat"], 4),
    ]
    reviews = _write(root, disputes, decisions, alignments)
    return HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)


def _render(session: HumanVerificationSession) -> str:
    return render_integrated_transcription(
        session,
        gpt=_output("gpt", "alpha one\nmodel line"),
        grok=_output("grok", "beta one\nother line"),
    )


def test_missing_required_decision_blocks_and_is_not_abstention(tmp_path: Path) -> None:
    session = _pair_fixture(tmp_path)
    assessment = assess_integration(session)
    assert assessment.permitted is False
    assert any("dsp_required" in item for item in assessment.blockers)
    required = assessment.fragment("dsp_required")
    assert required is not None
    assert required.role == "unreviewed_required"
    assert required.action == ""
    text = _render(session)
    assert "[alpha / beta] one" in text
    assert "model line" in text
    assert "other line" not in text.split("# הכרעות")[0]


def test_optional_human_override_replaces_automatic_reading(tmp_path: Path) -> None:
    session = _pair_fixture(tmp_path)
    session.submit(_submission(session, "dsp_optional", submission_id="opt-1"))
    session.submit(_submission(session, "dsp_required", submission_id="req-1"))
    assessment = assess_integration(session)
    optional = assessment.fragment("dsp_optional")
    assert optional is not None
    assert optional.role == "human_selected"
    assert optional.reading == "other line"
    assert optional.content_resolved is True
    assert optional.application == "applied"
    text = _render(session)
    assert "other line" in text
    assert "model line" not in text.split("---")[0]


def test_abstention_blocks_model_fallback(tmp_path: Path) -> None:
    session = _pair_fixture(tmp_path)
    session.submit(
        _submission(
            session,
            "dsp_optional",
            submission_id="abs-1",
            action="abstain",
            alternative_id=None,
        )
    )
    session.submit(_submission(session, "dsp_required"))
    assessment = assess_integration(session)
    item = assessment.fragment("dsp_optional")
    assert item is not None
    assert item.role == "reviewed_unresolved"
    assert item.blocks_model_fallback is True
    assert item.content_resolved is False
    assert item.application == "abstained"
    text = _render(session)
    assert "[model / other] line" in text


def test_intentional_empty_reading_is_kept(tmp_path: Path) -> None:
    session = _pair_fixture(tmp_path)
    session.submit(_submission(session, "dsp_required"))
    session.submit(
        _submission(
            session,
            "dsp_optional",
            submission_id="empty-1",
            action="supply_reading",
            alternative_id=None,
            empty_reading=True,
        )
    )
    item = assess_integration(session).fragment("dsp_optional")
    assert item is not None
    assert item.role == "intentional_empty"
    assert item.empty_reading is True
    assert item.reading == ""
    assert item.application == "applied"
    assert item.content_resolved is True
    text = _render(session)
    assert "קריאה ריקה מכוונת" in text
    assert "model line" not in text.split("---")[0]


def test_revision_keeps_history_and_uses_the_newer_reading(tmp_path: Path) -> None:
    session = _pair_fixture(tmp_path)
    session.submit(_submission(session, "dsp_required", alternative_id="candidate_x"))
    session.submit(_submission(session, "dsp_optional"))
    first = session.history("dsp_required")
    session.submit(
        _submission(
            session,
            "dsp_required",
            submission_id="req-2",
            alternative_id="candidate_y",
            revision_of=first[-1].sequence,
        )
    )
    assert [item.action for item in session.history("dsp_required")] == [
        "select_alternative",
        "select_alternative",
    ]
    effective = assess_integration(session).fragment("dsp_required")
    assert effective is not None
    assert effective.reading == "beta one"
    assert effective.sequence == 3
    text = _render(session)
    assert "beta one" in text
    assert "alpha one" not in text.split("---")[0]


def test_same_submission_does_not_append_again(tmp_path: Path) -> None:
    session = _pair_fixture(tmp_path)
    submission = _submission(session, "dsp_required")
    first = session.submit(submission)
    second = session.submit(submission)
    assert first.sequence == second.sequence
    assert len(session.ledger.read()) == 1


def test_stale_evidence_is_rejected(tmp_path: Path) -> None:
    session = _pair_fixture(tmp_path)
    with pytest.raises(Exception, match="incompatible evidence context"):
        session.submit(
            _submission(
                session,
                "dsp_required",
                expected_comparison_sha256=_digest(9),
            )
        )
    session.submit(_submission(session, "dsp_required"))
    path = human_ledger_path(session.reviews_dir, BATCH, DOCUMENT_ID)
    event = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    event["comparison_sha256"] = _digest(8)
    path.write_text(json.dumps(event) + "\n", encoding="utf-8")
    reopened = HumanVerificationSession.open(session.reviews_dir, BATCH, DOCUMENT_ID)
    assessment = assess_integration(reopened)
    assert assessment.permitted is False
    assert assessment.seal is None
    assert assessment.blockers


def test_complete_alternative_is_not_a_shortened_partial(tmp_path: Path) -> None:
    gpt_text = "red apple"
    grok_text = "blue apple"
    ref = EvidenceReference(kind="GROUP", evidence_id="grp_test", page_id="page_001")
    shared = dict(
        dispute_id="dsp_partial",
        gpt_decision="CANDIDATE_X",
        grok_decision="CANDIDATE_Y",
        gpt_evidence_ref=ref,
        grok_evidence_ref=ref,
        gpt_evidence_assessment="SUPPORTS_DECISION",
        grok_evidence_assessment="SUPPORTS_DECISION",
    )
    partial = [
        PartialAgreementSpan(
            role="UNRESOLVED",
            gpt_start=0,
            gpt_end=3,
            grok_start=0,
            grok_end=4,
            gpt_text="red",
            grok_text="blue",
            **shared,  # type: ignore[arg-type]
        ),
        PartialAgreementSpan(
            role="ADOPTED",
            gpt_start=3,
            gpt_end=9,
            grok_start=4,
            grok_end=10,
            gpt_text=" apple",
            grok_text=" apple",
            **shared,  # type: ignore[arg-type]
        ),
    ]
    dispute = _dispute("dsp_partial", gpt_text, grok_text, ["r-p"])
    reviews = _write(
        tmp_path,
        [dispute],
        [_decision("dsp_partial", gpt_text, grok_text, partial=partial)],
        [_alignment("aln_p", gpt_text, grok_text, ["r-p"], 1)],
    )
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    before = _render(session)
    assert "red" in before and "blue" in before
    assert before.split("---")[0].strip().endswith("apple]") or "[red / blue]" in before
    session.submit(_submission(session, "dsp_partial", alternative_id="candidate_y"))
    after = _render(session).split("---")[0]
    assert "blue apple" in after
    assert "[red / blue]" not in after


def test_repeated_token_is_not_replaced_globally(tmp_path: Path) -> None:
    session = _pair_fixture(tmp_path)
    session.submit(_submission(session, "dsp_required"))
    session.submit(_submission(session, "dsp_repeated", alternative_id="candidate_x"))
    item = assess_integration(session).fragment("dsp_repeated")
    assert item is not None
    assert item.placement == "unlinked"
    assert item.content_resolved is False
    assert item.application == "unplaced"
    text = _render(session)
    assert "[unplaced dsp_repeated human_selected: token]" in text
    assert text.count("token extra") == 2


def test_replacement_uses_only_the_matching_occurrence(tmp_path: Path) -> None:
    first = _dispute("dsp_one", "left side", "right side", ["r1"])
    second = _dispute("dsp_two", "same word", "other word", ["r2"])
    reviews = _write(
        tmp_path,
        [first, second],
        [
            _decision("dsp_one", "left side", "right side"),
            _decision("dsp_two", "same word", "other word"),
        ],
        [
            _alignment("aln_1", "left side", "right side", ["r1"], 1),
            _alignment("aln_2", "same word", "other word", ["r2"], 2),
        ],
    )
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    session.submit(_submission(session, "dsp_two", alternative_id="candidate_y"))
    session.submit(_submission(session, "dsp_one", alternative_id="candidate_x"))
    text = _render(session).split("---")[0]
    assert "left side" in text
    assert "other word" in text
    assert "right side" not in text
    assert "same word" not in text


def test_unchallenged_substantive_stays_visible(tmp_path: Path) -> None:
    challenged = _dispute("dsp_required", "alpha one", "beta one", ["r-a"])
    loose = _dispute("dsp_loose", "kept", "dropped", ["r-z"])
    reviews = _write(
        tmp_path,
        [challenged, loose],
        [_decision("dsp_required", "alpha one", "beta one")],
        [
            _alignment("aln_a", "alpha one", "beta one", ["r-a"], 1),
            _alignment("aln_z", "kept", "dropped", ["r-z"], 2),
        ],
    )
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    session.submit(_submission(session, "dsp_required"))
    assessment = assess_integration(session)
    loose_item = assessment.fragment("dsp_loose")
    assert loose_item is not None
    assert loose_item.role == "unreviewed_required"
    assert loose_item.blocks_closure is True
    assert loose_item.content_resolved is False
    assert "[kept / dropped]" in _render(session)


def test_recovery_validation_and_rendering(tmp_path: Path) -> None:
    session = _open_recovery(tmp_path)
    reviews = session.reviews_dir
    pending = assess_integration(session)
    assert pending.permitted is False
    assert any(HISTORICAL_ID in item or "rcv_" in item for item in pending.blockers)
    historical = pending.fragment(HISTORICAL_ID)
    assert historical is not None
    assert historical.content_resolved is False
    recovery_case = next(
        item
        for item in session.evidence.cases
        if item.presentation == "apparatus_recovery"
    )
    session.submit(
        _submit_recovery(
            session,
            recovery_case.dispute_id,
            submission_id="recovery-select",
            alternative_id="original_grok",
        )
    )
    assessment = assess_integration(session)
    recovery = next(
        item for item in assessment.fragments if item.source == "recovery_decision"
    )
    assert recovery.role == "recovery_addressed"
    assert recovery.reading == DIPLOMATIC_GROK
    assert recovery.content_resolved is True
    assert assessment.fragment(HISTORICAL_ID) is not None
    assert assessment.fragment(HISTORICAL_ID).content_resolved is True
    assert (
        assessment.permitted is False
    )  # the other required wording case is still open
    gpt = _first("gpt")
    grok = _first("grok")
    text = render_integrated_transcription(session, gpt=gpt, grok=grok)
    assert DIPLOMATIC_GROK in text.split("---")[0]
    assert f"[historical-dependency {HISTORICAL_ID}:" in text
    assert f"[unlocated {HISTORICAL_ID}:" not in text
    # The historical journal of the challenge is not rewritten.
    state = json.loads(
        (reviews / f"batch_{BATCH}" / "controller" / "state.json").read_text(
            encoding="utf-8"
        )
    )
    stored = next(
        item
        for item in state["documents"][0]["reconciled_decisions"]
        if item["dispute_id"] == HISTORICAL_ID
    )
    assert stored["decision"] == "UNRESOLVED"


def test_recovery_abstention_does_not_resolve_the_dependency(tmp_path: Path) -> None:
    session = _open_recovery(tmp_path)
    case = next(
        item
        for item in session.evidence.cases
        if item.presentation == "apparatus_recovery"
    )
    session.submit(
        HumanDecisionSubmission(
            submission_id="recovery-abstain",
            dispute_id=case.dispute_id,
            action="abstain",
            expected_comparison_sha256=case.comparison_sha256,
            expected_reconciliation_sha256=case.reconciliation_sha256,
            expected_source_bundle_sha256=case.source_bundle_sha256,
            expected_challenge_round_index=case.challenge_round_index,
            expected_challenge_contract=case.challenge_contract,
        )
    )
    assessment = assess_integration(session)
    recovery = next(
        item for item in assessment.fragments if item.subject_id == case.dispute_id
    )
    assert recovery.role == "recovery_unresolved"
    assert recovery.blocks_model_fallback is True
    historical = assessment.fragment(HISTORICAL_ID)
    assert historical is not None
    assert historical.content_resolved is False
    text = render_integrated_transcription(
        session, gpt=_first("gpt"), grok=_first("grok")
    )
    assert DIPLOMATIC_GPT in text or DIPLOMATIC_GROK in text
    assert "abstain" in historical.provenance or "unresolved" in historical.provenance


def test_historical_closure_without_integration_still_loads() -> None:
    payload = {
        "mode": "SELECTED_ROUNDS_COMPLETE",
        "reason": "operator closed the recorded round",
        "comparison_sha256": _digest(1),
        "round_count": 1,
        "unresolved": [],
    }
    record = ChallengeClosureRecord.model_validate(payload)
    assert record.human_integration is None
    dumped = json.loads(record.model_dump_json())
    assert "human_integration" not in dumped


@pytest.mark.closed_desktop_containment
def test_desktop_containment_guard_stays_closed() -> None:
    from transcription_review_agent.codex_desktop.execution_boundary import (
        containment_available,
    )

    assert containment_available() is False
    with pytest.raises(DesktopContainmentBlocked):
        require_desktop_dispatch_containment()


def _decide_all(controller, ids: list[str]) -> None:
    for provider in ("gpt", "grok"):
        _answer_and_accept(
            controller,
            provider,
            _publish(controller, provider, selected_dispute_ids=ids),
            ids,
            decision="UNRESOLVED",
        )


def _fill_required(controller) -> HumanVerificationSession:
    from test_review_workflow import BATCH_ID, DOCUMENT_ID

    session = HumanVerificationSession.open(
        controller.reviews_dir, BATCH_ID, DOCUMENT_ID
    )
    for case in session.evidence.cases:
        if not case.adjudicable or case.requirement != "required":
            continue
        session.submit(
            HumanDecisionSubmission(
                submission_id=f"sub-{case.dispute_id}",
                dispute_id=case.dispute_id,
                action="select_alternative",
                alternative_id=case.alternatives[0].alternative_id,
                expected_comparison_sha256=case.comparison_sha256,
                expected_reconciliation_sha256=case.reconciliation_sha256,
                expected_source_bundle_sha256=case.source_bundle_sha256,
                expected_challenge_round_index=case.challenge_round_index,
                expected_challenge_contract=case.challenge_contract,
            )
        )
    return session


def test_closure_refuses_missing_decisions_and_live_path_phrase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_review_workflow import BATCH_ID, DOCUMENT_ID

    controller, ids, _other = _setup(tmp_path)
    _decide_all(controller, ids)
    before = controller.status(BATCH_ID, DOCUMENT_ID).ledger_sequence
    with pytest.raises(ReviewPolicyError, match="human integration blocks closure"):
        controller.close_challenge(
            BATCH_ID,
            DOCUMENT_ID,
            mode="SELECTED_ROUNDS_COMPLETE",
            reason=REASON,
            integrate_human_decisions=True,
            authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
        )
    assert controller.status(BATCH_ID, DOCUMENT_ID).ledger_sequence == before
    assert controller.status(BATCH_ID, DOCUMENT_ID).challenge_closure is None
    monkeypatch.setattr(
        "transcription_review_agent.review.decision_integration.live_pilot_reviews",
        lambda _path: True,
    )
    with pytest.raises(ReviewPolicyError, match="live pilot"):
        controller.close_challenge(
            BATCH_ID,
            DOCUMENT_ID,
            mode="SELECTED_ROUNDS_COMPLETE",
            reason=REASON,
            integrate_human_decisions=True,
            authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
        )


def test_integrated_closure_and_finalization_are_idempotent_and_recover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_review_workflow import BATCH_ID, DOCUMENT_ID

    controller, ids, _other = _setup(tmp_path)
    _decide_all(controller, ids)
    session = _fill_required(controller)
    assessment = assess_integration(session)
    assert assessment.permitted is True
    status = controller.close_challenge(
        BATCH_ID,
        DOCUMENT_ID,
        mode="SELECTED_ROUNDS_COMPLETE",
        reason=REASON,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    )
    assert status.challenge_closure == "SELECTED_ROUNDS_COMPLETE"
    again = controller.close_challenge(
        BATCH_ID,
        DOCUMENT_ID,
        mode="SELECTED_ROUNDS_COMPLETE",
        reason=REASON,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    )
    assert again.ledger_sequence == status.ledger_sequence
    with pytest.raises(ReviewPolicyError, match="explicit authorization"):
        controller.finalize(BATCH_ID, DOCUMENT_ID, integrate_human_decisions=True)
    paths = controller.finalize(
        BATCH_ID,
        DOCUMENT_ID,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
    )
    repeated = controller.finalize(
        BATCH_ID,
        DOCUMENT_ID,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
    )
    assert paths == repeated
    report = json.loads(paths["review_report.json"].read_text(encoding="utf-8"))
    assert (
        report["human_integration"]["seal"]["schema_version"]
        == "human-integration-seal-v1"
    )
    assert report["production_writeback"] is False
    text = paths["proposed_transcription.txt"].read_text(encoding="utf-8")
    assert "# הכרעות אנושיות" in text
    assert controller.status(BATCH_ID, DOCUMENT_ID).finalized is True


def test_stale_closure_rejects_finalization(tmp_path: Path) -> None:
    from test_review_workflow import BATCH_ID, DOCUMENT_ID

    controller, ids, _other = _setup(tmp_path)
    _decide_all(controller, ids)
    session = _fill_required(controller)
    controller.close_challenge(
        BATCH_ID,
        DOCUMENT_ID,
        mode="SELECTED_ROUNDS_COMPLETE",
        reason=REASON,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    )
    case = next(item.case for item in session.cases() if item.case.adjudicable)
    current = session.effective_decisions()[case.dispute_id]
    before = human_ledger_path(
        controller.reviews_dir, BATCH_ID, DOCUMENT_ID
    ).read_bytes()
    with pytest.raises(Exception, match="review is closed"):
        session.submit(
            HumanDecisionSubmission(
                submission_id=f"rev-{case.dispute_id}",
                dispute_id=case.dispute_id,
                action="abstain",
                revision_of=current.sequence,
                expected_comparison_sha256=case.comparison_sha256,
                expected_reconciliation_sha256=case.reconciliation_sha256,
                expected_source_bundle_sha256=case.source_bundle_sha256,
                expected_challenge_round_index=case.challenge_round_index,
                expected_challenge_contract=case.challenge_contract,
            )
        )
    assert (
        human_ledger_path(controller.reviews_dir, BATCH_ID, DOCUMENT_ID).read_bytes()
        == before
    )
    # A journal changed outside the submission API still cannot be finalized
    # against the seal from closure.
    path = human_ledger_path(controller.reviews_dir, BATCH_ID, DOCUMENT_ID)
    lines = path.read_text(encoding="utf-8").splitlines()
    event = json.loads(lines[0])
    event["comparison_sha256"] = _digest(8)
    lines[0] = json.dumps(event, ensure_ascii=False)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ReviewPolicyError, match="stale"):
        controller.finalize(
            BATCH_ID,
            DOCUMENT_ID,
            integrate_human_decisions=True,
            authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
        )
    assert controller.status(BATCH_ID, DOCUMENT_ID).finalized is False


def test_interrupted_finalization_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_review_workflow import BATCH_ID, DOCUMENT_ID

    controller, ids, _other = _setup(tmp_path)
    _decide_all(controller, ids)
    _fill_required(controller)
    controller.close_challenge(
        BATCH_ID,
        DOCUMENT_ID,
        mode="SELECTED_ROUNDS_COMPLETE",
        reason=REASON,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    )
    real = ReviewStore.commit

    def commit(self: ReviewStore, entry: object):
        if getattr(entry, "event_type", "") == "review_finalized" and not getattr(
            commit, "used", False
        ):
            commit.used = True  # type: ignore[attr-defined]
            raise RuntimeError("interrupted before the ledger line")
        return real(self, entry)

    monkeypatch.setattr(ReviewStore, "commit", commit)
    with pytest.raises(RuntimeError, match="interrupted"):
        controller.finalize(
            BATCH_ID,
            DOCUMENT_ID,
            integrate_human_decisions=True,
            authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
        )
    assert controller.status(BATCH_ID, DOCUMENT_ID).finalized is False
    monkeypatch.undo()
    controller.finalize(
        BATCH_ID,
        DOCUMENT_ID,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
    )
    assert controller.status(BATCH_ID, DOCUMENT_ID).finalized is True


def test_state_hash_helper_is_stable() -> None:
    assert len(sha256_text("same")) == 64
    assert sha256_bytes(b"same")
