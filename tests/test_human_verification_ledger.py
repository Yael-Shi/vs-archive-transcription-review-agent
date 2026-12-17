"""Human verification ledger: decisions, replay, and review progress."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.review.adjudicate import (
    DisputeEvidenceScope,
    is_automatically_supported,
    reconcile_challenge,
)
from transcription_review_agent.review.formatting import render_aligned_span
from transcription_review_agent.review.human_verification import (
    HumanDecisionEvent,
    HumanDecisionSubmission,
    HumanVerificationError,
    HumanVerificationIntegrityError,
    HumanVerificationRejected,
    HumanVerificationSession,
    human_ledger_path,
    main,
)
from transcription_review_agent.review.models import (
    ChallengeDecision,
    ComparisonFile,
    Dispute,
    DisputeCategory,
    EvidenceReference,
    ReconciledDecision,
)
from transcription_review_agent.review.paths import controller_dir, document_root
from transcription_review_agent.review.runtime import (
    ChallengeRoundState,
    DocumentReviewState,
    PageAsset,
    ReviewBatchState,
)

BATCH = "batch-000001"
DOCUMENT_ID = 7
GPT = "ci-joints dans un Canard enchaîné à l'adresse"
GROK = "ci-jointes dans un canard enchaîné à l'adresse"
THIRD = "ci-joints dans un canard enchaîné à l'adresse"


def _digest(seed: int) -> str:
    return f"{seed:064x}"


def _dispute(
    dispute_id: str,
    gpt_text: str,
    grok_text: str,
    *,
    category: DisputeCategory = DisputeCategory.WORDING,
    substantive: bool = True,
) -> Dispute:
    return Dispute(
        dispute_id=dispute_id,
        category=category,
        page_id="page_001",
        gpt_text=gpt_text,
        grok_text=grok_text,
        substantive=substantive,
    )


def _decision(
    dispute_id: str,
    gpt_text: str,
    grok_text: str,
    *,
    result_class: str | None = "UNRESOLVED",
    decision: str = "UNRESOLVED",
    selected: str | None = None,
    gpt_third: str | None = None,
    grok_third: str | None = None,
    basis: str | None = "PROVIDER_DISAGREEMENT",
) -> ReconciledDecision:
    return ReconciledDecision(
        dispute_id=dispute_id,
        decision=decision,  # type: ignore[arg-type]
        agreed=result_class == "AUTOMATICALLY_SUPPORTED",
        result_class=result_class,  # type: ignore[arg-type]
        basis=basis,  # type: ignore[arg-type]
        selected_reading=selected,
        candidate_x_text=gpt_text,
        candidate_y_text=grok_text,
        gpt_third_reading=gpt_third,
        grok_third_reading=grok_third,
        gpt_decision="CANDIDATE_X",
        grok_decision="THIRD_READING" if grok_third is not None else "CANDIDATE_Y",
    )


def _write_review(
    root: Path,
    disputes: list[Dispute],
    decisions: list[ReconciledDecision],
    *,
    contract: str | None = "EVIDENCE_BOUND_V1",
    extra_rounds: int = 0,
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
        disputes=disputes,
        unresolved_text_page_ids=[],
    )
    payload = (comparison.model_dump_json() + "\n").encode("utf-8")
    comparison_path = (
        document_root(reviews, BATCH, DOCUMENT_ID) / "comparison" / "comparison.json"
    )
    comparison_path.parent.mkdir(parents=True)
    comparison_path.write_bytes(payload)
    rounds = [
        ChallengeRoundState(
            round_index=index,
            providers=[],
            reconciled=True,
            challenge_contract=contract,  # type: ignore[arg-type]
        )
        for index in range(1, 2 + extra_rounds)
    ]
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
        challenge_rounds=rounds,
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


def _pair() -> tuple[list[Dispute], list[ReconciledDecision]]:
    required = _dispute("dsp_required", "alpha", "beta")
    other = _dispute("dsp_other", "left", "right")
    optional = _dispute("dsp_optional", "model", "other-model")
    technical = _dispute("dsp_technical", "ב״ה", 'ב"ה')
    empty = _dispute("dsp_empty", "", "à")
    punctuation = _dispute(
        "dsp_punct",
        "mot.",
        "mot",
        category=DisputeCategory.PUNCTUATION,
        substantive=False,
    )
    unchallenged = _dispute("dsp_unchallenged", "kept", "dropped")
    twin = _dispute("dsp_twin", "alpha", "beta")
    disputes = [
        required,
        other,
        optional,
        technical,
        empty,
        punctuation,
        unchallenged,
        twin,
    ]
    decisions = [
        _decision(
            "dsp_required",
            "alpha",
            "beta",
            gpt_third="third-gpt",
            grok_third="third-grok",
        ),
        _decision("dsp_other", "left", "right"),
        _decision(
            "dsp_optional",
            "model",
            "other-model",
            result_class="AUTOMATICALLY_SUPPORTED",
            decision="CANDIDATE_X",
            selected="model",
            basis="DUAL_MODEL_VISUAL_SUPPORT",
        ),
        _decision("dsp_technical", "ב״ה", 'ב"ה'),
        _decision("dsp_empty", "", "à"),
        _decision("dsp_twin", "alpha", "beta"),
    ]
    return disputes, decisions


def _open(root: Path, clock=None) -> HumanVerificationSession:
    disputes, decisions = _pair()
    reviews = _write_review(root, disputes, decisions)
    return HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID, clock=clock)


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


def test_candidate_and_third_readings_keep_their_identities(tmp_path: Path) -> None:
    session = _open(tmp_path)
    alternatives = {
        item.alternative_id: item for item in session.alternatives("dsp_required")
    }
    assert alternatives["candidate_x"].text == "alpha"
    assert alternatives["candidate_x"].provenance.providers == ["gpt"]
    assert alternatives["candidate_y"].provenance.providers == ["grok"]
    assert alternatives["third:gpt"].text == "third-gpt"
    assert alternatives["third:grok"].text == "third-grok"
    selected = session.submit(
        _submission(session, "dsp_required", alternative_id="third:grok")
    )
    assert selected.action == "select_alternative"
    assert selected.alternative_id == "third:grok"
    assert selected.selected_text == "third-grok"
    assert selected.alternative_provenance is not None
    assert selected.alternative_provenance.providers == ["grok"]
    assert selected.decision_provenance == "explicit_human_decision"
    assert selected.publication_approved is False
    assert selected.learning_eligible is False
    assert selected.closes_challenge is False
    assert selected.finalizes_review is False


def test_identical_canonical_text_does_not_merge_alternative_ids(
    tmp_path: Path,
) -> None:
    session = _open(tmp_path)
    case = next(
        item for item in session.evidence.cases if item.dispute_id == "dsp_technical"
    )
    assert case.requirement == "technical_equivalence"
    assert case.canonical_reading == 'ב"ה'
    assert case.adjudicable is False
    quotes = _dispute("dsp_quotes", 'ב"ה', "ב״ה-mark")
    decision = _decision("dsp_quotes", 'ב"ה', "ב״ה-mark", grok_third="ב״ה")
    reviews = _write_review(tmp_path / "quotes", [quotes], [decision])
    quoted = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    by_id = {
        item.alternative_id: item.text for item in quoted.alternatives("dsp_quotes")
    }
    assert by_id["candidate_x"] == 'ב"ה'
    assert by_id["third:grok"] == "ב״ה"
    assert by_id["candidate_x"] != by_id["third:grok"]
    chosen = quoted.submit(
        _submission(
            quoted,
            "dsp_quotes",
            submission_id="pick-third",
            alternative_id="third:grok",
        )
    )
    assert chosen.alternative_id == "third:grok"
    assert chosen.selected_text == "ב״ה"


def test_independent_human_reading_preserves_exact_text(tmp_path: Path) -> None:
    session = _open(tmp_path)
    entered = "  ב״ה  "
    event = session.submit(
        _submission(
            session,
            "dsp_required",
            submission_id="human-text",
            action="supply_reading",
            alternative_id=None,
            human_text=entered,
        )
    )
    assert event.human_text == entered
    assert event.canonical_human_text == '  ב"ה  '
    assert event.selected_text is None
    assert event.alternative_id is None
    with pytest.raises(ValidationError):
        _submission(
            session,
            "dsp_required",
            submission_id="missing-text",
            action="supply_reading",
            alternative_id=None,
            human_text="",
            revision_of=1,
        )
    assert len(session.history("dsp_required")) == 1


def test_empty_candidate_empty_human_reading_and_abstention_differ(
    tmp_path: Path,
) -> None:
    session = _open(tmp_path)
    empty = {item.alternative_id: item for item in session.alternatives("dsp_empty")}
    assert empty["candidate_x"].text == ""
    assert empty["candidate_y"].text == "à"
    selected = session.submit(
        _submission(
            session,
            "dsp_empty",
            submission_id="pick-empty",
            alternative_id="candidate_x",
        )
    )
    assert selected.selected_text == ""
    assert selected.empty_reading is False
    assert selected.action == "select_alternative"
    supplied = session.submit(
        _submission(
            session,
            "dsp_other",
            submission_id="deliberate-empty",
            action="supply_reading",
            alternative_id=None,
            empty_reading=True,
        )
    )
    assert supplied.human_text == ""
    assert supplied.empty_reading is True
    assert supplied.selected_text is None
    abstained = session.submit(
        _submission(
            session,
            "dsp_required",
            submission_id="abstain-required",
            action="abstain",
            alternative_id=None,
        )
    )
    assert abstained.action == "abstain"
    assert abstained.selected_text is None
    assert abstained.human_text is None
    assert abstained.empty_reading is False
    effective = session.effective_decisions()
    assert effective["dsp_empty"].review_state == "reading_selected"
    assert effective["dsp_empty"].selected_text == ""
    assert effective["dsp_other"].review_state == "reading_supplied"
    assert effective["dsp_other"].empty_reading is True
    assert effective["dsp_required"].review_state == "reviewed_unresolved"
    assert effective["dsp_required"].blocks_model_fallback is True
    assert "dsp_twin" not in effective


def test_unknown_ids_and_incompatible_context_do_not_append(tmp_path: Path) -> None:
    session = _open(tmp_path)
    ledger = human_ledger_path(session.reviews_dir, BATCH, DOCUMENT_ID)
    before = ledger.read_bytes() if ledger.exists() else b""
    with pytest.raises(HumanVerificationRejected, match="unknown dispute"):
        session.submit(
            _submission(session, "dsp_required").model_copy(
                update={"dispute_id": "dsp_missing"}
            )
        )
    with pytest.raises(HumanVerificationRejected, match="unknown alternative"):
        session.submit(
            _submission(session, "dsp_required", alternative_id="third:missing")
        )
    with pytest.raises(
        HumanVerificationRejected, match="incompatible evidence context"
    ):
        session.submit(
            _submission(session, "dsp_required").model_copy(
                update={"expected_comparison_sha256": _digest(99)}
            )
        )
    with pytest.raises(HumanVerificationRejected, match="unknown dispute"):
        session.submit(
            _submission(session, "dsp_required").model_copy(
                update={"dispute_id": "dsp_punct"}
            )
        )
    after = ledger.read_bytes() if ledger.exists() else b""
    assert after == before


def test_partial_progress_resumes_and_revisions_replace_the_effective_reading(
    tmp_path: Path,
) -> None:
    moments = [
        datetime(2026, 12, 2, 8, 0, tzinfo=timezone.utc) + timedelta(minutes=index)
        for index in range(6)
    ]

    def clock() -> datetime:
        return moments.pop(0)

    session = _open(tmp_path, clock)
    state_path = controller_dir(session.reviews_dir, BATCH) / "state.json"
    comparison_path = (
        document_root(session.reviews_dir, BATCH, DOCUMENT_ID)
        / "comparison"
        / "comparison.json"
    )
    state_before = state_path.read_bytes()
    comparison_before = comparison_path.read_bytes()
    first = session.submit(
        _submission(session, "dsp_required", alternative_id="candidate_x")
    )
    abstained = session.submit(
        _submission(
            session,
            "dsp_other",
            submission_id="abstain-other",
            action="abstain",
            alternative_id=None,
        )
    )
    assert first.sequence == 1
    assert abstained.sequence == 2
    resumed = HumanVerificationSession.open(session.reviews_dir, BATCH, DOCUMENT_ID)
    effective = resumed.effective_decisions()
    assert effective["dsp_required"].selected_text == "alpha"
    assert effective["dsp_required"].alternative_provenance is not None
    assert effective["dsp_required"].alternative_provenance.providers == ["gpt"]
    assert effective["dsp_other"].review_state == "reviewed_unresolved"
    assert resumed.cases()[0].review_state == "reading_selected"
    states = {item.case.dispute_id: item.review_state for item in resumed.cases()}
    assert states["dsp_twin"] == "not_reviewed"
    assert states["dsp_technical"] == "not_reviewed"
    revised = resumed.submit(
        _submission(
            resumed,
            "dsp_required",
            submission_id="revise-to-abstain",
            action="abstain",
            alternative_id=None,
            revision_of=1,
        )
    )
    assert revised.sequence == 3
    assert revised.revision_of == 1
    history = resumed.history("dsp_required")
    assert [item.action for item in history] == ["select_alternative", "abstain"]
    assert history[0].selected_text == "alpha"
    current = resumed.effective_decisions()["dsp_required"]
    assert current.review_state == "reviewed_unresolved"
    assert current.selected_text is None
    assert current.sequence == 3
    restored = resumed.submit(
        _submission(
            resumed,
            "dsp_required",
            submission_id="revise-to-y",
            action="select_alternative",
            alternative_id="candidate_y",
            revision_of=3,
        )
    )
    assert restored.selected_text == "beta"
    assert (
        resumed.effective_decisions()["dsp_required"].review_state == "reading_selected"
    )
    assert state_path.read_bytes() == state_before
    assert comparison_path.read_bytes() == comparison_before
    assert not (controller_dir(session.reviews_dir, BATCH) / "ledger.jsonl").exists()


def test_retry_does_not_append_and_a_rejected_revision_leaves_history(
    tmp_path: Path,
) -> None:
    session = _open(tmp_path)
    submission = _submission(session, "dsp_required", alternative_id="candidate_x")
    first = session.submit(submission)
    ledger = human_ledger_path(session.reviews_dir, BATCH, DOCUMENT_ID)
    recorded = ledger.read_bytes()
    replayed = session.submit(submission)
    assert replayed == first
    assert ledger.read_bytes() == recorded
    with pytest.raises(HumanVerificationRejected, match="different decision"):
        session.submit(
            _submission(
                session,
                "dsp_required",
                action="abstain",
                alternative_id=None,
                revision_of=1,
            )
        )
    with pytest.raises(HumanVerificationRejected, match="does not follow"):
        session.submit(
            _submission(
                session,
                "dsp_required",
                submission_id="skipped-revision",
                action="abstain",
                alternative_id=None,
                revision_of=None,
            )
        )
    assert ledger.read_bytes() == recorded
    assert len(session.history("dsp_required")) == 1


def test_corrupt_truncated_and_reordered_history_fail_closed(tmp_path: Path) -> None:
    session = _open(tmp_path)
    event = session.submit(_submission(session, "dsp_required"))
    ledger = human_ledger_path(session.reviews_dir, BATCH, DOCUMENT_ID)
    intact = ledger.read_bytes()
    ledger.write_bytes(intact + b'{"truncated"')
    with pytest.raises(HumanVerificationIntegrityError, match="not applied"):
        session.effective_decisions()
    with pytest.raises(HumanVerificationIntegrityError, match="not applied"):
        session.progress()
    ledger.write_bytes(intact)
    duplicate = event.model_copy(update={"sequence": 2, "revision_of": 1})
    _append_line(ledger, duplicate)
    with pytest.raises(HumanVerificationIntegrityError, match="duplicate submission"):
        HumanVerificationSession.open(session.reviews_dir, BATCH, DOCUMENT_ID).history(
            "dsp_required"
        )
    ledger.write_bytes(intact)
    broken = event.model_copy(
        update={"sequence": 2, "submission_id": "second", "revision_of": None}
    )
    _append_line(ledger, broken)
    with pytest.raises(HumanVerificationIntegrityError, match="not continuous"):
        session.effective_decisions()
    ledger.write_bytes(intact)
    gap = event.model_copy(
        update={"sequence": 2, "submission_id": "gap", "revision_of": 9}
    )
    _append_line(ledger, gap)
    with pytest.raises(HumanVerificationIntegrityError, match="not applied"):
        session.history("dsp_required")
    assert ledger.read_bytes().startswith(intact)


def test_required_progress_ignores_optional_cases_and_abstention(
    tmp_path: Path,
) -> None:
    session = _open(tmp_path)
    initial = session.progress()
    assert initial.required_count == 5
    assert initial.optional_count == 1
    assert initial.technical_equivalence_count == 1
    assert initial.required_unreviewed == 5
    assert initial.required_inspection_complete is False
    unchallenged = next(
        item for item in session.cases() if item.case.dispute_id == "dsp_unchallenged"
    )
    assert unchallenged.case.requirement == "required"
    assert unchallenged.case.challenge_evidence_status == "incomplete"
    assert unchallenged.case.reconciliation_sha256 is None
    assert unchallenged.case.historical_decision is None
    assert "dsp_punct" not in {item.case.dispute_id for item in session.cases()}
    technical = next(
        item for item in session.cases() if item.case.dispute_id == "dsp_technical"
    )
    assert technical.review_state == "not_reviewed"
    assert is_automatically_supported(
        next(item for item in _pair()[1] if item.dispute_id == "dsp_optional")
    )
    session.submit(_submission(session, "dsp_required", alternative_id="candidate_x"))
    session.submit(
        _submission(
            session,
            "dsp_other",
            submission_id="abs-other",
            action="abstain",
            alternative_id=None,
        )
    )
    session.submit(_submission(session, "dsp_empty", alternative_id="candidate_y"))
    session.submit(
        _submission(
            session, "dsp_twin", submission_id="twin", alternative_id="candidate_x"
        )
    )
    session.submit(
        _submission(
            session,
            "dsp_unchallenged",
            submission_id="abs-unchallenged",
            action="abstain",
            alternative_id=None,
        )
    )
    progress = session.progress()
    assert progress.required_reviewed == 5
    assert progress.required_unreviewed == 0
    assert progress.required_abstentions == 2
    assert progress.required_with_reading == 3
    assert progress.abstention_count == 2
    assert progress.optional_unreviewed == 1
    assert progress.optional_with_decision == 0
    assert progress.required_inspection_complete is True
    optional = next(
        item for item in session.cases() if item.case.dispute_id == "dsp_optional"
    )
    assert optional.case.historical_result_class == "AUTOMATICALLY_SUPPORTED"
    assert optional.review_state == "not_reviewed"
    assert optional.case.model_selected_alternative_ids == ["candidate_x"]
    with pytest.raises(HumanVerificationRejected, match="technical equivalence"):
        session.submit(
            _submission(session, "dsp_technical", submission_id="no-technical")
        )
    assert session.history("dsp_technical") == []


def test_optional_override_and_abstention_keep_the_model_record(tmp_path: Path) -> None:
    session = _open(tmp_path)
    session.submit(
        _submission(
            session,
            "dsp_optional",
            submission_id="override",
            alternative_id="candidate_y",
        )
    )
    overridden = session.effective_decisions()["dsp_optional"]
    assert overridden.review_state == "reading_selected"
    assert overridden.selected_text == "other-model"
    assert overridden.historical_result_class == "AUTOMATICALLY_SUPPORTED"
    assert overridden.historical_selected_reading == "model"
    assert overridden.blocks_model_fallback is False
    session.submit(
        _submission(
            session,
            "dsp_optional",
            submission_id="override-abstain",
            action="abstain",
            alternative_id=None,
            revision_of=1,
        )
    )
    abstained = session.effective_decisions()["dsp_optional"]
    assert abstained.review_state == "reviewed_unresolved"
    assert abstained.selected_text is None
    assert abstained.blocks_model_fallback is True
    assert abstained.historical_selected_reading == "model"
    progress = session.progress()
    assert progress.required_unreviewed == 5
    assert progress.optional_with_decision == 1
    assert progress.optional_abstentions == 1
    assert progress.required_inspection_complete is False


def test_same_text_on_two_disputes_stays_independent(tmp_path: Path) -> None:
    session = _open(tmp_path)
    session.submit(_submission(session, "dsp_required", alternative_id="candidate_y"))
    twin = next(item for item in session.cases() if item.case.dispute_id == "dsp_twin")
    assert twin.case.gpt_text == "alpha"
    assert twin.review_state == "not_reviewed"
    assert "dsp_twin" not in session.effective_decisions()


def test_preview_omission_remains_selectable(tmp_path: Path) -> None:
    dispute = _dispute("dsp_canard", GPT, GROK)
    reference = EvidenceReference(
        kind="GROUP", evidence_id="group-1", page_id="page_001"
    )
    scope = DisputeEvidenceScope(
        dispute_id=dispute.dispute_id,
        page_id="page_001",
        allowed=frozenset({("GROUP", "group-1")}),
    )
    decision = reconcile_challenge(
        dispute,
        ChallengeDecision(
            dispute_id=dispute.dispute_id,
            decision="CANDIDATE_X",
            visual_evidence="left",
            evidence_ref=reference,
            evidence_assessment="SUPPORTS_DECISION",
        ),
        ChallengeDecision(
            dispute_id=dispute.dispute_id,
            decision="THIRD_READING",
            third_reading=THIRD,
            visual_evidence="right",
            evidence_ref=reference,
            evidence_assessment="SUPPORTS_DECISION",
        ),
        scope,
    )
    assert decision.result_class == "UNRESOLVED"
    assert decision.partial_agreements
    preview = render_aligned_span(GPT, GROK, [dispute], {dispute.dispute_id: decision})
    assert "ci-jointes" not in preview
    reviews = _write_review(
        tmp_path, [dispute], [decision], contract="EVIDENCE_BOUND_V2"
    )
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    case = session.cases()[0].case
    assert case.challenge_contract == "EVIDENCE_BOUND_V2"
    assert case.historical_result_class == "UNRESOLVED"
    texts = {item.alternative_id: item.text for item in case.alternatives}
    assert texts["candidate_x"] == GPT
    assert texts["candidate_y"] == GROK
    assert texts["third:grok"] == THIRD
    assert case.complete_readings["grok_text"] == GROK
    chosen = session.submit(
        _submission(session, "dsp_canard", alternative_id="candidate_y")
    )
    assert chosen.selected_text == GROK
    assert chosen.alternative_provenance is not None
    assert "comparison.grok_text" in chosen.alternative_provenance.sources


def test_legacy_and_v1_records_remain_classifiable(tmp_path: Path) -> None:
    legacy_dispute = _dispute("dsp_legacy", "ancien", "ancien-autre")
    legacy = ReconciledDecision(
        dispute_id="dsp_legacy",
        decision="CANDIDATE_X",
        agreed=True,
        candidate_x_text="ancien",
        candidate_y_text="ancien-autre",
    )
    assert legacy.result_class is None
    assert is_automatically_supported(legacy) is False
    reviews = _write_review(tmp_path, [legacy_dispute], [legacy], contract=None)
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    case = session.cases()[0].case
    assert case.requirement == "required"
    assert case.challenge_contract is None
    assert case.historical_result_class is None
    event = session.submit(
        _submission(session, "dsp_legacy", alternative_id="candidate_y")
    )
    assert event.challenge_contract is None
    assert session.effective_decisions()["dsp_legacy"].historical_result_class is None


def test_a_later_reconciled_round_is_not_silently_accepted(tmp_path: Path) -> None:
    session = _open(tmp_path)
    event = session.submit(_submission(session, "dsp_required"))
    state_path = controller_dir(session.reviews_dir, BATCH) / "state.json"
    state = ReviewBatchState.model_validate_json(state_path.read_text(encoding="utf-8"))
    document = state.documents[0]
    added = ChallengeRoundState(
        round_index=2,
        providers=[],
        reconciled=True,
        challenge_contract="EVIDENCE_BOUND_V2",
    )
    updated = state.model_copy(
        update={
            "documents": [
                document.model_copy(
                    update={"challenge_rounds": [*document.challenge_rounds, added]}
                )
            ]
        }
    )
    state_path.write_text(updated.model_dump_json(indent=2) + "\n", encoding="utf-8")
    reopened = HumanVerificationSession.open(session.reviews_dir, BATCH, DOCUMENT_ID)
    with pytest.raises(HumanVerificationIntegrityError, match="not applied"):
        reopened.effective_decisions()
    assert reopened.history("dsp_required") == [event]
    with pytest.raises(HumanVerificationIntegrityError, match="refusing to append"):
        reopened.submit(
            _submission(
                reopened,
                "dsp_other",
                submission_id="after-round",
                expected_challenge_round_index=2,
                expected_challenge_contract="EVIDENCE_BOUND_V2",
            )
        )


def test_changed_reconciliation_is_not_migrated(tmp_path: Path) -> None:
    session = _open(tmp_path)
    event = session.submit(_submission(session, "dsp_required"))
    state_path = controller_dir(session.reviews_dir, BATCH) / "state.json"
    state = ReviewBatchState.model_validate_json(state_path.read_text(encoding="utf-8"))
    document = state.documents[0]
    changed = [
        item.model_copy(update={"basis": "INSUFFICIENT_EVIDENCE"})
        if item.dispute_id == "dsp_required"
        else item
        for item in document.reconciled_decisions
    ]
    updated = state.model_copy(
        update={
            "documents": [document.model_copy(update={"reconciled_decisions": changed})]
        }
    )
    state_path.write_text(updated.model_dump_json(indent=2) + "\n", encoding="utf-8")
    reopened = HumanVerificationSession.open(session.reviews_dir, BATCH, DOCUMENT_ID)
    with pytest.raises(HumanVerificationIntegrityError, match="reconciliation"):
        reopened.progress()
    assert reopened.history("dsp_required")[0].selected_text == event.selected_text


def test_opening_a_case_does_not_create_a_decision(tmp_path: Path) -> None:
    reviews = _write_review(tmp_path, *_pair())
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    assert session.alternatives("dsp_required")
    assert session.history("dsp_required") == []
    assert session.progress().required_reviewed == 0
    assert not human_ledger_path(reviews, BATCH, DOCUMENT_ID).exists()


def test_storage_error_and_cli_resume(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    ledger_parent = blocked / "human_verification"
    with pytest.raises(HumanVerificationError, match="could not be opened"):
        from transcription_review_agent.review.human_verification import (
            HumanDecisionLedger,
        )

        HumanDecisionLedger(
            ledger_parent / "decisions.jsonl",
            batch_id=BATCH,
            document_id=DOCUMENT_ID,
        ).commit(lambda _events: pytest.fail("must not build an event"))
    reviews = _write_review(tmp_path / "cli", *_pair())
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    submission = _submission(
        session, "dsp_other", action="abstain", alternative_id=None
    )
    path = tmp_path / "submission.json"
    path.write_text(submission.model_dump_json(), encoding="utf-8")
    assert (
        main(
            [
                "--reviews-dir",
                str(reviews),
                "--batch-id",
                BATCH,
                "--document-id",
                str(DOCUMENT_ID),
                "submit",
                "--submission",
                str(path),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "--reviews-dir",
                str(reviews),
                "--batch-id",
                BATCH,
                "--document-id",
                str(DOCUMENT_ID),
                "progress",
            ]
        )
        == 0
    )
    progress = json.loads(capsys.readouterr().out)
    assert progress["required_reviewed"] == 1
    assert progress["required_abstentions"] == 1
    assert progress["required_inspection_complete"] is False
    with pytest.raises(SystemExit) as caught:
        main(["--reviews-dir", str(reviews)])
    assert caught.value.code == 2


def _append_line(path: Path, event: HumanDecisionEvent) -> None:
    line = json.dumps(
        event.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    )
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
