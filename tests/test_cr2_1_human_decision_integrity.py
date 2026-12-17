"""CR2.1 regressions for closure, conflicting decisions, and source uncertainty.

Synthetic fixtures only. No provider calls and no pilot documents.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_decision_integration import (
    _alignment,
    _decision,
    _dispute,
    _output,
    _submission,
    _write,
)
from test_document_run import (
    _advance,
    _challenge_file,
    _controller as _run_controller,
    _queue_document,
    _write_first_pass,
)
from test_historical_apparatus_recovery import _open as _open_recovery
from test_review_challenge_closure import REASON
from test_review_challenge_selection import (
    _answer_and_accept,
    _document,
    _ledger_lines,
    _publish,
    _setup,
)
from test_review_workflow import BATCH_ID, DOCUMENT_ID
from transcription_review_agent.bundling.hashing import sha256_text
from transcription_review_agent.codex_desktop.execution_boundary import (
    resume_supervised_run,
    write_emergency_stop,
)
from transcription_review_agent.review.decision_integration import (
    HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
    _commit_applications,
    _state_sha256,
    assess_integration,
    finalization_quality,
    legacy_closure_forbidden,
    render_integrated_transcription,
)
from transcription_review_agent.review.errors import ReviewPolicyError
from transcription_review_agent.review.human_verification import (
    HumanDecisionSubmission,
    HumanVerificationSession,
    human_ledger_path,
    review_requirement,
)
from transcription_review_agent.review.formatting import format_unresolved_alternatives
from transcription_review_agent.review.models import (
    ChallengeClosureRecord,
    ComparisonFile,
    CoverageReport,
    DisputeCategory,
    EvidenceReference,
    IntegratedFragmentRecord,
    PartialAgreementSpan,
    QualityLabel,
    UnreadableSpan,
)
from transcription_review_agent.review.paths import controller_dir, document_root


def _events(controller, event_type: str) -> list[dict]:
    return [
        item for item in _ledger_lines(controller) if item["event_type"] == event_type
    ]


def _session(controller) -> HumanVerificationSession:
    return HumanVerificationSession.open(controller.reviews_dir, BATCH_ID, DOCUMENT_ID)


def _render(session: HumanVerificationSession, left: str, right: str) -> str:
    return render_integrated_transcription(
        session, gpt=_output("gpt", left), grok=_output("grok", right)
    ).split("---")[0]


def _shared_pair(root: Path):
    first = _dispute("dsp_one", "alpha one", "beta one", ["r-a"])
    second = _dispute("dsp_two", "alpha one", "beta one", ["r-a"])
    reviews = _write(
        root,
        [first, second],
        [
            _decision("dsp_one", "alpha one", "beta one"),
            _decision("dsp_two", "alpha one", "beta one"),
        ],
        [_alignment("aln_shared", "alpha one", "beta one", ["r-a"], 1)],
    )
    return HumanVerificationSession.open(reviews, "batch-000001", 7)


def test_legacy_close_refuses_required_cases_before_any_journal(tmp_path: Path) -> None:
    controller, ids, _other = _setup(tmp_path)
    session = _session(controller)
    substantive = [case for case in session.evidence.cases if case.dispute_id in ids]
    assert substantive
    assert all(case.requirement == "required" for case in substantive)
    assert all(case.challenge_evidence_status == "unavailable" for case in substantive)
    assert not human_ledger_path(
        controller.reviews_dir, BATCH_ID, DOCUMENT_ID
    ).is_file()
    document = _document(controller)
    assert legacy_closure_forbidden(
        controller.reviews_dir, BATCH_ID, DOCUMENT_ID, document
    )
    before = controller.status(BATCH_ID, DOCUMENT_ID).ledger_sequence
    with pytest.raises(ReviewPolicyError, match="cannot bypass required human review"):
        controller.close_challenge(
            BATCH_ID, DOCUMENT_ID, mode="NO_CHALLENGE_REQUESTED", reason=REASON
        )
    with pytest.raises(ReviewPolicyError, match="explicitly closed"):
        controller.finalize(BATCH_ID, DOCUMENT_ID)
    provisional = controller.finalize(BATCH_ID, DOCUMENT_ID, provisional=True)
    report = json.loads(provisional["review_report.json"].read_text(encoding="utf-8"))
    assert report["review_completion"] == "interim_provisional"
    status = controller.status(BATCH_ID, DOCUMENT_ID)
    assert status.ledger_sequence == before + 1
    assert status.challenge_closure is None
    assert status.finalized is False
    final = document_root(controller.reviews_dir, BATCH_ID, DOCUMENT_ID) / "final"
    assert not (final / "proposed_transcription.txt").exists()
    assert (final / "versions").exists()
    assert _events(controller, "challenge_closed") == []
    assert _events(controller, "review_finalized") == []

    chosen = ids[:2]
    _publish(controller, "gpt", selected_dispute_ids=chosen)
    _publish(controller, "grok", selected_dispute_ids=chosen)
    opened = _session(controller)
    by_id = {case.dispute_id: case for case in opened.evidence.cases}
    assert all(
        by_id[item].challenge_evidence_status == "not_selected" for item in ids[2:]
    )
    assert all(by_id[item].requirement == "required" for item in ids)
    assert all(
        item.blocks_closure
        for item in assess_integration(opened).fragments
        if item.subject_id in ids
    )
    sequence = controller.status(BATCH_ID, DOCUMENT_ID).ledger_sequence
    with pytest.raises(ReviewPolicyError):
        controller.close_challenge(
            BATCH_ID,
            DOCUMENT_ID,
            mode="SELECTED_ROUNDS_COMPLETE",
            reason=REASON,
        )
    assert controller.status(BATCH_ID, DOCUMENT_ID).ledger_sequence == sequence
    assert controller.status(BATCH_ID, DOCUMENT_ID).challenge_closure is None


def test_review_requirement_keeps_partial_failed_and_automatic_cases() -> None:
    dispute = _dispute("dsp_word", "red apple", "blue apple", ["r-a"])
    assert review_requirement(dispute, None) == "required"
    unresolved = _decision("dsp_word", "red apple", "blue apple")
    assert review_requirement(dispute, unresolved) == "required"
    ref = EvidenceReference(kind="GROUP", evidence_id="grp_test", page_id="page_001")
    evidence = dict(
        dispute_id="dsp_word",
        gpt_decision="CANDIDATE_X",
        grok_decision="CANDIDATE_Y",
        gpt_evidence_ref=ref,
        grok_evidence_ref=ref,
        gpt_evidence_assessment="SUPPORTS_DECISION",
        grok_evidence_assessment="SUPPORTS_DECISION",
    )
    partial = _decision(
        "dsp_word",
        "red apple",
        "blue apple",
        partial=[
            PartialAgreementSpan(
                role="UNRESOLVED",
                gpt_start=0,
                gpt_end=3,
                grok_start=0,
                grok_end=4,
                gpt_text="red",
                grok_text="blue",
                **evidence,  # type: ignore[arg-type]
            ),
            PartialAgreementSpan(
                role="ADOPTED",
                gpt_start=3,
                gpt_end=9,
                grok_start=4,
                grok_end=10,
                gpt_text=" apple",
                grok_text=" apple",
                **evidence,  # type: ignore[arg-type]
            ),
        ],
    )
    assert partial.partial_agreements
    assert review_requirement(dispute, partial) == "required"
    automatic = _decision(
        "dsp_word",
        "red apple",
        "blue apple",
        result_class="AUTOMATICALLY_SUPPORTED",
        decision="CANDIDATE_X",
        selected="alpha one",
    )
    assert review_requirement(dispute, automatic) == "optional"


def test_automatic_agreement_is_not_blocked_and_historical_closure_stays_readable(
    tmp_path: Path,
) -> None:
    controller, ids, _other = _setup(tmp_path)
    for provider in ("gpt", "grok"):
        _answer_and_accept(
            controller,
            provider,
            _publish(controller, provider, selected_dispute_ids=ids),
            ids,
            decision="CANDIDATE_X",
        )
    session = _session(controller)
    substantive = [case for case in session.evidence.cases if case.dispute_id in ids]
    assert all(case.requirement == "optional" for case in substantive)
    assert all(case.challenge_evidence_status == "reconciled" for case in substantive)
    document = _document(controller)
    assert not legacy_closure_forbidden(
        controller.reviews_dir, BATCH_ID, DOCUMENT_ID, document
    )
    status = controller.close_challenge(
        BATCH_ID, DOCUMENT_ID, mode="SELECTED_ROUNDS_COMPLETE", reason=REASON
    )
    assert status.challenge_closure == "SELECTED_ROUNDS_COMPLETE"
    assert status.finalized is False
    stored = _document(controller).challenge_closure
    assert stored is not None and stored.human_integration is None
    assert "human_integration" not in stored.model_dump()
    historical = document.model_copy(
        update={
            "challenge_closure": ChallengeClosureRecord(
                mode="NO_CHALLENGE_REQUESTED",
                reason=REASON,
                comparison_sha256=document.comparison_sha256 or "0" * 64,
                round_count=0,
            )
        }
    )
    assert not legacy_closure_forbidden(
        controller.reviews_dir, BATCH_ID, DOCUMENT_ID, historical
    )
    single = document.model_copy(
        update={"comparison_sha256": None, "challenge_closure": None}
    )
    assert not legacy_closure_forbidden(
        tmp_path / "unused-reviews", BATCH_ID, DOCUMENT_ID, single
    )


def test_closure_does_not_authorize_finalization(tmp_path: Path) -> None:
    controller = _run_controller(tmp_path)
    raw = _write_first_pass(tmp_path, controller)
    waiting = _advance(tmp_path, controller)
    assert waiting.stopped_at == "waiting_for_challenge"
    assert waiting.finalized is False
    assert controller.status(BATCH_ID, DOCUMENT_ID).challenge_closure is None
    document = _queue_document(tmp_path)
    challenge_root = document.parent / f"document_{DOCUMENT_ID}_challenge_round_01"
    (challenge_root / "gpt" / "output" / "challenge_gpt.json").write_bytes(
        _challenge_file(challenge_root / "gpt", "CANDIDATE_X")
    )
    (challenge_root / "grok" / "output" / "challenge_grok.json").write_bytes(
        _challenge_file(challenge_root / "grok", "CANDIDATE_Y")
    )
    collected = _advance(tmp_path, controller)
    assert collected.stopped_at == "waiting_for_human"
    assert collected.finalized is False
    assert collected.challenge_reconciled is True
    assert controller.status(BATCH_ID, DOCUMENT_ID).challenge_closure is None
    for provider, payload in raw.items():
        assert (
            document / provider / "output" / f"transcription_{provider}.json"
        ).read_bytes() == payload

    run_dir = tmp_path / "supervised-run"
    write_emergency_stop(run_dir, "operator stop")
    resume_supervised_run(run_dir, "cr2-1", confirm=True)
    stopped = _advance(tmp_path, controller)
    assert stopped.finalized is False
    assert controller.status(BATCH_ID, DOCUMENT_ID).challenge_closure is None

    session = _session(controller)
    required = [
        case
        for case in session.evidence.cases
        if case.requirement == "required" and case.adjudicable
    ]
    assert required
    one = required[0]
    session.submit(
        HumanDecisionSubmission(
            submission_id=f"save-{one.dispute_id}",
            dispute_id=one.dispute_id,
            action="abstain",
            expected_comparison_sha256=one.comparison_sha256,
            expected_reconciliation_sha256=one.reconciliation_sha256,
            expected_source_bundle_sha256=one.source_bundle_sha256,
            expected_challenge_round_index=one.challenge_round_index,
            expected_challenge_contract=one.challenge_contract,
        )
    )
    assert controller.status(BATCH_ID, DOCUMENT_ID).challenge_closure is None
    assert controller.status(BATCH_ID, DOCUMENT_ID).finalized is False
    for case in required[1:]:
        session.submit(
            HumanDecisionSubmission(
                submission_id=f"save-{case.dispute_id}",
                dispute_id=case.dispute_id,
                action="abstain",
                expected_comparison_sha256=case.comparison_sha256,
                expected_reconciliation_sha256=case.reconciliation_sha256,
                expected_source_bundle_sha256=case.source_bundle_sha256,
                expected_challenge_round_index=case.challenge_round_index,
                expected_challenge_contract=case.challenge_contract,
            )
        )

    reason = "Fixture challenge round is complete. This records no human approval."
    closed = _advance(
        tmp_path,
        controller,
        closure_mode="SELECTED_ROUNDS_COMPLETE",
        closure_reason=reason,
    )
    assert closed.finalized is False
    assert controller.status(BATCH_ID, DOCUMENT_ID).challenge_closure == (
        "SELECTED_ROUNDS_COMPLETE"
    )
    ledger = controller_dir(controller.reviews_dir, BATCH_ID) / "ledger.jsonl"
    events = [
        json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()
    ]
    assert sum(item["event_type"] == "challenge_closed" for item in events) == 1
    assert sum(item["event_type"] == "review_finalized" for item in events) == 0
    sequence = controller.status(BATCH_ID, DOCUMENT_ID).ledger_sequence
    repeated = _advance(
        tmp_path,
        controller,
        closure_mode="SELECTED_ROUNDS_COMPLETE",
        closure_reason=reason,
    )
    assert repeated.ledger_sequence == sequence
    assert controller.status(BATCH_ID, DOCUMENT_ID).finalized is False

    with pytest.raises(ReviewPolicyError, match="explicit authorization"):
        controller.finalize(
            BATCH_ID,
            DOCUMENT_ID,
            integrate_human_decisions=True,
            authorization=None,
        )
    with pytest.raises(ReviewPolicyError, match="cannot bypass required human review"):
        controller.finalize(BATCH_ID, DOCUMENT_ID)
    assert controller.status(BATCH_ID, DOCUMENT_ID).finalized is False
    assert (
        sum(
            json.loads(line)["event_type"] == "review_finalized"
            for line in ledger.read_text(encoding="utf-8").splitlines()
        )
        == 0
    )

    finalized = _advance(
        tmp_path,
        controller,
        closure_mode="SELECTED_ROUNDS_COMPLETE",
        closure_reason=reason,
        finalize=True,
    )
    assert finalized.finalized is True
    again = _advance(
        tmp_path,
        controller,
        closure_mode="SELECTED_ROUNDS_COMPLETE",
        closure_reason=reason,
        finalize=True,
    )
    assert again.ledger_sequence == finalized.ledger_sequence
    events = [
        json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()
    ]
    assert sum(item["event_type"] == "challenge_closed" for item in events) == 1
    assert sum(item["event_type"] == "review_finalized" for item in events) == 1


def test_selection_plus_abstention_keeps_both_provider_alternatives(
    tmp_path: Path,
) -> None:
    session = _shared_pair(tmp_path)
    session.submit(_submission(session, "dsp_one", alternative_id="candidate_x"))
    session.submit(
        _submission(session, "dsp_two", action="abstain", alternative_id=None)
    )
    assessment = assess_integration(session)
    selected = assessment.fragment("dsp_one")
    abstained = assessment.fragment("dsp_two")
    assert selected is not None and selected.application == "conflicting"
    assert selected.reading == "alpha one"
    assert abstained is not None and abstained.application == "abstained"
    text = _render(session, "alpha one", "beta one")
    assert format_unresolved_alternatives("alpha one", "beta one") in text
    assert "dsp_two abstained" in text
    assert "dsp_one human_selected: alpha one" in text


def test_conflicting_selections_third_reading_and_empty_reading(tmp_path: Path) -> None:
    session = _shared_pair(tmp_path)
    session.submit(_submission(session, "dsp_one", alternative_id="candidate_x"))
    session.submit(
        _submission(
            session,
            "dsp_two",
            action="supply_reading",
            alternative_id=None,
            human_text="gamma one",
        )
    )
    assessment = assess_integration(session)
    assert assessment.fragment("dsp_one").application == "conflicting"
    assert assessment.fragment("dsp_two").application == "conflicting"
    text = _render(session, "alpha one", "beta one")
    assert format_unresolved_alternatives("alpha one", "beta one") in text
    assert "gamma one" in text

    agreed = _shared_pair(tmp_path / "agreed")
    agreed.submit(_submission(agreed, "dsp_one", alternative_id="candidate_y"))
    agreed.submit(_submission(agreed, "dsp_two", alternative_id="candidate_y"))
    applied = assess_integration(agreed)
    assert applied.fragment("dsp_one").application == "applied"
    assert applied.fragment("dsp_two").application == "applied"
    agreed_text = _render(agreed, "alpha one", "beta one")
    assert "beta one" in agreed_text
    assert "[alpha / beta] one" not in agreed_text
    assert "alpha one" not in agreed_text

    distinct = _shared_pair(tmp_path / "empty")
    distinct.submit(
        _submission(
            distinct,
            "dsp_one",
            action="supply_reading",
            alternative_id=None,
            empty_reading=True,
        )
    )
    distinct.submit(
        _submission(distinct, "dsp_two", action="abstain", alternative_id=None)
    )
    empty = assess_integration(distinct).fragment("dsp_one")
    held = assess_integration(distinct).fragment("dsp_two")
    assert empty is not None and empty.role == "intentional_empty"
    assert empty.application == "conflicting"
    assert held is not None and held.application == "abstained"
    rendered = _render(distinct, "alpha one", "beta one")
    assert "intentional-empty" in rendered
    assert "dsp_two abstained" in rendered
    assert format_unresolved_alternatives("alpha one", "beta one") in rendered


def test_region_identity_does_not_clear_unrelated_uncertainty() -> None:
    applied = IntegratedFragmentRecord(
        subject_id="dsp_line",
        page_id="page_001",
        role="human_selected",
        source="human_selection",
        placement="unique_full_span",
        alignment_id="aln_1",
        reading="clear line",
        application="applied",
        content_resolved=True,
        provenance="effective human reading applied to the diplomatic transcription",
    )
    from transcription_review_agent.review.decision_integration import (
        IntegrationAssessment,
    )

    assessment = IntegrationAssessment(permitted=True, blockers=[], fragments=[applied])

    def page(page_id: str, marker: str | None, *, complete: bool = True):
        base = _output("gpt", "clear line").pages[0]
        spans = (
            []
            if marker is None
            else [UnreadableSpan(region_id="r1", text_marker=marker)]
        )
        return base.model_copy(
            update={
                "page_id": page_id,
                "unreadable_spans": spans,
                "coverage": CoverageReport(
                    coverage_complete=complete,
                    unresolved_text_present=False,
                    examined_region_ids=["r1"],
                ),
            }
        )

    def quality(gpt_pages, grok_pages, **comparison):
        gpt = _output("gpt", "clear line").model_copy(update={"pages": gpt_pages})
        grok = _output("grok", "clear line").model_copy(update={"pages": grok_pages})
        compared = ComparisonFile(
            schema_version="review-comparison-v1",
            batch_id="batch-000001",
            document_id=7,
            source_bundle_sha256="1" * 64,
            gpt_output_sha256="2" * 64,
            grok_output_sha256="3" * 64,
            page_originals=[],
            alignments=[],
            disputes=[],
            unresolved_text_page_ids=[],
        ).model_copy(update=comparison)
        return finalization_quality(assessment, gpt=gpt, grok=grok, comparison=compared)

    clear = page("page_001", None)
    assert quality([clear], [clear]) is QualityLabel.RESOLVED_WITH_WARNINGS
    illegible = page("page_001", "[illegible]")
    assert quality([illegible], [clear]) is QualityLabel.UNRESOLVED_CONTENT
    other_page = page("page_002", "illegible")
    assert quality([clear, other_page], [clear, page("page_002", None)]) is (
        QualityLabel.UNRESOLVED_CONTENT
    )
    same_region_other_line = clear.model_copy(
        update={
            "unreadable_spans": [
                UnreadableSpan(region_id="r1", text_marker="[illegible]")
            ]
        }
    )
    assert quality([same_region_other_line], [clear]) is QualityLabel.UNRESOLVED_CONTENT
    incomplete = page("page_001", None, complete=False)
    assert quality([incomplete], [incomplete]) is QualityLabel.INCOMPLETE_COVERAGE
    agreed = page("page_001", "[illegible]")
    assert quality([agreed], [agreed]) is QualityLabel.UNRESOLVED_CONTENT


def test_plan_rendering_and_recovery_conflict_stay_consistent(tmp_path: Path) -> None:
    session = _shared_pair(tmp_path)
    session.submit(_submission(session, "dsp_one", alternative_id="candidate_y"))
    session.submit(_submission(session, "dsp_two", alternative_id="candidate_y"))
    assessment = assess_integration(session)
    text = _render(session, "alpha one", "beta one")
    for item in assessment.fragments:
        if item.application == "applied" and item.reading:
            assert item.reading in text
    assert all(item.application == "applied" for item in assessment.fragments)

    order = _dispute(
        "dsp_order",
        "left order",
        "right order",
        [],
        category=DisputeCategory.READING_ORDER,
    )
    reviews = _write(
        tmp_path / "order",
        [order],
        [_decision("dsp_order", "left order", "right order")],
        [],
    )
    ordered = HumanVerificationSession.open(reviews, "batch-000001", 7)
    ordered.submit(_submission(ordered, "dsp_order", alternative_id="candidate_x"))
    preserved = assess_integration(ordered).fragment("dsp_order")
    assert preserved is not None
    assert preserved.application == "preserved"
    assert preserved.content_resolved is False
    body = _render(ordered, "left order", "right order")
    assert format_unresolved_alternatives("left order", "right order") in body
    assert "preserved dsp_order" in body

    recovery = _open_recovery(tmp_path / "recovery")
    case = next(
        item
        for item in recovery.evidence.cases
        if item.presentation == "apparatus_recovery"
    )
    recovery.submit(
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
    held = assess_integration(recovery)
    fragment = held.fragment(case.dispute_id)
    assert fragment is not None
    assert fragment.application == "abstained"
    assert fragment.content_resolved is False


def test_unlinked_abstention_is_not_unplaced() -> None:
    ordinary = IntegratedFragmentRecord(
        subject_id="dsp_loose",
        page_id="page_001",
        role="reviewed_unresolved",
        action="abstain",
        source="human_abstention",
        placement="unlinked",
        content_resolved=False,
        provenance="explicit human abstention; model fallback is not permitted",
    )
    recovery = ordinary.model_copy(
        update={
            "subject_id": "rcv_loose",
            "role": "recovery_unresolved",
            "provenance": "recovery abstention leaves the annotation unresolved",
        }
    )
    comparison = ComparisonFile(
        schema_version="review-comparison-v1",
        batch_id="batch-000001",
        document_id=7,
        source_bundle_sha256="1" * 64,
        gpt_output_sha256="2" * 64,
        grok_output_sha256="3" * 64,
        page_originals=[],
        alignments=[],
        disputes=[],
        unresolved_text_page_ids=[],
    )
    planned = _commit_applications([ordinary, recovery], comparison)
    assert [item.application for item in planned] == ["abstained", "abstained"]


def test_pre_cr2_seal_is_refused_and_current_seal_round_trips(tmp_path: Path) -> None:
    controller, ids, _other = _setup(tmp_path)
    for provider in ("gpt", "grok"):
        _answer_and_accept(
            controller,
            provider,
            _publish(controller, provider, selected_dispute_ids=ids),
            ids,
            decision="UNRESOLVED",
        )
    session = _session(controller)
    for case in session.evidence.cases:
        if case.requirement != "required" or not case.adjudicable:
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
    assessment = assess_integration(session)
    assert assessment.seal is not None
    current = _state_sha256(assessment.fragments)
    assert assessment.seal.effective_state_sha256 == current
    stripped = []
    for item in sorted(assessment.fragments, key=lambda record: record.subject_id):
        payload = item.model_dump(mode="json")
        payload.pop("application")
        stripped.append(payload)
    previous = sha256_text(
        json.dumps(stripped, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    assert previous != current
    planned = [(item.subject_id, item.application) for item in assessment.fragments]
    controller.close_challenge(
        BATCH_ID,
        DOCUMENT_ID,
        mode="SELECTED_ROUNDS_COMPLETE",
        reason=REASON,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    )
    journal = human_ledger_path(
        controller.reviews_dir, BATCH_ID, DOCUMENT_ID
    ).read_bytes()
    ledger_path = controller_dir(controller.reviews_dir, BATCH_ID) / "ledger.jsonl"
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    rewritten = []
    for line in lines:
        event = json.loads(line)
        if event["event_type"] == "challenge_closed":
            event["closure"]["human_integration"]["effective_state_sha256"] = previous
        rewritten.append(json.dumps(event, ensure_ascii=False))
    ledger_path.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    (controller_dir(controller.reviews_dir, BATCH_ID) / "state.json").unlink()
    with pytest.raises(ReviewPolicyError, match="stale") as refused:
        controller.finalize(
            BATCH_ID,
            DOCUMENT_ID,
            integrate_human_decisions=True,
            authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
        )
    assert (
        human_ledger_path(controller.reviews_dir, BATCH_ID, DOCUMENT_ID).read_bytes()
        == journal
    )
    status = controller.status(BATCH_ID, DOCUMENT_ID)
    assert status.challenge_closure == "SELECTED_ROUNDS_COMPLETE"
    assert status.finalized is False
    assert not (
        document_root(controller.reviews_dir, BATCH_ID, DOCUMENT_ID) / "final"
    ).exists()
    assert "not migrated" in str(refused.value)
    again = assess_integration(_session(controller))
    assert [(item.subject_id, item.application) for item in again.fragments] == planned
