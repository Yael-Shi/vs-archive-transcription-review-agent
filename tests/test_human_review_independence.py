"""Human review stays available when Challenge evidence is not reconciled."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_review_challenge_closure import (
    BATCH_ID,
    DOCUMENT_ID,
    _document,
)
from test_review_challenge_selection import (
    _answer_and_accept,
    _publish,
    _setup,
)
from transcription_review_agent.review.challenge_recovery import (
    rename_rationale_to_visual_evidence,
)
from transcription_review_agent.review.decision_integration import (
    HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
    assess_integration,
)
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPolicyError,
)
from transcription_review_agent.review.human_verification import (
    HumanVerificationIntegrityError,
    HumanVerificationSession,
)
from transcription_review_agent.review.models import ReconciledDecision
from transcription_review_agent.review.pending_localization import (
    build_pending_localization_inputs,
    proposals_for_workspace,
)
from transcription_review_agent.review.runtime import ProviderStatus


def _session(controller) -> HumanVerificationSession:
    return HumanVerificationSession.open(controller.reviews_dir, BATCH_ID, DOCUMENT_ID)


def _submit(session: HumanVerificationSession, dispute_id: str, **overrides: object):
    case = next(
        item for item in session.evidence.cases if item.dispute_id == dispute_id
    )
    payload = {
        "submission_id": f"sub-{dispute_id}",
        "dispute_id": dispute_id,
        "action": "select_alternative",
        "alternative_id": "candidate_x",
        "expected_comparison_sha256": case.comparison_sha256,
        "expected_reconciliation_sha256": case.reconciliation_sha256,
        "expected_source_bundle_sha256": case.source_bundle_sha256,
        "expected_challenge_round_index": case.challenge_round_index,
        "expected_challenge_contract": case.challenge_contract,
    }
    payload.update(overrides)
    from transcription_review_agent.review.human_verification import (
        HumanDecisionSubmission,
    )

    return session.submit(HumanDecisionSubmission.model_validate(payload))


def _fail_both(controller, chosen: list[str], *, detail: str) -> None:
    _publish(controller, "gpt", selected_dispute_ids=chosen)
    _publish(controller, "grok", selected_dispute_ids=chosen)
    for provider in ("gpt", "grok"):
        controller.record_failure(
            BATCH_ID,
            DOCUMENT_ID,
            provider,
            kind="provider_rejected",
            stage="challenge",
            detail=detail,
        )


def test_reconciled_challenge_keeps_its_decision_and_hash(tmp_path: Path) -> None:
    controller, ids, other = _setup(tmp_path)
    gpt_request = _publish(controller, "gpt", selected_dispute_ids=ids)
    grok_request = _publish(controller, "grok", selected_dispute_ids=ids)
    _answer_and_accept(controller, "gpt", gpt_request, ids)
    _answer_and_accept(controller, "grok", grok_request, ids)
    document = _document(controller)
    assert document.challenge_rounds[-1].reconciled is True
    session = _session(controller)
    assert session.evidence.unchallenged_substantive_ids == []
    reviewed = {item.dispute_id for item in document.reconciled_decisions}
    for case in session.evidence.cases:
        if case.dispute_id in reviewed:
            assert case.challenge_evidence_status == "reconciled"
            assert case.reconciliation_sha256
            assert case.historical_decision is not None
        else:
            assert case.challenge_evidence_status == "not_selected"
            assert case.reconciliation_sha256 is None
            assert case.requirement == "required"
    assert other[0] not in {item.dispute_id for item in session.evidence.cases}
    optional = [
        item for item in session.evidence.cases if item.requirement == "optional"
    ]
    assert all(item.challenge_evidence_status == "reconciled" for item in optional)


def test_both_provider_failures_stay_failed_and_adjudicable(tmp_path: Path) -> None:
    controller, ids, _other = _setup(tmp_path)
    chosen = ids[:2]
    _fail_both(controller, chosen, detail="generation_failed")
    document = _document(controller)
    assert document.challenge_rounds[-1].reconciled is False
    assert document.reconciled_decisions == []
    session = _session(controller)
    by_id = {item.dispute_id: item for item in session.evidence.cases}
    for dispute_id in chosen:
        case = by_id[dispute_id]
        assert case.challenge_evidence_status == "failed"
        assert case.requirement == "required"
        assert case.reconciliation_sha256 is None
        assert case.historical_decision is None
        assert case.provider_challenge_evidence == []
        assert [item.alternative_id for item in case.alternatives] == [
            "candidate_x",
            "candidate_y",
        ]
    for dispute_id in ids[2:]:
        assert by_id[dispute_id].challenge_evidence_status == "not_selected"
    assert {item.status.value for item in document.challenge_rounds[-1].providers} == {
        "FAILED"
    }


def test_one_accepted_provider_is_partial_and_not_automatic(tmp_path: Path) -> None:
    controller, ids, _other = _setup(tmp_path)
    chosen = [ids[0]]
    gpt_request = _publish(controller, "gpt", selected_dispute_ids=chosen)
    _publish(controller, "grok", selected_dispute_ids=chosen)
    _answer_and_accept(controller, "gpt", gpt_request, chosen)
    controller.record_failure(
        BATCH_ID,
        DOCUMENT_ID,
        "grok",
        kind="provider_rejected",
        stage="challenge",
        detail="generation_blocked",
    )
    document = _document(controller)
    assert document.challenge_rounds[-1].reconciled is False
    session = _session(controller)
    case = next(item for item in session.evidence.cases if item.dispute_id == chosen[0])
    assert case.challenge_evidence_status == "partial"
    assert case.requirement == "required"
    assert case.reconciliation_sha256 is None
    assert case.historical_decision is None
    assert len(case.provider_challenge_evidence) == 1
    assert case.provider_challenge_evidence[0].provider == "gpt"
    assert case.provider_challenge_evidence[0].visual_evidence
    assessment = assess_integration(session)
    fragment = assessment.fragment(chosen[0])
    assert fragment is not None
    assert fragment.role == "unreviewed_required"
    assert fragment.blocks_closure is True
    assert "automatic" not in fragment.role


def test_selection_supply_abstention_and_revision(tmp_path: Path) -> None:
    controller, ids, _other = _setup(tmp_path)
    _fail_both(controller, [ids[0]], detail="generation_failed")
    session = _session(controller)
    selected = _submit(session, ids[0])
    assert selected.action == "select_alternative"
    assert selected.reconciliation_sha256 is None
    assert selected.selected_text
    supplied = _submit(
        session,
        ids[0],
        submission_id="supply-1",
        action="supply_reading",
        alternative_id=None,
        human_text="קריאה שנמסרה",
        revision_of=1,
    )
    assert supplied.action == "supply_reading"
    assert supplied.human_text == "קריאה שנמסרה"
    abstained = _submit(
        session,
        ids[0],
        submission_id="abstain-1",
        action="abstain",
        alternative_id=None,
        human_text=None,
        revision_of=2,
    )
    assert abstained.action == "abstain"
    assert abstained.selected_text is None
    assert abstained.human_text is None
    effective = session.effective_decisions()[ids[0]]
    assert effective.review_state == "reviewed_unresolved"
    assert effective.selected_text is None
    assert effective.blocks_model_fallback is True


def test_recorded_decision_is_stale_after_a_reconciliation_appears(
    tmp_path: Path,
) -> None:
    controller, ids, _other = _setup(tmp_path)
    _fail_both(controller, [ids[0]], detail="generation_failed")
    session = _session(controller)
    _submit(session, ids[0])
    state_path = (
        controller.reviews_dir / f"batch_{BATCH_ID}" / "controller" / "state.json"
    )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    decision = ReconciledDecision(
        dispute_id=ids[0],
        decision="UNRESOLVED",
        agreed=False,
        result_class="UNRESOLVED",
        basis="PROVIDER_DISAGREEMENT",
        selected_reading=None,
        candidate_x_text="Alpha",
        candidate_y_text="Alfa",
        gpt_decision="CANDIDATE_X",
        grok_decision="CANDIDATE_Y",
    )
    state["documents"][0]["reconciled_decisions"] = [decision.model_dump(mode="json")]
    state_path.write_text(json.dumps(state), encoding="utf-8")
    reopened = _session(controller)
    case = next(item for item in reopened.evidence.cases if item.dispute_id == ids[0])
    assert case.reconciliation_sha256
    with pytest.raises(HumanVerificationIntegrityError, match="current reconciliation"):
        reopened.effective_decisions()


def test_failed_round_closure_keeps_the_failure_after_human_decisions(
    tmp_path: Path,
) -> None:
    controller, ids, _other = _setup(tmp_path)
    chosen = [ids[0]]
    _publish(controller, "gpt", selected_dispute_ids=chosen)
    _publish(controller, "grok", selected_dispute_ids=chosen)
    for provider in ("gpt", "grok"):
        controller.record_failure(
            BATCH_ID,
            DOCUMENT_ID,
            provider,
            kind="operator_terminated",
            stage="challenge",
            detail="The submission is uncertain and will not be sent again.",
        )
    session = _session(controller)
    terminated = next(
        item for item in session.evidence.cases if item.dispute_id == ids[0]
    )
    assert terminated.challenge_evidence_status == "terminated"
    with pytest.raises(ReviewPolicyError, match="human integration blocks closure"):
        controller.close_challenge(
            BATCH_ID,
            DOCUMENT_ID,
            mode="PROVIDER_TERMINAL_FAILURE",
            reason="Both attempts were terminated without an accepted reply.",
            integrate_human_decisions=True,
            authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
        )
    for dispute_id in ids:
        _submit(
            session,
            dispute_id,
            submission_id=f"abs-{dispute_id}",
            action="abstain",
            alternative_id=None,
        )
    controller.close_challenge(
        BATCH_ID,
        DOCUMENT_ID,
        mode="PROVIDER_TERMINAL_FAILURE",
        reason="Both attempts were terminated without an accepted reply.",
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    )
    document = _document(controller)
    assert document.challenge_rounds[-1].reconciled is False
    assert document.reconciled_decisions == []
    assert {item.status for item in document.challenge_rounds[-1].providers} == {
        ProviderStatus.FAILED
    }
    unresolved = {
        item.dispute_id: item.status for item in document.challenge_closure.unresolved
    }
    assert unresolved[ids[0]] == "PROVIDER_FAILURE"
    assert unresolved[ids[1]] == "NOT_SELECTED"
    with pytest.raises(ReviewPolicyError, match="human-integrated finalization"):
        controller.finalize(
            BATCH_ID,
            DOCUMENT_ID,
            integrate_human_decisions=True,
            authorization="no",
        )
    paths = controller.finalize(
        BATCH_ID,
        DOCUMENT_ID,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
    )
    report = json.loads(paths["review_report.json"].read_text(encoding="utf-8"))
    assert report["quality"] == "UNRESOLVED_CONTENT"
    assert report["decisions"] == []
    assert document.challenge_rounds[-1].reconciled is False


def test_open_challenge_dispatch_still_cannot_close(tmp_path: Path) -> None:
    controller, ids, _other = _setup(tmp_path)
    _publish(controller, "gpt", selected_dispute_ids=[ids[0]])
    _publish(controller, "grok", selected_dispute_ids=[ids[0]])
    session = _session(controller)
    assert any(
        item.challenge_evidence_status == "incomplete"
        for item in session.evidence.cases
    )
    for dispute_id in ids:
        _submit(
            session,
            dispute_id,
            submission_id=f"abs-{dispute_id}",
            action="abstain",
            alternative_id=None,
        )
    with pytest.raises(ReviewPolicyError, match="open provider dispatch"):
        controller.close_challenge(
            BATCH_ID,
            DOCUMENT_ID,
            mode="PROVIDER_TERMINAL_FAILURE",
            reason="This must stay open.",
            integrate_human_decisions=True,
            authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
        )


def test_localization_uses_comparison_evidence_without_reconciliation(
    tmp_path: Path,
) -> None:
    controller, ids, _other = _setup(tmp_path)
    _fail_both(controller, [ids[0]], detail="generation_failed")
    inputs = build_pending_localization_inputs(
        controller.reviews_dir, BATCH_ID, DOCUMENT_ID
    )
    assert inputs
    assert all(item.reconciliation_sha256 is None for item in inputs)
    assert (
        proposals_for_workspace(
            None,
            _session(controller).evidence.cases,
            page_sha256="0" * 64,
            page_width=1,
            page_height=1,
            comparison_sha256=inputs[0].comparison_sha256,
        )
        == {}
    )
    page = next(
        path for path in controller.reviews_dir.rglob("page_001.*") if path.is_file()
    )
    missing = page.with_name(page.name + ".aside")
    page.rename(missing)
    try:
        _session(controller)
        with pytest.raises(ReviewIntegrityError):
            build_pending_localization_inputs(
                controller.reviews_dir, BATCH_ID, DOCUMENT_ID
            )
    finally:
        missing.rename(page)


def test_field_rename_changes_only_the_rationale_key() -> None:
    original = json.dumps(
        {
            "provider": "gpt",
            "decisions": [
                {"dispute_id": "dsp_1", "rationale": "The stroke is open."},
                {"dispute_id": "dsp_2", "rationale": "The second letter differs."},
            ],
        }
    ).encode("utf-8")
    candidate = rename_rationale_to_visual_evidence(original)
    loaded = json.loads(candidate)
    assert loaded["decisions"][0]["visual_evidence"] == "The stroke is open."
    assert "rationale" not in loaded["decisions"][0]
    assert json.loads(original)["decisions"][0]["rationale"] == "The stroke is open."
    with pytest.raises(ReviewIntegrityError, match="visual_evidence"):
        rename_rationale_to_visual_evidence(
            json.dumps(
                {"decisions": [{"dispute_id": "dsp_1", "visual_evidence": "kept"}]}
            ).encode("utf-8")
        )
