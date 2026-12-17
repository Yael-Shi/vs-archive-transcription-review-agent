"""CR2.2 regressions: failed readiness and recovery/automatic conflicts.

Synthetic fixtures only. No provider calls and no pilot documents.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from test_decision_integration import _alignment, _output, _write
from test_review_challenge_closure import REASON
from test_review_challenge_selection import (
    _answer_and_accept,
    _document,
    _ledger_lines,
    _publish,
    _setup,
)
from test_review_workflow import BATCH_ID, DOCUMENT_ID
from transcription_review_agent.review.human_verification import (
    HumanVerificationSession,
)
from transcription_review_agent.review.decision_integration import (
    IntegrationAssessment,
    _commit_applications,
    _render_alignment,
    assess_integration,
    legacy_closure_forbidden,
)
from transcription_review_agent.review.errors import ReviewPolicyError
from transcription_review_agent.review.models import (
    ComparisonFile,
    IntegratedFragmentRecord,
)
from transcription_review_agent.review.paths import document_root


def _fragment(
    subject_id: str,
    *,
    role: str,
    source: str,
    reading: str,
    placement: str,
    content_resolved: bool,
) -> IntegratedFragmentRecord:
    return IntegratedFragmentRecord(
        subject_id=subject_id,
        page_id="page_001",
        role=role,
        source=source,
        placement=placement,
        alignment_id="aln_shared",
        reading=reading,
        content_resolved=content_resolved,
        provenance="recorded for the alignment plan",
    )


def _comparison() -> ComparisonFile:
    return ComparisonFile(
        schema_version="review-comparison-v1",
        batch_id="batch-000001",
        document_id=7,
        source_bundle_sha256="1" * 64,
        gpt_output_sha256="2" * 64,
        grok_output_sha256="3" * 64,
        page_originals=[],
        alignments=[
            _alignment(
                "aln_shared",
                "model reading",
                "other provider",
                ["r-a"],
                1,
            )
        ],
        disputes=[],
        unresolved_text_page_ids=[],
    )


def _plan_and_render(
    fragments: list[IntegratedFragmentRecord],
) -> tuple[dict[str, IntegratedFragmentRecord], str]:
    planned = {
        item.subject_id: item for item in _commit_applications(fragments, _comparison())
    }
    text, _resolved = _render_alignment(
        _comparison().alignments[0],
        [],
        _output("gpt", "model reading").pages[0],
        _output("grok", "other provider").pages[0],
        {},
        planned,
    )
    return planned, text


def test_failed_readiness_with_no_fragments_blocks_legacy_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    document = _document(controller)
    assert assess_integration(
        HumanVerificationSession.open(controller.reviews_dir, BATCH_ID, DOCUMENT_ID)
    ).permitted
    assert not legacy_closure_forbidden(
        controller.reviews_dir, BATCH_ID, DOCUMENT_ID, document
    )

    def _failed(_session: object) -> IntegrationAssessment:
        return IntegrationAssessment(
            permitted=False,
            blockers=["comparison artifact is not readable"],
            fragments=[],
        )

    monkeypatch.setattr(
        "transcription_review_agent.review.decision_integration.assess_integration",
        _failed,
    )
    assert legacy_closure_forbidden(
        controller.reviews_dir, BATCH_ID, DOCUMENT_ID, document
    )
    before = controller.status(BATCH_ID, DOCUMENT_ID).ledger_sequence
    ledger = [item["event_type"] for item in _ledger_lines(controller)]
    with pytest.raises(ReviewPolicyError, match="cannot bypass required human review"):
        controller.close_challenge(
            BATCH_ID,
            DOCUMENT_ID,
            mode="SELECTED_ROUNDS_COMPLETE",
            reason=REASON,
        )
    with pytest.raises(ReviewPolicyError, match="explicitly closed"):
        controller.finalize(BATCH_ID, DOCUMENT_ID)
    status = controller.status(BATCH_ID, DOCUMENT_ID)
    assert status.ledger_sequence == before
    assert [item["event_type"] for item in _ledger_lines(controller)] == ledger
    assert status.challenge_closure is None
    assert status.finalized is False
    final = document_root(controller.reviews_dir, BATCH_ID, DOCUMENT_ID) / "final"
    assert not (final / "proposed_transcription.txt").exists()


def test_permitted_assessment_without_required_cases_stays_on_its_path(
    tmp_path: Path,
) -> None:
    dispute_text = ("model line", "other line")
    from test_decision_integration import _decision, _dispute
    from transcription_review_agent.review.paths import controller_dir
    from transcription_review_agent.review.runtime import ReviewBatchState

    reviews = _write(
        tmp_path,
        [_dispute("dsp_optional", *dispute_text, ["r-b"])],
        [
            _decision(
                "dsp_optional",
                *dispute_text,
                result_class="AUTOMATICALLY_SUPPORTED",
                decision="CANDIDATE_X",
                selected="model line",
            )
        ],
        [_alignment("aln_b", *dispute_text, ["r-b"], 1)],
    )
    session = HumanVerificationSession.open(reviews, "batch-000001", 7)
    assessment = assess_integration(session)
    assert assessment.permitted is True
    assert assessment.blockers == []
    state = ReviewBatchState.model_validate_json(
        (controller_dir(reviews, "batch-000001") / "state.json").read_text(
            encoding="utf-8"
        )
    )
    assert not legacy_closure_forbidden(reviews, "batch-000001", 7, state.documents[0])


def test_conflicting_recovery_and_automatic_readings_are_not_both_applied() -> None:
    automatic = _fragment(
        "dsp_auto",
        role="automatic",
        source="automatic_reconciliation",
        reading="model reading",
        placement="unique_full_span",
        content_resolved=True,
    )
    recovery = _fragment(
        "rcv_human",
        role="recovery_addressed",
        source="recovery_decision",
        reading="human reading",
        placement="recovery_span",
        content_resolved=True,
    )
    planned, text = _plan_and_render([automatic, recovery])
    assert planned["dsp_auto"].application == "conflicting"
    assert planned["dsp_auto"].content_resolved is False
    assert planned["rcv_human"].application == "conflicting"
    assert planned["rcv_human"].content_resolved is False
    assert "human reading" in text
    assert "model reading" in text
    assert "other provider" in text
    assert planned["dsp_auto"].application != "automatic"
    assert planned["rcv_human"].application != "applied"


def test_compatible_recovery_and_automatic_readings_apply_once() -> None:
    automatic = _fragment(
        "dsp_auto",
        role="automatic",
        source="automatic_reconciliation",
        reading="model reading",
        placement="unique_full_span",
        content_resolved=True,
    )
    recovery = _fragment(
        "rcv_human",
        role="recovery_addressed",
        source="recovery_decision",
        reading="model reading",
        placement="recovery_span",
        content_resolved=True,
    )
    planned, text = _plan_and_render([automatic, recovery])
    assert planned["dsp_auto"].application == "automatic"
    assert planned["dsp_auto"].content_resolved is True
    assert planned["rcv_human"].application == "applied"
    assert planned["rcv_human"].content_resolved is True
    assert text == "model reading"
    assert "conflict" not in text


def test_recovery_abstention_still_blocks_the_automatic_reading() -> None:
    automatic = _fragment(
        "dsp_auto",
        role="automatic",
        source="automatic_reconciliation",
        reading="model reading",
        placement="unique_full_span",
        content_resolved=True,
    )
    abstained = IntegratedFragmentRecord(
        subject_id="rcv_hold",
        page_id="page_001",
        role="recovery_unresolved",
        action="abstain",
        source="human_abstention",
        placement="recovery_span",
        alignment_id="aln_shared",
        content_resolved=False,
        blocks_model_fallback=True,
        provenance="recovery abstention leaves the annotation unresolved",
    )
    planned, text = _plan_and_render([automatic, abstained])
    assert planned["rcv_hold"].application == "abstained"
    assert planned["dsp_auto"].content_resolved is False
    assert planned["dsp_auto"].application != "applied"
    assert "model reading" in text
    assert "other provider" in text
    assert "rcv_hold abstained" in text or "[abstained rcv_hold:" in text
