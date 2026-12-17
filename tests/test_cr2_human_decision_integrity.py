"""CR2 regressions: human-decision application, closure, and quality."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from test_decision_integration import (
    BATCH,
    DOCUMENT_ID,
    _alignment,
    _decision,
    _dispute,
    _fill_required,
    _output,
    _page,
    _render,
    _setup,
    _submission,
    _write,
)
from test_review_challenge_closure import REASON
from transcription_review_agent.cli import main as review_next_main
from transcription_review_agent.review.decision_integration import (
    HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
    IntegrationAssessment,
    assess_integration,
    finalization_quality,
    main as integration_main,
)
from transcription_review_agent.review.errors import ReviewPolicyError
from transcription_review_agent.review.human_verification import (
    HumanVerificationRejected,
    HumanVerificationSession,
)
from transcription_review_agent.review.models import (
    ComparisonFile,
    CoverageReport,
    DisputeCategory,
    IntegratedFragmentRecord,
    QualityLabel,
    UnreadableSpan,
)
from transcription_review_agent.review.paths import controller_dir

ROOT = Path(__file__).resolve().parents[1]


def _shared(root: Path, disputes: list, decisions: list) -> HumanVerificationSession:
    reviews = _write(
        root,
        disputes,
        decisions,
        [_alignment("aln_shared", "alpha one", "beta one", ["r-a"], 1)],
    )
    return HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)


def _diplomatic(session: HumanVerificationSession) -> str:
    return _render(session).split("---", 1)[0]


def test_shared_span_keeps_human_reading_beside_abstention(tmp_path: Path) -> None:
    disputes = [
        _dispute("dsp_chosen", "alpha one", "beta one", ["r-a"]),
        _dispute("dsp_open", "alpha one", "beta one", ["r-a"]),
    ]
    decisions = [
        _decision("dsp_chosen", "alpha one", "beta one"),
        _decision("dsp_open", "alpha one", "beta one"),
    ]
    session = _shared(tmp_path, disputes, decisions)
    alone = _write(
        tmp_path / "alone",
        [disputes[0]],
        [decisions[0]],
        [_alignment("aln_shared", "alpha one", "beta one", ["r-a"], 1)],
    )
    alone_session = HumanVerificationSession.open(alone, BATCH, DOCUMENT_ID)
    alone_session.submit(
        _submission(alone_session, "dsp_chosen", alternative_id="candidate_x")
    )
    alone_text = _diplomatic(alone_session)
    assert "alpha one" in alone_text
    assert "[conflict" not in alone_text

    session.submit(_submission(session, "dsp_chosen", alternative_id="candidate_x"))
    session.submit(
        _submission(
            session,
            "dsp_open",
            submission_id="abs-open",
            action="abstain",
            alternative_id=None,
        )
    )
    assessment = assess_integration(session)
    chosen = assessment.fragment("dsp_chosen")
    opened = assessment.fragment("dsp_open")
    assert chosen is not None and opened is not None
    assert chosen.application == "conflicting"
    assert chosen.content_resolved is False
    assert opened.application == "abstained"
    assert opened.content_resolved is False
    body = _diplomatic(session)
    assert "alpha one" in body
    assert "[conflict" in body
    assert "dsp_open abstained" in body
    assert chosen.application != "applied"


def test_compatible_selections_are_applied_once(tmp_path: Path) -> None:
    disputes = [
        _dispute("dsp_left", "alpha one", "beta one", ["r-a"]),
        _dispute("dsp_right", "alpha one", "beta one", ["r-a"]),
    ]
    decisions = [
        _decision("dsp_left", "alpha one", "beta one"),
        _decision("dsp_right", "alpha one", "beta one"),
    ]
    session = _shared(tmp_path, disputes, decisions)
    session.submit(_submission(session, "dsp_left", alternative_id="candidate_y"))
    session.submit(
        _submission(
            session, "dsp_right", submission_id="right", alternative_id="candidate_y"
        )
    )
    assessment = assess_integration(session)
    assert assessment.fragment("dsp_left").application == "applied"  # type: ignore[union-attr]
    assert assessment.fragment("dsp_right").application == "applied"  # type: ignore[union-attr]
    assert assessment.fragment("dsp_left").content_resolved is True  # type: ignore[union-attr]
    body = _diplomatic(session)
    assert body.count("beta one") == 1
    assert "[conflict" not in body


def test_conflicting_selections_stay_visible(tmp_path: Path) -> None:
    disputes = [
        _dispute("dsp_left", "alpha one", "beta one", ["r-a"]),
        _dispute("dsp_right", "alpha one", "beta one", ["r-a"]),
    ]
    decisions = [
        _decision("dsp_left", "alpha one", "beta one"),
        _decision("dsp_right", "alpha one", "beta one"),
    ]
    session = _shared(tmp_path, disputes, decisions)
    session.submit(_submission(session, "dsp_left", alternative_id="candidate_x"))
    session.submit(
        _submission(
            session, "dsp_right", submission_id="right", alternative_id="candidate_y"
        )
    )
    left = assess_integration(session).fragment("dsp_left")
    right = assess_integration(session).fragment("dsp_right")
    assert left is not None and right is not None
    assert left.application == "conflicting"
    assert right.application == "conflicting"
    assert left.content_resolved is False
    body = _diplomatic(session)
    assert "alpha one" in body and "beta one" in body
    assert "[conflict" in body


def test_unplaceable_selection_is_not_applied(tmp_path: Path) -> None:
    dispute = _dispute("dsp_part", "alpha", "beta", ["r-a"])
    reviews = _write(
        tmp_path,
        [dispute],
        [_decision("dsp_part", "alpha", "beta")],
        [_alignment("aln_shared", "alpha one", "beta one", ["r-a"], 1)],
    )
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    session.submit(_submission(session, "dsp_part", alternative_id="candidate_x"))
    item = assess_integration(session).fragment("dsp_part")
    assert item is not None
    assert item.placement != "unique_full_span"
    assert item.application == "unplaced"
    assert item.content_resolved is False
    assert "[unplaced dsp_part human_selected: alpha]" in _diplomatic(session)


def test_reading_order_preserves_human_decisions(tmp_path: Path) -> None:
    wording = _dispute("dsp_word", "alpha one", "beta one", ["r-a"])
    order = _dispute(
        "dsp_order",
        "page_001-r1",
        "page_001-r2",
        ["r-a"],
        category=DisputeCategory.READING_ORDER,
    )
    reviews = _write(
        tmp_path,
        [wording, order],
        [
            _decision("dsp_word", "alpha one", "beta one"),
            _decision("dsp_order", "page_001-r1", "page_001-r2"),
        ],
        [_alignment("aln_word", "alpha one", "beta one", ["r-a"], 1)],
    )
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    session.submit(_submission(session, "dsp_word", alternative_id="candidate_x"))
    item = assess_integration(session).fragment("dsp_word")
    assert item is not None
    assert item.application == "preserved"
    assert item.content_resolved is False
    body = _render(session)
    assert "alpha one" in body.split("---", 1)[0]
    assert "[preserved dsp_word human_selected: alpha one]" in body
    assert "reading order is unresolved" in item.provenance


def test_rendered_status_matches_application(tmp_path: Path) -> None:
    session = _shared(
        tmp_path,
        [_dispute("dsp_only", "alpha one", "beta one", ["r-a"])],
        [_decision("dsp_only", "alpha one", "beta one")],
    )
    session.submit(_submission(session, "dsp_only", alternative_id="candidate_y"))
    item = assess_integration(session).fragment("dsp_only")
    assert item is not None and item.application == "applied"
    diplomatic = _diplomatic(session)
    assert item.reading in diplomatic
    assert f"[unplaced {item.subject_id}" not in diplomatic
    assert f"[conflict {item.subject_id}" not in diplomatic


def test_legacy_close_and_finalize_cannot_ignore_a_journal(tmp_path: Path) -> None:
    from test_review_workflow import BATCH_ID, DOCUMENT_ID as workflow_document

    controller, ids, _other = _setup(tmp_path)
    from test_decision_integration import _decide_all

    _decide_all(controller, ids)
    _fill_required(controller)
    before = controller.status(BATCH_ID, workflow_document).ledger_sequence
    with pytest.raises(ReviewPolicyError, match="cannot bypass"):
        controller.close_challenge(
            BATCH_ID,
            workflow_document,
            mode="SELECTED_ROUNDS_COMPLETE",
            reason=REASON,
        )
    assert controller.status(BATCH_ID, workflow_document).ledger_sequence == before
    with pytest.raises(ReviewPolicyError, match="cannot bypass"):
        controller.finalize(BATCH_ID, workflow_document)
    args = [
        "close-challenge",
        "--batches-dir",
        str(controller.batches_dir),
        "--reviews-dir",
        str(controller.reviews_dir),
        "--batch-id",
        BATCH_ID,
        "--document-id",
        str(workflow_document),
        "--closure-mode",
        "SELECTED_ROUNDS_COMPLETE",
        "--reason",
        REASON,
    ]
    assert review_next_main(args) == 1
    assert (
        review_next_main(
            [
                "finalize",
                "--batches-dir",
                str(controller.batches_dir),
                "--reviews-dir",
                str(controller.reviews_dir),
                "--batch-id",
                BATCH_ID,
                "--document-id",
                str(workflow_document),
            ]
        )
        == 1
    )
    assert controller.status(BATCH_ID, workflow_document).challenge_closure is None
    assert controller.status(BATCH_ID, workflow_document).finalized is False


def test_closed_session_rejects_a_new_revision_and_replays_the_same_one(
    tmp_path: Path,
) -> None:
    from test_review_workflow import BATCH_ID, DOCUMENT_ID as workflow_document

    controller, ids, _other = _setup(tmp_path)
    from test_decision_integration import _decide_all

    _decide_all(controller, ids)
    session = _fill_required(controller)
    case = next(
        item.case for item in session.cases() if item.case.requirement == "required"
    )
    stored = session.history(case.dispute_id)[-1]
    controller.close_challenge(
        BATCH_ID,
        workflow_document,
        mode="SELECTED_ROUNDS_COMPLETE",
        reason=REASON,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    )
    count = len(session.ledger.read())
    replay = _submission(
        session,
        case.dispute_id,
        submission_id=stored.submission_id,
        alternative_id=stored.alternative_id,
    )
    again = session.submit(replay)
    assert again.sequence == stored.sequence
    assert len(session.ledger.read()) == count
    with pytest.raises(HumanVerificationRejected, match="review is closed"):
        session.submit(
            _submission(
                session,
                case.dispute_id,
                submission_id="after-close",
                action="abstain",
                alternative_id=None,
                revision_of=stored.sequence,
            )
        )
    assert len(session.ledger.read()) == count
    with pytest.raises(ReviewPolicyError, match="cannot bypass"):
        controller.finalize(BATCH_ID, workflow_document)
    paths = controller.finalize(
        BATCH_ID,
        workflow_document,
        integrate_human_decisions=True,
        authorization=HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION,
    )
    with pytest.raises(HumanVerificationRejected, match="review is closed"):
        session.submit(
            _submission(
                session,
                case.dispute_id,
                submission_id="after-final",
                action="abstain",
                alternative_id=None,
                revision_of=stored.sequence,
            )
        )
    assert len(session.ledger.read()) == count
    sequence = controller.status(BATCH_ID, workflow_document).ledger_sequence
    repeated = controller.finalize(BATCH_ID, workflow_document)
    assert repeated == paths
    assert controller.status(BATCH_ID, workflow_document).ledger_sequence == sequence
    report = json.loads(paths["review_report.json"].read_text(encoding="utf-8"))
    assert report["human_integration"]["seal"]["schema_version"] == (
        "human-integration-seal-v1"
    )


def test_integration_cli_close_prints_json_and_is_idempotent(tmp_path: Path) -> None:
    from test_review_workflow import BATCH_ID, DOCUMENT_ID as workflow_document

    controller, ids, _other = _setup(tmp_path)
    from test_decision_integration import _decide_all

    _decide_all(controller, ids)
    _fill_required(controller)
    command = [
        sys.executable,
        "-m",
        "transcription_review_agent.review.decision_integration",
        "--reviews-dir",
        str(controller.reviews_dir),
        "--batches-dir",
        str(controller.batches_dir),
        "--batch-id",
        BATCH_ID,
        "--document-id",
        str(workflow_document),
        "close",
        "--mode",
        "SELECTED_ROUNDS_COMPLETE",
        "--reason",
        REASON,
        "--authorization",
        HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION,
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    first = subprocess.run(
        command, capture_output=True, text=True, env=env, check=False
    )
    assert first.returncode == 0, first.stderr
    payload = json.loads(first.stdout)
    assert payload["challenge_closure"] == "SELECTED_ROUNDS_COMPLETE"
    assert payload["finalized"] is False
    second = subprocess.run(
        command, capture_output=True, text=True, env=env, check=False
    )
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["ledger_sequence"] == payload["ledger_sequence"]
    ledger = controller_dir(controller.reviews_dir, BATCH_ID) / "ledger.jsonl"
    events = [
        json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()
    ]
    assert sum(item["event_type"] == "challenge_closed" for item in events) == 1
    # The in-process entry reports the same success without a slotted-object dump.
    assert integration_main(command[3:]) == 0


def test_agreed_unreadable_text_is_not_a_clean_result(tmp_path: Path) -> None:
    del tmp_path
    illegible = _page("[illegible]").model_copy(
        update={
            "unreadable_spans": [
                UnreadableSpan(region_id="page_001-r1", text_marker="[illegible]")
            ],
            "coverage": CoverageReport(
                coverage_complete=True,
                unresolved_text_present=True,
                examined_region_ids=["page_001-r1"],
            ),
        }
    )
    gpt = _output("gpt", "[illegible]").model_copy(update={"pages": [illegible]})
    grok = _output("grok", "[illegible]").model_copy(update={"pages": [illegible]})
    comparison = ComparisonFile(
        schema_version="review-comparison-v1",
        batch_id=BATCH,
        document_id=DOCUMENT_ID,
        source_bundle_sha256="1" * 64,
        gpt_output_sha256="2" * 64,
        grok_output_sha256="3" * 64,
        page_originals=[],
        alignments=[],
        disputes=[],
        unresolved_text_page_ids=["page_001"],
    )
    assessment = IntegrationAssessment(
        permitted=True,
        blockers=[],
        fragments=[],
        comparison_sha256="4" * 64,
        source_bundle_sha256="1" * 64,
    )
    assert (
        finalization_quality(assessment, gpt=gpt, grok=grok, comparison=comparison)
        is QualityLabel.UNRESOLVED_CONTENT
    )
    incomplete = illegible.model_copy(
        update={
            "coverage": CoverageReport(
                coverage_complete=False,
                unresolved_text_present=False,
                examined_region_ids=["page_001-r1"],
            )
        }
    )
    assert (
        finalization_quality(
            assessment,
            gpt=gpt.model_copy(update={"pages": [incomplete]}),
            grok=grok.model_copy(update={"pages": [incomplete]}),
            comparison=comparison.model_copy(update={"unresolved_text_page_ids": []}),
        )
        is QualityLabel.INCOMPLETE_COVERAGE
    )


def test_applied_decision_does_not_clear_other_uncertainty(tmp_path: Path) -> None:
    session = _shared(
        tmp_path,
        [_dispute("dsp_only", "alpha one", "beta one", ["r-a"])],
        [_decision("dsp_only", "alpha one", "beta one")],
    )
    session.submit(_submission(session, "dsp_only", alternative_id="candidate_y"))
    assessment = assess_integration(session)
    item = assessment.fragment("dsp_only")
    assert item is not None and item.application == "applied" and item.content_resolved
    comparison = ComparisonFile(
        schema_version="review-comparison-v1",
        batch_id=BATCH,
        document_id=DOCUMENT_ID,
        source_bundle_sha256="1" * 64,
        gpt_output_sha256="2" * 64,
        grok_output_sha256="3" * 64,
        page_originals=[],
        alignments=[],
        disputes=[],
        unresolved_text_page_ids=["page_009"],
    )
    assert (
        finalization_quality(
            assessment,
            gpt=_output("gpt", "alpha one"),
            grok=_output("grok", "beta one"),
            comparison=comparison,
        )
        is QualityLabel.UNRESOLVED_CONTENT
    )
    clear = comparison.model_copy(update={"unresolved_text_page_ids": []})
    assert (
        finalization_quality(
            assessment,
            gpt=_output("gpt", "alpha one"),
            grok=_output("grok", "beta one"),
            comparison=clear,
        )
        is QualityLabel.RESOLVED_WITH_WARNINGS
    )


def test_abstention_and_unplaced_keep_quality_unresolved(tmp_path: Path) -> None:
    session = _shared(
        tmp_path,
        [_dispute("dsp_only", "alpha one", "beta one", ["r-a"])],
        [_decision("dsp_only", "alpha one", "beta one")],
    )
    session.submit(
        _submission(session, "dsp_only", action="abstain", alternative_id=None)
    )
    assessment = assess_integration(session)
    assert (
        finalization_quality(
            assessment,
            gpt=_output("gpt", "alpha one"),
            grok=_output("grok", "beta one"),
        )
        is QualityLabel.UNRESOLVED_CONTENT
    )
    unplaced = IntegratedFragmentRecord(
        subject_id="dsp_loose",
        page_id="page_001",
        role="human_selected",
        source="human_selection",
        placement="unlinked",
        reading="token",
        application="unplaced",
        content_resolved=False,
        provenance="effective human reading has no safe textual position and stays unplaced",
    )
    loose = IntegrationAssessment(permitted=True, blockers=[], fragments=[unplaced])
    assert finalization_quality(loose) is QualityLabel.UNRESOLVED_CONTENT
