"""Conservative challenge assessments. Synthetic fixtures only.

These tests check the decision contract. They do not call a provider and they
do not measure transcription accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from test_review_a3_controller_integration import _deliver, _requests
from test_review_challenge_groups import _document, _setup
from test_review_workflow import BATCH_ID, DOCUMENT_ID
from transcription_review_agent.review.adjudicate import (
    EvidenceBindingError,
    is_automatically_supported,
    reconcile_challenge,
)
from transcription_review_agent.review.config import ReviewConfig
from transcription_review_agent.review.controller import (
    EVIDENCE_BOUND_CONTRACT,
    _grouped_challenge_note,
    _instructions,
    _schema_text,
)
from transcription_review_agent.review.desktop_dispatch import reply_delivery_prompt
from transcription_review_agent.review.document_run import (
    _place_challenge_prompt,
    _provider_prompt,
)
from transcription_review_agent.grok_desktop.image_dispatch import _chat_instructions
from transcription_review_agent.review.errors import ReviewOutputRejected
from transcription_review_agent.review.formatting import decision_selects_dispute
from transcription_review_agent.review.models import (
    NEW_EVIDENCE_KINDS,
    ChallengeDecision,
    Dispute,
    EvidenceReference,
    ReconciledDecision,
)
from transcription_review_agent.review.provider_output_contract import (
    challenge_instructions,
    challenge_schema_text,
    evidence_assessment_contract_problem,
    evidence_bound_v1_instructions,
    evidence_bound_v1_schema_text,
    matching_challenge_contract_pair,
)

DISPUTE_ID = "d_" + "c" * 16
PAGE = "page_001"
CROP = f"crop_{DISPUTE_ID}"
X_TEXT = "les 4 feuilles"
Y_TEXT = "les feuilles"
THIRD = "les quatre feuilles"


def _dispute() -> Dispute:
    return Dispute(
        dispute_id=DISPUTE_ID,
        category="WORDING",
        page_id=PAGE,
        gpt_text=X_TEXT,
        grok_text=Y_TEXT,
        substantive=True,
    )


def _ref() -> EvidenceReference:
    return EvidenceReference(kind="CROP", evidence_id=CROP, page_id=PAGE)


def _decision(
    label: str,
    assessment: str,
    *,
    third: str | None = None,
    evidence: str = "The mark is a separate stroke.",
) -> ChallengeDecision:
    return ChallengeDecision(
        dispute_id=DISPUTE_ID,
        decision=label,  # type: ignore[arg-type]
        third_reading=third,
        visual_evidence=evidence,
        evidence_ref=_ref(),
        evidence_assessment=assessment,  # type: ignore[arg-type]
    )


def _reconcile(gpt: ChallengeDecision, grok: ChallengeDecision):
    from transcription_review_agent.review.adjudicate import crop_scope

    return reconcile_challenge(
        _dispute(),
        gpt,
        grok,
        crop_scope(
            dispute_id=DISPUTE_ID,
            page_id=PAGE,
            crop_id=CROP,
            window_kind="TARGETED",
        ),
    )


def test_tentative_candidate_and_third_reading_are_accepted() -> None:
    candidate = _decision("CANDIDATE_X", "TENTATIVE_SUPPORT")
    third = _decision("THIRD_READING", "TENTATIVE_SUPPORT", third=THIRD)
    assert candidate.evidence_assessment == "TENTATIVE_SUPPORT"
    assert third.third_reading == THIRD
    restored = ChallengeDecision.model_validate_json(candidate.model_dump_json())
    assert restored.evidence_assessment == "TENTATIVE_SUPPORT"
    assert restored.decision == "CANDIDATE_X"


def test_tentative_support_requires_a_preferred_reading() -> None:
    with pytest.raises(ValidationError, match="TENTATIVE_SUPPORT"):
        _decision("UNRESOLVED", "TENTATIVE_SUPPORT")
    with pytest.raises(ValidationError, match="third_reading"):
        _decision("THIRD_READING", "TENTATIVE_SUPPORT", third="  ")
    with pytest.raises(ValidationError, match="third_reading"):
        _decision("CANDIDATE_Y", "TENTATIVE_SUPPORT", third=THIRD)


def test_historical_assessments_remain_readable() -> None:
    historical = ChallengeDecision(
        dispute_id=DISPUTE_ID,
        decision="UNRESOLVED",
        visual_evidence="The mark does not decide the letter.",
        evidence_ref=_ref(),
        evidence_assessment="SUPPORTS_DECISION",
    )
    assert historical.evidence_assessment == "SUPPORTS_DECISION"
    legacy = ChallengeDecision.model_validate(
        {
            "dispute_id": DISPUTE_ID,
            "decision": "CANDIDATE_Y",
            "visual_evidence": "A vertical stroke.",
            "evidence_assessment": "INSUFFICIENT",
            "evidence_ref": _ref().model_dump(mode="json"),
        }
    )
    assert legacy.model_dump(mode="json")["evidence_assessment"] == "INSUFFICIENT"


def test_contract_versions_keep_their_assessments() -> None:
    v1_schema = json.loads(evidence_bound_v1_schema_text())
    v2_schema = json.loads(challenge_schema_text(evidence_bound=True))
    assert v1_schema["round_contract"] == "EVIDENCE_BOUND_V1"
    assert (
        "TENTATIVE_SUPPORT"
        not in v1_schema["decisions"]["fields"]["evidence_assessment"]
    )
    assert v2_schema["round_contract"] == "EVIDENCE_BOUND_V2"
    assert v2_schema["decisions"]["fields"]["evidence_assessment"] == [
        "SUPPORTS_DECISION",
        "TENTATIVE_SUPPORT",
        "INSUFFICIENT",
        "UNREADABLE",
    ]
    assert evidence_assessment_contract_problem(
        "EVIDENCE_BOUND_V1", "TENTATIVE_SUPPORT"
    )
    assert (
        evidence_assessment_contract_problem("EVIDENCE_BOUND_V1", "SUPPORTS_DECISION")
        is None
    )
    assert (
        evidence_assessment_contract_problem("EVIDENCE_BOUND_V2", "TENTATIVE_SUPPORT")
        is None
    )
    note = _grouped_challenge_note()
    assert (
        matching_challenge_contract_pair(
            evidence_bound_v1_instructions() + note,
            evidence_bound_v1_schema_text(),
            evidence_bound=True,
            contract="EVIDENCE_BOUND_V1",
            grouped_note=note,
        )
        == "current"
    )
    assert (
        matching_challenge_contract_pair(
            evidence_bound_v1_instructions() + note,
            evidence_bound_v1_schema_text(),
            evidence_bound=True,
            contract="EVIDENCE_BOUND_V2",
            grouped_note=note,
        )
        is None
    )
    assert (
        matching_challenge_contract_pair(
            challenge_instructions(evidence_bound=True) + note,
            challenge_schema_text(evidence_bound=True),
            evidence_bound=True,
            contract="EVIDENCE_BOUND_V2",
            grouped_note=note,
        )
        == "current"
    )


def test_v1_instruction_bytes_do_not_describe_tentative_support() -> None:
    text = evidence_bound_v1_instructions()
    assert "TENTATIVE_SUPPORT" not in text
    assert "SUPPORTS_DECISION, INSUFFICIENT, or UNREADABLE" in text


@pytest.mark.parametrize(
    ("gpt_label", "gpt_assessment", "grok_label", "grok_assessment", "basis"),
    [
        (
            "CANDIDATE_X",
            "SUPPORTS_DECISION",
            "CANDIDATE_X",
            "TENTATIVE_SUPPORT",
            "TENTATIVE_SUPPORT",
        ),
        (
            "CANDIDATE_X",
            "TENTATIVE_SUPPORT",
            "CANDIDATE_X",
            "SUPPORTS_DECISION",
            "TENTATIVE_SUPPORT",
        ),
        (
            "CANDIDATE_X",
            "TENTATIVE_SUPPORT",
            "CANDIDATE_X",
            "TENTATIVE_SUPPORT",
            "TENTATIVE_SUPPORT",
        ),
        (
            "CANDIDATE_X",
            "TENTATIVE_SUPPORT",
            "CANDIDATE_Y",
            "TENTATIVE_SUPPORT",
            "PROVIDER_DISAGREEMENT",
        ),
        (
            "CANDIDATE_X",
            "SUPPORTS_DECISION",
            "CANDIDATE_Y",
            "TENTATIVE_SUPPORT",
            "PROVIDER_DISAGREEMENT",
        ),
        (
            "CANDIDATE_Y",
            "TENTATIVE_SUPPORT",
            "CANDIDATE_X",
            "SUPPORTS_DECISION",
            "PROVIDER_DISAGREEMENT",
        ),
        (
            "CANDIDATE_X",
            "SUPPORTS_DECISION",
            "CANDIDATE_X",
            "INSUFFICIENT",
            "INSUFFICIENT_EVIDENCE",
        ),
        (
            "CANDIDATE_X",
            "SUPPORTS_DECISION",
            "CANDIDATE_X",
            "UNREADABLE",
            "UNREADABLE_EVIDENCE",
        ),
        (
            "CANDIDATE_X",
            "SUPPORTS_DECISION",
            "UNRESOLVED",
            "INSUFFICIENT",
            "PROVIDER_DISAGREEMENT",
        ),
    ],
)
def test_tentative_or_weak_evidence_stays_unresolved(
    gpt_label: str,
    gpt_assessment: str,
    grok_label: str,
    grok_assessment: str,
    basis: str,
) -> None:
    result = _reconcile(
        _decision(gpt_label, gpt_assessment, evidence="GPT prefers one mark."),
        _decision(grok_label, grok_assessment, evidence="Grok prefers another mark."),
    )
    assert result.result_class == "UNRESOLVED"
    assert result.decision == "UNRESOLVED"
    assert result.selected_reading is None
    assert result.basis == basis
    assert result.partial_agreements is None
    assert result.gpt_decision == gpt_label
    assert result.grok_decision == grok_label
    assert result.gpt_evidence_assessment == gpt_assessment
    assert result.grok_evidence_assessment == grok_assessment
    assert result.gpt_visual_evidence == "GPT prefers one mark."
    assert result.grok_visual_evidence == "Grok prefers another mark."
    assert result.candidate_x_text == X_TEXT
    assert result.candidate_y_text == Y_TEXT
    assert not is_automatically_supported(result)
    assert decision_selects_dispute(result, _dispute()) is False
    _assert_not_verified(result)


def test_matching_sufficient_support_remains_automatic() -> None:
    result = _reconcile(
        _decision("CANDIDATE_Y", "SUPPORTS_DECISION"),
        _decision("CANDIDATE_Y", "SUPPORTS_DECISION"),
    )
    assert result.result_class == "AUTOMATICALLY_SUPPORTED"
    assert result.basis == "DUAL_MODEL_VISUAL_SUPPORT"
    assert result.selected_reading == Y_TEXT
    assert result.decision == "CANDIDATE_Y"
    assert is_automatically_supported(result)
    assert decision_selects_dispute(result, _dispute()) is True
    _assert_not_verified(result)


def test_tentative_third_readings_are_not_automatic() -> None:
    matching = _reconcile(
        _decision("THIRD_READING", "TENTATIVE_SUPPORT", third=THIRD),
        _decision("THIRD_READING", "TENTATIVE_SUPPORT", third=THIRD),
    )
    assert matching.result_class == "UNRESOLVED"
    assert matching.selected_reading is None
    assert matching.third_reading is None
    assert matching.gpt_third_reading == THIRD
    assert matching.grok_third_reading == THIRD
    assert matching.basis == "TENTATIVE_SUPPORT"
    supported = _reconcile(
        _decision("THIRD_READING", "SUPPORTS_DECISION", third=THIRD),
        _decision("THIRD_READING", "SUPPORTS_DECISION", third=THIRD),
    )
    assert supported.result_class == "AUTOMATICALLY_SUPPORTED"
    assert supported.selected_reading == THIRD
    different = _reconcile(
        _decision("THIRD_READING", "TENTATIVE_SUPPORT", third=THIRD),
        _decision("THIRD_READING", "TENTATIVE_SUPPORT", third="les feuilles seules"),
    )
    assert different.result_class == "UNRESOLVED"
    assert different.basis == "THIRD_READING_MISMATCH"
    assert different.selected_reading is None
    assert different.gpt_third_reading == THIRD
    assert different.grok_third_reading == "les feuilles seules"


def test_provider_order_does_not_change_the_outcome() -> None:
    left = _reconcile(
        _decision("CANDIDATE_X", "SUPPORTS_DECISION"),
        _decision("CANDIDATE_X", "TENTATIVE_SUPPORT"),
    )
    right = _reconcile(
        _decision("CANDIDATE_X", "TENTATIVE_SUPPORT"),
        _decision("CANDIDATE_X", "SUPPORTS_DECISION"),
    )
    assert (left.result_class, left.decision, left.selected_reading, left.basis) == (
        right.result_class,
        right.decision,
        right.selected_reading,
        right.basis,
    )
    assert left.gpt_evidence_assessment == "SUPPORTS_DECISION"
    assert right.grok_evidence_assessment == "SUPPORTS_DECISION"


def test_invalid_evidence_binding_is_still_rejected() -> None:
    bad = _decision("CANDIDATE_X", "TENTATIVE_SUPPORT")
    bad = bad.model_copy(
        update={
            "evidence_ref": EvidenceReference(
                kind="CROP", evidence_id="crop_other", page_id=PAGE
            )
        }
    )
    with pytest.raises(EvidenceBindingError):
        _reconcile(bad, _decision("CANDIDATE_X", "SUPPORTS_DECISION"))


def test_historical_reconciliation_record_still_loads() -> None:
    payload = {
        "dispute_id": DISPUTE_ID,
        "decision": "CANDIDATE_X",
        "third_reading": None,
        "agreed": True,
        "gpt_decision": "CANDIDATE_X",
        "grok_decision": "CANDIDATE_X",
        "gpt_visual_evidence": "A distinct numeral.",
        "grok_visual_evidence": "Consistent with a numeral.",
        "remaining_uncertainty": True,
        "result_class": "AUTOMATICALLY_SUPPORTED",
        "basis": "DUAL_MODEL_VISUAL_SUPPORT",
        "selected_reading": X_TEXT,
        "candidate_x_text": X_TEXT,
        "candidate_y_text": Y_TEXT,
        "gpt_evidence_assessment": "SUPPORTS_DECISION",
        "grok_evidence_assessment": "SUPPORTS_DECISION",
        "gpt_evidence_ref": _ref().model_dump(mode="json"),
        "grok_evidence_ref": _ref().model_dump(mode="json"),
    }
    loaded = ReconciledDecision.model_validate(payload)
    assert loaded.result_class == "AUTOMATICALLY_SUPPORTED"
    assert loaded.selected_reading == X_TEXT
    assert "partial_agreements" not in loaded.model_dump(mode="json") or (
        loaded.partial_agreements is None
    )


def test_challenge_prompts_distinguish_support_from_preference() -> None:
    instructions = challenge_instructions(evidence_bound=True)
    required = (
        "TENTATIVE_SUPPORT",
        "SUPPORTS_DECISION",
        "sufficiently supports",
        "does not sufficiently distinguish",
        "Return UNRESOLVED",
        "competing reading",
        "original page image",
        "Do not change a reading merely to agree",
        "archive transcription",
        "website transcription",
        "Do not manufacture certainty",
        "not sufficient visual evidence",
    )
    for phrase in required:
        assert phrase in instructions
    assert "EVIDENCE_BOUND_V2" in instructions
    gpt = _provider_prompt(
        "gpt",
        r"C:\task\gpt",
        r"C:\out\challenge_gpt.json",
        contract="EVIDENCE_BOUND_V2",
    )
    grok = _provider_prompt(
        "grok",
        r"C:\task\grok",
        r"C:\out\challenge_grok.json",
        contract="EVIDENCE_BOUND_V2",
    )
    for prompt in (gpt, grok):
        assert "TENTATIVE_SUPPORT" in prompt
        assert "not sufficient visual support" in prompt
        assert "return UNRESOLVED" in prompt
        assert "Do not change a reading only to force agreement" in prompt
        assert "website transcription" in prompt
        delivered = reply_delivery_prompt(prompt, "challenge")
        assert "TENTATIVE_SUPPORT" in delivered
    assert "Codex" in gpt
    assert "Grok Bot Desktop" in grok
    assert "TENTATIVE_SUPPORT" not in evidence_bound_v1_instructions()
    assert (
        "not valid with UNRESOLVED"
        in json.loads(challenge_schema_text(evidence_bound=True))["evidence_binding"]
    )
    assert "INSUFFICIENT or UNREADABLE" in instructions


def test_round_limit_and_new_evidence_rule_are_unchanged() -> None:
    assert ReviewConfig().max_challenge_rounds == 1
    assert NEW_EVIDENCE_KINDS == frozenset(
        {
            "different_source_scan",
            "new_crop",
            "another_occurrence",
            "adjacent_page",
        }
    )


def test_new_round_preserves_tentative_preferences_without_selecting(
    tmp_path: Path,
) -> None:
    controller, _comparison, names = _setup(tmp_path)
    dispute_id = names["word_r1"]
    requests = _requests(controller, [dispute_id])
    gpt_text = (requests["gpt"].parent / "instructions_gpt.txt").read_text(
        encoding="utf-8"
    )
    grok_text = (requests["grok"].parent / "instructions_grok.txt").read_text(
        encoding="utf-8"
    )
    assert gpt_text == grok_text
    assert gpt_text == (
        _instructions("challenge", challenge_contract="EVIDENCE_BOUND_V2")
        + _grouped_challenge_note()
    )
    assert _schema_text("challenge", challenge_contract="EVIDENCE_BOUND_V2") == (
        requests["gpt"].parent / "output_schema.json"
    ).read_text(encoding="utf-8")
    _deliver(
        controller,
        requests["gpt"],
        choice="CANDIDATE_X",
        assessment="TENTATIVE_SUPPORT",
        evidence="The mark could be the extra word, but it is not distinct.",
    )
    _deliver(
        controller,
        requests["grok"],
        choice="CANDIDATE_X",
        assessment="SUPPORTS_DECISION",
        evidence="The mark reads as the extra word.",
    )
    controller.accept(BATCH_ID, DOCUMENT_ID, "gpt", stage="challenge")
    controller.accept(BATCH_ID, DOCUMENT_ID, "grok", stage="challenge")
    decision = _document(controller).reconciled_decisions[0]
    assert decision.result_class == "UNRESOLVED"
    assert decision.basis == "TENTATIVE_SUPPORT"
    assert decision.selected_reading is None
    assert decision.gpt_evidence_assessment == "TENTATIVE_SUPPORT"
    assert decision.grok_evidence_assessment == "SUPPORTS_DECISION"
    assert decision.gpt_decision == "CANDIDATE_X"
    assert decision.grok_decision == "CANDIDATE_X"
    _assert_not_verified(decision)
    assert EVIDENCE_BOUND_CONTRACT == "EVIDENCE_BOUND_V2"
    _assert_queue_prompt_matches(
        requests["gpt"].parent, "gpt", tentative=True, preservation=tmp_path
    )
    _assert_queue_prompt_matches(
        requests["grok"].parent, "grok", tentative=True, preservation=tmp_path
    )


def test_desktop_prompt_follows_the_task_contract(tmp_path: Path) -> None:
    for contract, tentative in (
        ("EVIDENCE_BOUND_V1", False),
        ("EVIDENCE_BOUND_V2", True),
        (None, False),
    ):
        prompts = [
            _provider_prompt(
                provider,
                rf"C:\task\{provider}",
                rf"C:\out\challenge_{provider}.json",
                contract=contract,
            )
            for provider in ("gpt", "grok")
        ]
        decision = {
            line
            for line in prompts[0].splitlines()
            if "force agreement" in line or "TENTATIVE_SUPPORT" in line
        }
        assert decision == {
            line
            for line in prompts[1].splitlines()
            if "force agreement" in line or "TENTATIVE_SUPPORT" in line
        }
        for prompt in prompts:
            assert ("TENTATIVE_SUPPORT" in prompt) is tentative
            wrapped = reply_delivery_prompt(prompt, "challenge")
            assert ("TENTATIVE_SUPPORT" in wrapped) is tentative


def test_grok_chat_packet_uses_the_task_instructions(tmp_path: Path) -> None:
    for contract, source in (
        ("EVIDENCE_BOUND_V1", evidence_bound_v1_instructions()),
        ("EVIDENCE_BOUND_V2", challenge_instructions(evidence_bound=True)),
    ):
        task = tmp_path / contract
        task.mkdir()
        (task / "instructions_grok.txt").write_text(source, encoding="utf-8")
        chat = _chat_instructions(task, "grok")
        assert ("TENTATIVE_SUPPORT" in chat) is (contract == "EVIDENCE_BOUND_V2")
        assert "Candidate readings are anonymous." in chat
        assert "Do not change a reading only to force agreement." in chat


def test_unresolved_support_cannot_select_or_adopt() -> None:
    historical = ChallengeDecision(
        dispute_id=DISPUTE_ID,
        decision="UNRESOLVED",
        visual_evidence="The mark does not decide the letter.",
        evidence_ref=_ref(),
        evidence_assessment="SUPPORTS_DECISION",
    )
    assert historical.decision == "UNRESOLVED"
    both = _reconcile(historical, historical)
    assert both.result_class == "UNRESOLVED"
    assert both.basis == "PROVIDER_UNRESOLVED"
    assert both.selected_reading is None
    assert both.partial_agreements is None
    mixed = _reconcile(
        historical,
        _decision("CANDIDATE_X", "SUPPORTS_DECISION"),
    )
    assert mixed.result_class == "UNRESOLVED"
    assert mixed.selected_reading is None
    assert mixed.partial_agreements is None
    assert decision_selects_dispute(both, _dispute()) is False
    _assert_not_verified(both)
    assert (
        evidence_assessment_contract_problem(
            "EVIDENCE_BOUND_V1",
            "SUPPORTS_DECISION",
            decision="UNRESOLVED",
        )
        is None
    )
    assert evidence_assessment_contract_problem(
        "EVIDENCE_BOUND_V2",
        "SUPPORTS_DECISION",
        decision="UNRESOLVED",
    )


def test_v2_round_rejects_unresolved_support(tmp_path: Path) -> None:
    controller, _comparison, names = _setup(tmp_path)
    requests = _requests(controller, [names["word_r1"]])
    _deliver(
        controller,
        requests["gpt"],
        choice="UNRESOLVED",
        assessment="SUPPORTS_DECISION",
    )
    with pytest.raises(ReviewOutputRejected, match="UNRESOLVED"):
        controller.accept(BATCH_ID, DOCUMENT_ID, "gpt", stage="challenge")


def test_v1_contract_rejects_tentative_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "transcription_review_agent.review.controller.EVIDENCE_BOUND_CONTRACT",
        "EVIDENCE_BOUND_V1",
    )
    controller, _comparison, names = _setup(tmp_path)
    requests = _requests(controller, [names["word_r1"]])
    assert _document(controller).challenge_rounds[0].challenge_contract == (
        "EVIDENCE_BOUND_V1"
    )
    instructions = (requests["gpt"].parent / "instructions_gpt.txt").read_text(
        encoding="utf-8"
    )
    assert instructions == evidence_bound_v1_instructions() + _grouped_challenge_note()
    assert "TENTATIVE_SUPPORT" not in instructions
    schema = json.loads(
        (requests["gpt"].parent / "output_schema.json").read_text(encoding="utf-8")
    )
    assert (
        "TENTATIVE_SUPPORT" not in schema["decisions"]["fields"]["evidence_assessment"]
    )
    grok_instructions = (requests["grok"].parent / "instructions_grok.txt").read_text(
        encoding="utf-8"
    )
    assert grok_instructions == instructions
    _assert_queue_prompt_matches(
        requests["gpt"].parent, "gpt", tentative=False, preservation=tmp_path
    )
    _assert_queue_prompt_matches(
        requests["grok"].parent, "grok", tentative=False, preservation=tmp_path
    )
    _deliver(
        controller,
        requests["gpt"],
        choice="CANDIDATE_X",
        assessment="TENTATIVE_SUPPORT",
    )
    with pytest.raises(ReviewOutputRejected, match="TENTATIVE_SUPPORT"):
        controller.accept(BATCH_ID, DOCUMENT_ID, "gpt", stage="challenge")


def test_v1_recovery_does_not_upgrade_the_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "transcription_review_agent.review.controller.EVIDENCE_BOUND_CONTRACT",
        "EVIDENCE_BOUND_V1",
    )
    controller, _comparison, names = _setup(tmp_path)
    request = _requests(controller, [names["word_r1"]])["gpt"]
    target = (
        request.parents[3]
        / json.loads(request.read_text(encoding="utf-8"))["output_relative_path"]
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{", encoding="utf-8")
    with pytest.raises(ReviewOutputRejected):
        controller.accept(BATCH_ID, DOCUMENT_ID, "gpt", stage="challenge")
    controller.recover_invalid_output(
        BATCH_ID, DOCUMENT_ID, "gpt", stage="challenge", round_index=1
    )
    assert _document(controller).challenge_rounds[0].challenge_contract == (
        "EVIDENCE_BOUND_V1"
    )
    instructions = (request.parent / "instructions_gpt.txt").read_text(encoding="utf-8")
    schema = (request.parent / "output_schema.json").read_text(encoding="utf-8")
    assert instructions == evidence_bound_v1_instructions() + _grouped_challenge_note()
    assert "TENTATIVE_SUPPORT" not in instructions
    assert "TENTATIVE_SUPPORT" not in schema
    _assert_queue_prompt_matches(
        request.parent, "gpt", tentative=False, preservation=tmp_path
    )


def _assert_queue_prompt_matches(
    task: Path, provider: str, *, tentative: bool, preservation: Path
) -> None:
    _place_challenge_prompt(
        task,
        provider,
        rf"C:\task\{provider}",
        rf"C:\out\challenge_{provider}.json",
        preservation_dir=preservation / "preservation",
        round_index=1,
    )
    prompt = (task / "prompt.txt").read_text(encoding="utf-8")
    instructions = (task / f"instructions_{provider}.txt").read_text(encoding="utf-8")
    schema = (task / "output_schema.json").read_text(encoding="utf-8")
    assert ("TENTATIVE_SUPPORT" in prompt) is tentative
    assert ("TENTATIVE_SUPPORT" in instructions) is tentative
    assert ("TENTATIVE_SUPPORT" in schema) is tentative
    assert ("TENTATIVE_SUPPORT" in reply_delivery_prompt(prompt, "challenge")) is (
        tentative
    )


def _assert_not_verified(decision: ReconciledDecision) -> None:
    dumped = decision.model_dump(mode="json")
    assert dumped["independently_verified"] is False
    assert dumped["eligible_for_writer_memory"] is False
    assert dumped["eligible_for_publication"] is False
    assert dumped["agreement_is_not_verification"] is True
    assert dumped["remaining_uncertainty"] is True
    for flag in (
        "independently_verified",
        "eligible_for_writer_memory",
        "eligible_for_publication",
    ):
        with pytest.raises(ValidationError):
            ReconciledDecision.model_validate({**dumped, flag: True})
