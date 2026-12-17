"""Durable human transcription decisions for one reviewed document.

This journal is the operator's record. It is not a provider result, not a
challenge reconciliation event, and not a localization annotation. Reading a
case does not write a decision. A decision does not close the challenge,
finalize the review, approve publication, or create learning memory.

The file is ``documents/document_<id>/human_verification/decisions.jsonl``
inside the review workspace. One JSON object per line. Sequence numbers start
at 1 and have no gaps. Replay is the effective state. There is no second
checkpoint.

The current operator is the only writer. Submission takes the review-ledger
lock first, then the journal flock, which is the same order closure and
finalization use. Those operations therefore cannot seal a decision set that
is still changing, and a decision cannot append after the seal is committed.
The journal lock is not a multi-user workflow. A crash can leave a truncated
final line; the
next read then fails and does not treat the file as an empty journal or apply
a partial prefix.

A later challenge round that has been reconciled, or a changed comparison or
reconciliation record, makes existing decisions incompatible. They stay in
the file and are not migrated onto the new evidence. Effective state fails
until a future, explicit migration exists. This module does not migrate them.

Phase 4 can call :class:`HumanVerificationSession` from a local helper. A
static ``file://`` page cannot write this file. Browser ``localStorage`` is
not the ledger.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from transcription_review_agent.bundling.hashing import sha256_bytes, sha256_text
from transcription_review_agent.constants import BATCH_ID_PATTERN, SHA256_PATTERN
from transcription_review_agent.review.errors import ReviewError, ReviewIntegrityError
from transcription_review_agent.review.formatting import complete_alternative_readings
from transcription_review_agent.review.models import (
    CHALLENGEABLE_CATEGORIES,
    ChallengeDecisionCode,
    ComparisonFile,
    Dispute,
    EvidenceAssessment,
    ProviderStatus,
    ReconciledDecision,
    ReconciliationBasis,
    ReconciliationClass,
)
from transcription_review_agent.review.paths import controller_dir, document_root
from transcription_review_agent.review.runtime import (
    ChallengeRoundState,
    DocumentReviewState,
    ProviderRuntime,
    ReviewBatchState,
    ReviewStore,
    challenge_round_failed,
    challenge_round_open,
    find_document,
    round_selection,
)
from transcription_review_agent.review.typography import (
    canonicalize_typography,
    typographic_equivalence,
)

SCHEMA_VERSION: Literal["human-verification-decision-v1"] = (
    "human-verification-decision-v1"
)
DECISION_PROVENANCE: Literal["explicit_human_decision"] = "explicit_human_decision"
ChallengeContractName = Literal["EVIDENCE_BOUND_V1", "EVIDENCE_BOUND_V2"]
DecisionAction = Literal["select_alternative", "supply_reading", "abstain"]
ReviewRequirement = Literal["required", "optional", "technical_equivalence"]
ChallengeEvidenceStatus = Literal[
    "reconciled",
    "partial",
    "failed",
    "terminated",
    "not_selected",
    "unavailable",
    "incomplete",
]
CasePresentation = Literal[
    "ordinary",
    "historical_defective_occurrence",
    "apparatus_recovery",
]
HumanReviewState = Literal[
    "not_reviewed",
    "reading_selected",
    "reading_supplied",
    "reviewed_unresolved",
]
ProviderName = Literal["gpt", "grok"]
Clock = Callable[[], datetime]


class HumanVerificationError(ReviewError):
    """The human verification journal could not complete the request."""


class HumanVerificationRejected(HumanVerificationError):
    """The submission was refused. No decision line was appended."""


class HumanVerificationIntegrityError(HumanVerificationError):
    """Replay cannot establish a reliable effective state.

    Earlier lines are left on disk. They are not returned as the current
    decisions, and they are not discarded.
    """


def _aware_timestamp(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return value


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def human_ledger_path(reviews_dir: Path, batch_id: str, document_id: int) -> Path:
    """Path of the append-only human decision journal for one document."""

    return (
        document_root(reviews_dir, batch_id, document_id)
        / "human_verification"
        / "decisions.jsonl"
    )


def reconciliation_sha256(decision: ReconciledDecision) -> str:
    """Identity of one standing reconciliation record.

    The digest covers that record only. It is how a human decision detects
    that the dispute's reconciliation changed. It is not a new comparison hash.
    """

    payload = decision.model_dump(mode="json")
    if decision.partial_agreements is None:
        payload.pop("partial_agreements", None)
    if decision.other_round_decisions is None:
        payload.pop("other_round_decisions", None)
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return sha256_text(encoded)


def review_requirement(
    dispute: Dispute, decision: ReconciledDecision | None
) -> ReviewRequirement | None:
    """Whether this dispute asks for a human transcription decision.

    ``None`` means the dispute is outside the human queue. Non-substantive
    differences stay outside it. A substantive dispute with no reconciliation
    stays in the queue. Missing Challenge evidence does not accept a reading
    and does not turn a typographic equivalence into a required case.

    Technical equivalence is decided from the raw readings before the stored
    class. The stored class is not rewritten. An automatically supported
    reconciliation stays optional.
    """

    if not dispute.substantive or dispute.category not in CHALLENGEABLE_CATEGORIES:
        return None
    if typographic_equivalence(dispute.gpt_text, dispute.grok_text) is not None:
        return "technical_equivalence"
    if decision is None:
        return "required"
    if decision.result_class == "AUTOMATICALLY_SUPPORTED":
        return "optional"
    return "required"


class BoundChallengeRound(BaseModel):
    """One reconciled challenge round the human decision is bound to."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    round_index: int = Field(ge=1)
    challenge_contract: ChallengeContractName | None = None


class AlternativeProvenance(BaseModel):
    """Where a selectable reading was stored. Text is not the identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal[
        "candidate_x",
        "candidate_y",
        "original_gpt",
        "original_grok",
        "third_gpt",
        "third_grok",
    ]
    providers: list[ProviderName]
    sources: list[str] = Field(min_length=1)


class ReadingAlternative(BaseModel):
    """One selectable reading with a stable id."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alternative_id: str = Field(min_length=1)
    text: str
    provenance: AlternativeProvenance


class ProviderChallengeEvidence(BaseModel):
    """One accepted provider Challenge decision. It is not a reconciliation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderName
    output_sha256: str | None = None
    decision: ChallengeDecisionCode
    third_reading: str | None = None
    visual_evidence: str = Field(min_length=1)
    evidence_assessment: EvidenceAssessment | None = None


class EvidenceCase(BaseModel):
    """Immutable dispute evidence prepared for a later human decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dispute_id: str
    page_id: str
    category: str
    requirement: ReviewRequirement
    adjudicable: bool
    challenge_evidence_status: ChallengeEvidenceStatus = "reconciled"
    provider_challenge_evidence: list[ProviderChallengeEvidence] = Field(
        default_factory=list
    )
    historical_result_class: ReconciliationClass | None
    historical_basis: ReconciliationBasis | None
    historical_decision: ChallengeDecisionCode | None
    historical_selected_reading: str | None
    comparison_sha256: str = Field(pattern=SHA256_PATTERN)
    reconciliation_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    source_bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    challenge_round_index: int | None = Field(default=None, ge=1)
    challenge_contract: ChallengeContractName | None
    gpt_text: str
    grok_text: str
    complete_readings: dict[str, str | None]
    alternatives: list[ReadingAlternative]
    model_selected_reading: str | None
    model_selected_alternative_ids: list[str]
    partial_agreements_present: bool
    gpt_evidence_assessment: EvidenceAssessment | None
    grok_evidence_assessment: EvidenceAssessment | None
    canonical_reading: str | None
    presentation: CasePresentation = "ordinary"
    recovery_subject_id: str = ""
    historical_dependency_id: str = ""


class HumanReviewEvidence(BaseModel):
    """Read-only review context for one document. Loading it writes nothing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_id: str = Field(pattern=BATCH_ID_PATTERN)
    document_id: int = Field(ge=1)
    source_bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    comparison_sha256: str = Field(pattern=SHA256_PATTERN)
    challenge_round_index: int | None = Field(default=None, ge=1)
    challenge_contract: ChallengeContractName | None
    challenge_rounds: list[BoundChallengeRound] = Field(default_factory=list)
    cases: list[EvidenceCase]
    unchallenged_substantive_ids: list[str]


class HumanDecisionSubmission(BaseModel):
    """One operator action. Empty text is not an action by itself."""

    model_config = ConfigDict(extra="forbid")

    submission_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
    dispute_id: str = Field(min_length=1)
    action: DecisionAction
    alternative_id: str | None = None
    human_text: str | None = None
    empty_reading: bool = False
    revision_of: int | None = Field(default=None, ge=1)
    expected_comparison_sha256: str = Field(pattern=SHA256_PATTERN)
    expected_reconciliation_sha256: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    expected_source_bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    expected_challenge_round_index: int | None = Field(default=None, ge=1)
    expected_challenge_contract: ChallengeContractName | None

    @model_validator(mode="after")
    def _action_fields(self) -> HumanDecisionSubmission:
        if self.action == "abstain":
            if (
                self.alternative_id is not None
                or self.human_text is not None
                or self.empty_reading
            ):
                raise ValueError("abstention does not include a reading")
            return self
        if self.action == "select_alternative":
            if self.alternative_id is None or self.alternative_id == "":
                raise ValueError("select_alternative requires an alternative_id")
            if self.human_text is not None or self.empty_reading:
                raise ValueError("select_alternative does not take human-entered text")
            return self
        if self.alternative_id is not None:
            raise ValueError("supply_reading does not select an alternative")
        if self.empty_reading:
            if self.human_text not in (None, ""):
                raise ValueError("an intentional empty reading has no characters")
            return self
        if self.human_text is None or self.human_text == "":
            raise ValueError(
                "supply_reading requires human text or an explicit empty reading"
            )
        return self


class HumanDecisionEvent(BaseModel):
    """One appended human decision. A later revision is a new event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["human-verification-decision-v1"] = SCHEMA_VERSION
    sequence: int = Field(ge=1)
    submission_id: str = Field(min_length=1)
    occurred_at: datetime
    batch_id: str = Field(pattern=BATCH_ID_PATTERN)
    document_id: int = Field(ge=1)
    source_bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    dispute_id: str = Field(min_length=1)
    comparison_sha256: str = Field(pattern=SHA256_PATTERN)
    reconciliation_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    challenge_round_index: int | None = Field(default=None, ge=1)
    challenge_contract: ChallengeContractName | None
    challenge_rounds: list[BoundChallengeRound] = Field(default_factory=list)
    action: DecisionAction
    alternative_id: str | None = None
    selected_text: str | None = None
    alternative_provenance: AlternativeProvenance | None = None
    human_text: str | None = None
    empty_reading: bool = False
    canonical_human_text: str | None = None
    revision_of: int | None = Field(default=None, ge=1)
    decision_provenance: Literal["explicit_human_decision"] = DECISION_PROVENANCE
    publication_approved: Literal[False] = False
    learning_eligible: Literal[False] = False
    closes_challenge: Literal[False] = False
    finalizes_review: Literal[False] = False

    @field_validator("occurred_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return _aware_timestamp(value)

    @model_validator(mode="after")
    def _reading_matches_action(self) -> HumanDecisionEvent:
        if self.action == "abstain":
            if (
                self.alternative_id is not None
                or self.selected_text is not None
                or self.alternative_provenance is not None
                or self.human_text is not None
                or self.empty_reading
                or self.canonical_human_text is not None
            ):
                raise ValueError("abstention must not carry a reading")
            return self
        if self.action == "select_alternative":
            if (
                self.alternative_id is None
                or self.selected_text is None
                or self.alternative_provenance is None
                or self.human_text is not None
                or self.empty_reading
                or self.canonical_human_text is not None
            ):
                raise ValueError("a selected alternative must carry its identity")
            return self
        if self.empty_reading:
            if self.human_text != "" or self.canonical_human_text != "":
                raise ValueError("an intentional empty reading is an empty string")
        elif self.human_text is None or self.human_text == "":
            raise ValueError("a supplied reading needs text")
        elif self.canonical_human_text != canonicalize_typography(self.human_text):
            raise ValueError("canonical human text does not match the entered text")
        if self.alternative_id is not None or self.selected_text is not None:
            raise ValueError("a supplied reading does not select an alternative")
        if self.alternative_provenance is not None:
            raise ValueError("a supplied reading has no alternative provenance")
        return self


class EffectiveHumanDecision(BaseModel):
    """Latest human decision for one dispute. Missing disputes are not abstentions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dispute_id: str
    sequence: int = Field(ge=1)
    submission_id: str
    occurred_at: datetime
    action: DecisionAction
    review_state: Literal["reading_selected", "reading_supplied", "reviewed_unresolved"]
    alternative_id: str | None
    selected_text: str | None
    alternative_provenance: AlternativeProvenance | None
    human_text: str | None
    empty_reading: bool
    canonical_human_text: str | None
    revision_of: int | None
    decision_provenance: Literal["explicit_human_decision"]
    requirement: Literal["required", "optional"]
    historical_result_class: ReconciliationClass | None
    historical_selected_reading: str | None
    blocks_model_fallback: bool
    publication_approved: Literal[False] = False
    learning_eligible: Literal[False] = False
    closes_challenge: Literal[False] = False
    finalizes_review: Literal[False] = False

    @field_validator("occurred_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return _aware_timestamp(value)


class ReviewedCase(BaseModel):
    """One queue case plus the effective human state, if a decision exists."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case: EvidenceCase
    review_state: HumanReviewState
    effective_sequence: int | None = None


class ReviewProgress(BaseModel):
    """Inspection progress. Completing it does not verify the transcription."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    required_count: int = Field(ge=0)
    required_reviewed: int = Field(ge=0)
    required_unreviewed: int = Field(ge=0)
    required_abstentions: int = Field(ge=0)
    required_with_reading: int = Field(ge=0)
    abstention_count: int = Field(ge=0)
    optional_count: int = Field(ge=0)
    optional_with_decision: int = Field(ge=0)
    optional_unreviewed: int = Field(ge=0)
    optional_abstentions: int = Field(ge=0)
    technical_equivalence_count: int = Field(ge=0)
    unresolved_historical_dependencies: int = Field(default=0, ge=0)
    required_inspection_complete: bool


def _providers_matching(text: str, gpt_text: str, grok_text: str) -> list[ProviderName]:
    providers: list[ProviderName] = []
    if text == gpt_text:
        providers.append("gpt")
    if text == grok_text:
        providers.append("grok")
    return providers


def _candidate_sources(slot: str, providers: Sequence[ProviderName]) -> list[str]:
    sources = [f"reconciliation.{slot}"]
    if "gpt" in providers:
        sources.append("comparison.gpt_text")
    if "grok" in providers:
        sources.append("comparison.grok_text")
    return sources


def build_reading_alternatives(
    dispute: Dispute, decision: ReconciledDecision | None = None
) -> list[ReadingAlternative]:
    """Selectable readings, including ones a diplomatic preview can hide.

    Candidate X is not assumed to be GPT. A provider is attached when that
    candidate's stored text is the same string as that provider's comparison
    reading. A challenge third reading keeps its own id even when the text
    matches a candidate. Two thirds with the same text stay ``third:gpt`` and
    ``third:grok``. Without a reconciliation record, the only alternatives are
    the comparison readings.
    """

    if decision is None:
        return _comparison_alternatives(dispute)
    readings = complete_alternative_readings(dispute, decision)
    gpt_text = readings["gpt_text"]
    grok_text = readings["grok_text"]
    if not isinstance(gpt_text, str) or not isinstance(grok_text, str):
        raise HumanVerificationIntegrityError("comparison readings are missing")
    alternatives: list[ReadingAlternative] = []
    seen: set[str] = set()

    def add(
        alternative_id: str,
        text: str,
        role: Literal[
            "candidate_x",
            "candidate_y",
            "original_gpt",
            "original_grok",
            "third_gpt",
            "third_grok",
        ],
        providers: Sequence[ProviderName],
        sources: Sequence[str],
    ) -> None:
        if alternative_id in seen:
            raise HumanVerificationIntegrityError(
                f"duplicate alternative id {alternative_id}"
            )
        seen.add(alternative_id)
        alternatives.append(
            ReadingAlternative(
                alternative_id=alternative_id,
                text=text,
                provenance=AlternativeProvenance(
                    role=role,
                    providers=list(providers),
                    sources=list(sources),
                ),
            )
        )

    candidate_x = readings["candidate_x_text"]
    candidate_y = readings["candidate_y_text"]
    if isinstance(candidate_x, str):
        providers = _providers_matching(candidate_x, gpt_text, grok_text)
        add(
            "candidate_x",
            candidate_x,
            "candidate_x",
            providers,
            _candidate_sources("candidate_x_text", providers),
        )
    if isinstance(candidate_y, str):
        providers = _providers_matching(candidate_y, gpt_text, grok_text)
        add(
            "candidate_y",
            candidate_y,
            "candidate_y",
            providers,
            _candidate_sources("candidate_y_text", providers),
        )
    gpt_represented = isinstance(candidate_x, str) and candidate_x == gpt_text
    gpt_represented = gpt_represented or (
        isinstance(candidate_y, str) and candidate_y == gpt_text
    )
    grok_represented = isinstance(candidate_x, str) and candidate_x == grok_text
    grok_represented = grok_represented or (
        isinstance(candidate_y, str) and candidate_y == grok_text
    )
    if not gpt_represented:
        add("original:gpt", gpt_text, "original_gpt", ["gpt"], ["comparison.gpt_text"])
    if not grok_represented:
        add(
            "original:grok",
            grok_text,
            "original_grok",
            ["grok"],
            ["comparison.grok_text"],
        )
    gpt_third = readings["gpt_third_reading"]
    grok_third = readings["grok_third_reading"]
    if isinstance(gpt_third, str):
        add(
            "third:gpt",
            gpt_third,
            "third_gpt",
            ["gpt"],
            ["reconciliation.gpt_third_reading"],
        )
    if isinstance(grok_third, str):
        add(
            "third:grok",
            grok_third,
            "third_grok",
            ["grok"],
            ["reconciliation.grok_third_reading"],
        )
    return alternatives


def model_selected_alternative_ids(
    decision: ReconciledDecision, alternatives: Sequence[ReadingAlternative]
) -> list[str]:
    """Ids the stored model decision names. Text equality is not a search."""

    if (
        decision.result_class != "AUTOMATICALLY_SUPPORTED"
        or decision.selected_reading is None
    ):
        return []
    by_id = {item.alternative_id: item for item in alternatives}
    if decision.decision == "CANDIDATE_X":
        chosen = by_id.get("candidate_x")
        if chosen is not None and chosen.text == decision.selected_reading:
            return ["candidate_x"]
        return []
    if decision.decision == "CANDIDATE_Y":
        chosen = by_id.get("candidate_y")
        if chosen is not None and chosen.text == decision.selected_reading:
            return ["candidate_y"]
        return []
    if decision.decision == "THIRD_READING":
        found: list[str] = []
        for alternative_id in ("third:gpt", "third:grok"):
            chosen = by_id.get(alternative_id)
            if chosen is not None and chosen.text == decision.selected_reading:
                found.append(alternative_id)
        return found
    return []


def _comparison_alternatives(dispute: Dispute) -> list[ReadingAlternative]:
    """Comparison readings only. No Challenge third reading is invented."""

    alternatives: list[ReadingAlternative] = []
    seen: set[str] = set()

    def add(
        alternative_id: str,
        text: str,
        role: Literal["candidate_x", "candidate_y", "original_gpt", "original_grok"],
        providers: Sequence[ProviderName],
        sources: Sequence[str],
    ) -> None:
        if alternative_id in seen:
            raise HumanVerificationIntegrityError(
                f"duplicate alternative id {alternative_id}"
            )
        seen.add(alternative_id)
        alternatives.append(
            ReadingAlternative(
                alternative_id=alternative_id,
                text=text,
                provenance=AlternativeProvenance(
                    role=role,
                    providers=list(providers),
                    sources=list(sources),
                ),
            )
        )

    add(
        "candidate_x",
        dispute.gpt_text,
        "candidate_x",
        _providers_matching(dispute.gpt_text, dispute.gpt_text, dispute.grok_text),
        ["comparison.gpt_text"],
    )
    add(
        "candidate_y",
        dispute.grok_text,
        "candidate_y",
        _providers_matching(dispute.grok_text, dispute.gpt_text, dispute.grok_text),
        ["comparison.grok_text"],
    )
    return alternatives


def _bound_rounds(rounds: Sequence[ChallengeRoundState]) -> list[BoundChallengeRound]:
    """Rounds a human decision is bound to.

    A reconciled round keeps the previous binding: later unreconciled rounds
    are visible as evidence status and do not rewrite that identity. When
    nothing has reconciled, the recorded rounds are the binding, including a
    failed or still-open round. No round is invented.
    """

    ordered = sorted(rounds, key=lambda item: item.round_index)
    if len({item.round_index for item in ordered}) != len(ordered):
        raise HumanVerificationIntegrityError("challenge rounds are duplicated")
    reconciled = [item for item in ordered if item.reconciled]
    bound = reconciled or ordered
    return [
        BoundChallengeRound(
            round_index=item.round_index,
            challenge_contract=item.challenge_contract,
        )
        for item in bound
    ]


def _challenge_failure_kinds(
    reviews_dir: Path, batch_id: str
) -> dict[tuple[str, int], str]:
    """Latest Challenge failure kind for each provider and round.

    A missing ledger does not invent a termination. An unreadable ledger
    fails closed.
    """

    path = controller_dir(reviews_dir, batch_id) / "ledger.jsonl"
    if not path.exists():
        return {}
    if path.is_symlink() or not path.is_file():
        raise HumanVerificationIntegrityError("review ledger is not a regular file")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HumanVerificationIntegrityError("review ledger is not readable") from exc
    kinds: dict[tuple[str, int], str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HumanVerificationIntegrityError(
                "review ledger entry is not JSON"
            ) from exc
        if not isinstance(item, dict) or item.get("event_type") != "provider_failure":
            continue
        if item.get("stage") != "challenge":
            continue
        provider = item.get("provider")
        round_index = item.get("round_index")
        kind = item.get("kind")
        if not isinstance(provider, str) or not isinstance(round_index, int):
            continue
        if not isinstance(kind, str):
            continue
        kinds[(provider, round_index)] = kind
    return kinds


def _provider_challenge_evidence(
    provider: ProviderRuntime, dispute_id: str
) -> ProviderChallengeEvidence | None:
    if provider.status is not ProviderStatus.SUCCEEDED:
        return None
    match = next(
        (
            item
            for item in provider.challenge_decisions
            if item.dispute_id == dispute_id
        ),
        None,
    )
    if match is None:
        return None
    return ProviderChallengeEvidence(
        provider=provider.provider,
        output_sha256=provider.output_sha256,
        decision=match.decision,
        third_reading=match.third_reading,
        visual_evidence=match.visual_evidence,
        evidence_assessment=match.evidence_assessment,
    )


def _terminated_only(
    challenge: ChallengeRoundState, failure_kinds: dict[tuple[str, int], str]
) -> bool:
    if not challenge.providers:
        return False
    if any(item.status is not ProviderStatus.FAILED for item in challenge.providers):
        return False
    return all(
        failure_kinds.get((item.provider, challenge.round_index))
        == "operator_terminated"
        for item in challenge.providers
    )


def _unreconciled_status(
    document: DocumentReviewState,
    dispute_id: str,
    failure_kinds: dict[tuple[str, int], str],
) -> tuple[ChallengeEvidenceStatus, list[ProviderChallengeEvidence]]:
    if not document.challenge_rounds:
        return "unavailable", []
    selected = [
        item
        for item in document.challenge_rounds
        if dispute_id in round_selection(document, item.round_index)
    ]
    if not selected:
        return "not_selected", []
    latest = selected[-1]
    accepted = [
        item
        for item in (
            _provider_challenge_evidence(provider, dispute_id)
            for provider in latest.providers
        )
        if item is not None
    ]
    if accepted:
        return "partial", accepted
    if challenge_round_open(latest):
        return "incomplete", []
    if _terminated_only(latest, failure_kinds):
        return "terminated", []
    if challenge_round_failed(latest):
        return "failed", []
    return "incomplete", []


def _unreconciled_case(
    dispute: Dispute,
    document: DocumentReviewState,
    *,
    comparison_sha256: str,
    rounds: Sequence[BoundChallengeRound],
    failure_kinds: dict[tuple[str, int], str],
) -> EvidenceCase:
    requirement = review_requirement(dispute, None)
    if requirement is None:
        raise HumanVerificationIntegrityError(
            f"{dispute.dispute_id} is not a human-review case"
        )
    status, accepted = _unreconciled_status(document, dispute.dispute_id, failure_kinds)
    alternatives = build_reading_alternatives(dispute, None)
    equivalence = typographic_equivalence(dispute.gpt_text, dispute.grok_text)
    latest = rounds[-1] if rounds else None
    return EvidenceCase(
        dispute_id=dispute.dispute_id,
        page_id=dispute.page_id,
        category=dispute.category.value,
        requirement=requirement,
        adjudicable=requirement != "technical_equivalence",
        challenge_evidence_status=status,
        provider_challenge_evidence=accepted,
        historical_result_class=None,
        historical_basis=None,
        historical_decision=None,
        historical_selected_reading=None,
        comparison_sha256=comparison_sha256,
        reconciliation_sha256=None,
        source_bundle_sha256=document.source_bundle_sha256,
        challenge_round_index=None if latest is None else latest.round_index,
        challenge_contract=None if latest is None else latest.challenge_contract,
        gpt_text=dispute.gpt_text,
        grok_text=dispute.grok_text,
        complete_readings=complete_alternative_readings(dispute, None),
        alternatives=alternatives,
        model_selected_reading=None,
        model_selected_alternative_ids=[],
        partial_agreements_present=False,
        gpt_evidence_assessment=None,
        grok_evidence_assessment=None,
        canonical_reading=None
        if equivalence is None
        else equivalence.canonical_reading,
    )


def _evidence_case(
    dispute: Dispute,
    decision: ReconciledDecision,
    *,
    comparison_sha256: str,
    source_bundle_sha256: str,
    rounds: Sequence[BoundChallengeRound],
) -> EvidenceCase:
    requirement = review_requirement(dispute, decision)
    if requirement is None:
        raise HumanVerificationIntegrityError(
            f"{dispute.dispute_id} is not a human-review case"
        )
    alternatives = build_reading_alternatives(dispute, decision)
    equivalence = typographic_equivalence(dispute.gpt_text, dispute.grok_text)
    latest = rounds[-1] if rounds else None
    return EvidenceCase(
        dispute_id=dispute.dispute_id,
        page_id=dispute.page_id,
        category=dispute.category.value,
        requirement=requirement,
        adjudicable=requirement != "technical_equivalence",
        challenge_evidence_status="reconciled",
        historical_result_class=decision.result_class,
        historical_basis=decision.basis,
        historical_decision=decision.decision,
        historical_selected_reading=decision.selected_reading,
        comparison_sha256=comparison_sha256,
        reconciliation_sha256=reconciliation_sha256(decision),
        source_bundle_sha256=source_bundle_sha256,
        challenge_round_index=None if latest is None else latest.round_index,
        challenge_contract=None if latest is None else latest.challenge_contract,
        gpt_text=dispute.gpt_text,
        grok_text=dispute.grok_text,
        complete_readings=complete_alternative_readings(dispute, decision),
        alternatives=alternatives,
        model_selected_reading=decision.selected_reading,
        model_selected_alternative_ids=model_selected_alternative_ids(
            decision, alternatives
        ),
        partial_agreements_present=bool(decision.partial_agreements),
        gpt_evidence_assessment=decision.gpt_evidence_assessment,
        grok_evidence_assessment=decision.grok_evidence_assessment,
        canonical_reading=None
        if equivalence is None
        else equivalence.canonical_reading,
    )


def load_human_review_evidence(
    reviews_dir: Path, batch_id: str, document_id: int
) -> HumanReviewEvidence:
    """Load comparison and controller state without replaying or writing them.

    ``ReviewStore.load`` is not used. That method can rewrite a checkpoint
    when the provider ledger is ahead of it. This loader only reads.
    """

    comparison_path = (
        document_root(reviews_dir, batch_id, document_id)
        / "comparison"
        / "comparison.json"
    )
    state_path = controller_dir(reviews_dir, batch_id) / "state.json"
    try:
        comparison_bytes = comparison_path.read_bytes()
    except OSError as exc:
        raise HumanVerificationIntegrityError(
            "comparison artifact is not readable"
        ) from exc
    comparison_sha = sha256_bytes(comparison_bytes)
    try:
        comparison = ComparisonFile.model_validate_json(comparison_bytes)
    except ValueError as exc:
        raise HumanVerificationIntegrityError(
            "comparison artifact does not match the schema"
        ) from exc
    try:
        state = ReviewBatchState.model_validate_json(
            state_path.read_text(encoding="utf-8")
        )
    except OSError as exc:
        raise HumanVerificationIntegrityError(
            "review checkpoint is not readable"
        ) from exc
    except ValueError as exc:
        raise HumanVerificationIntegrityError(
            "review checkpoint does not match the schema"
        ) from exc
    if state.batch_id != batch_id:
        raise HumanVerificationIntegrityError(
            "review checkpoint is for a different batch"
        )
    try:
        document = find_document(state, document_id)
    except ReviewIntegrityError as exc:
        raise HumanVerificationIntegrityError(str(exc)) from exc
    _require_comparison_binding(document, comparison, comparison_sha, batch_id)
    rounds = _bound_rounds(document.challenge_rounds)
    decisions = _decisions_by_id(document)
    disputes = {item.dispute_id: item for item in comparison.disputes}
    if len(disputes) != len(comparison.disputes):
        raise HumanVerificationIntegrityError("comparison dispute ids are duplicated")
    kinds = _challenge_failure_kinds(reviews_dir, batch_id)
    cases: list[EvidenceCase] = []
    unchallenged: list[str] = []
    for dispute in comparison.disputes:
        decision = decisions.get(dispute.dispute_id)
        if review_requirement(dispute, decision) is None:
            continue
        if decision is None:
            cases.append(
                _unreconciled_case(
                    dispute,
                    document,
                    comparison_sha256=comparison_sha,
                    rounds=rounds,
                    failure_kinds=kinds,
                )
            )
            continue
        cases.append(
            _evidence_case(
                dispute,
                decision,
                comparison_sha256=comparison_sha,
                source_bundle_sha256=document.source_bundle_sha256,
                rounds=rounds,
            )
        )
    latest = rounds[-1] if rounds else None
    return HumanReviewEvidence(
        batch_id=batch_id,
        document_id=document_id,
        source_bundle_sha256=document.source_bundle_sha256,
        comparison_sha256=comparison_sha,
        challenge_round_index=None if latest is None else latest.round_index,
        challenge_contract=None if latest is None else latest.challenge_contract,
        challenge_rounds=rounds,
        cases=cases,
        unchallenged_substantive_ids=unchallenged,
    )


def _require_comparison_binding(
    document: DocumentReviewState,
    comparison: ComparisonFile,
    comparison_sha: str,
    batch_id: str,
) -> None:
    if document.comparison_sha256 != comparison_sha:
        raise HumanVerificationIntegrityError(
            "comparison file does not match the recorded comparison"
        )
    if (
        comparison.batch_id != batch_id
        or comparison.document_id != document.document_id
    ):
        raise HumanVerificationIntegrityError(
            "comparison artifact is for a different document"
        )
    if comparison.source_bundle_sha256 != document.source_bundle_sha256:
        raise HumanVerificationIntegrityError(
            "comparison source bundle does not match the review"
        )


def _decisions_by_id(document: DocumentReviewState) -> dict[str, ReconciledDecision]:
    decisions: dict[str, ReconciledDecision] = {}
    for item in document.reconciled_decisions:
        if item.dispute_id in decisions:
            raise HumanVerificationIntegrityError(
                f"reconciliation lists {item.dispute_id} more than once"
            )
        decisions[item.dispute_id] = item
    return decisions


def _dump_event(event: HumanDecisionEvent) -> dict[str, object]:
    return event.model_dump(mode="json")


def _review_state_for(
    event: HumanDecisionEvent,
) -> Literal["reading_selected", "reading_supplied", "reviewed_unresolved"]:
    if event.action == "abstain":
        return "reviewed_unresolved"
    if event.action == "supply_reading":
        return "reading_supplied"
    return "reading_selected"


def _validate_journal(
    events: Sequence[HumanDecisionEvent], *, batch_id: str, document_id: int
) -> None:
    seen_ids: set[str] = set()
    previous: dict[str, HumanDecisionEvent] = {}
    for event in events:
        if event.batch_id != batch_id or event.document_id != document_id:
            raise HumanVerificationIntegrityError(
                "human verification ledger contains another document"
            )
        if event.submission_id in seen_ids:
            raise HumanVerificationIntegrityError(
                f"duplicate submission {event.submission_id} was not applied"
            )
        seen_ids.add(event.submission_id)
        prior = previous.get(event.dispute_id)
        expected_revision = None if prior is None else prior.sequence
        if event.revision_of != expected_revision:
            raise HumanVerificationIntegrityError(
                f"revision chain for {event.dispute_id} is not continuous; "
                "earlier records were not applied"
            )
        previous[event.dispute_id] = event


class HumanDecisionLedger:
    """Append-only JSONL journal for one document's human decisions.

    Readers and writers take the file lock. A missing file is an empty
    journal and is not created by a read. An empty file is also empty.
    Any truncated, duplicate, or out-of-order content fails the whole read.
    """

    def __init__(
        self,
        path: Path,
        *,
        batch_id: str,
        document_id: int,
        clock: Clock | None = None,
    ) -> None:
        self.path = path
        self.batch_id = batch_id
        self.document_id = document_id
        self._clock = _utc_now if clock is None else clock

    def read(self) -> list[HumanDecisionEvent]:
        if not self.path.exists():
            return []
        with self._lock(exclusive=False):
            return self._parse(self.path.read_bytes())

    def commit(
        self,
        interpret: Callable[[Sequence[HumanDecisionEvent]], HumanDecisionEvent],
    ) -> HumanDecisionEvent:
        """Append the event ``interpret`` returns, or return an existing one.

        ``interpret`` may refuse the submission. A refusal writes nothing.
        A matching ``submission_id`` must return the stored event.
        """

        existed = self.path.exists()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HumanVerificationError(
                "human verification ledger could not be opened"
            ) from exc
        with self._lock(exclusive=True):
            raw = self.path.read_bytes()
            try:
                events = self._parse(raw)
                event = interpret(events)
            except (HumanVerificationRejected, HumanVerificationIntegrityError):
                self._remove_unused_file(existed)
                raise
            stored = next(
                (item for item in events if item.submission_id == event.submission_id),
                None,
            )
            if stored is not None:
                if stored != event:
                    self._remove_unused_file(existed)
                    raise HumanVerificationRejected(
                        "submission_id was already recorded with a different decision"
                    )
                self._remove_unused_file(existed)
                return stored
            if event.sequence != len(events) + 1:
                self._remove_unused_file(existed)
                raise HumanVerificationIntegrityError(
                    "human decision sequence is not the next line"
                )
            _validate_journal(
                [*events, event],
                batch_id=self.batch_id,
                document_id=self.document_id,
            )
            line = json.dumps(
                _dump_event(event),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            payload = (line + "\n").encode("utf-8")
            fd = os.open(self.path, os.O_APPEND | os.O_WRONLY, 0o644)
            try:
                try:
                    os.write(fd, payload)
                    os.fsync(fd)
                except OSError as exc:
                    raise HumanVerificationError(
                        "human verification ledger could not be written"
                    ) from exc
            finally:
                os.close(fd)
            return event

    def _remove_unused_file(self, existed: bool) -> None:
        if existed or not self.path.exists():
            return
        if self.path.stat().st_size == 0:
            self.path.unlink()

    def _parse(self, raw: bytes) -> list[HumanDecisionEvent]:
        if raw == b"":
            return []
        try:
            text = raw.decode("utf-8")
        except UnicodeError as exc:
            raise HumanVerificationIntegrityError(
                "human verification ledger is not valid UTF-8; "
                "earlier records were not applied"
            ) from exc
        if not text.endswith("\n"):
            raise HumanVerificationIntegrityError(
                "human verification ledger is truncated; earlier records were not applied"
            )
        events: list[HumanDecisionEvent] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if line == "":
                raise HumanVerificationIntegrityError(
                    f"blank human verification line {line_number}; "
                    "earlier records were not applied"
                )
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise HumanVerificationIntegrityError(
                    f"human verification line {line_number} is not JSON; "
                    "earlier records were not applied"
                ) from exc
            if not isinstance(payload, dict):
                raise HumanVerificationIntegrityError(
                    f"human verification line {line_number} is not an object; "
                    "earlier records were not applied"
                )
            try:
                event = HumanDecisionEvent.model_validate(payload)
            except ValueError as exc:
                raise HumanVerificationIntegrityError(
                    f"human verification line {line_number} does not match the schema; "
                    "earlier records were not applied"
                ) from exc
            if event.sequence != line_number:
                raise HumanVerificationIntegrityError(
                    f"human verification sequence {event.sequence} is not contiguous; "
                    "earlier records were not applied"
                )
            events.append(event)
        _validate_journal(events, batch_id=self.batch_id, document_id=self.document_id)
        return events

    @contextmanager
    def _lock(self, *, exclusive: bool):
        flags = os.O_RDWR | os.O_CREAT if exclusive else os.O_RDWR
        try:
            descriptor = os.open(self.path, flags, 0o644)
        except OSError as exc:
            raise HumanVerificationError(
                "human verification ledger could not be opened"
            ) from exc
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            yield descriptor
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)


def _same_submission(
    stored: HumanDecisionEvent,
    submission: HumanDecisionSubmission,
    *,
    selected_text: str | None,
    human_text: str | None,
) -> bool:
    return (
        stored.dispute_id == submission.dispute_id
        and stored.action == submission.action
        and stored.alternative_id == submission.alternative_id
        and stored.selected_text == selected_text
        and stored.human_text == human_text
        and stored.empty_reading == submission.empty_reading
        and stored.revision_of == submission.revision_of
        and stored.comparison_sha256 == submission.expected_comparison_sha256
        and stored.reconciliation_sha256 == submission.expected_reconciliation_sha256
        and stored.source_bundle_sha256 == submission.expected_source_bundle_sha256
        and stored.challenge_round_index == submission.expected_challenge_round_index
        and stored.challenge_contract == submission.expected_challenge_contract
    )


class HumanVerificationSession:
    """Application interface a later viewer can call. It does not render HTML.

    Opening a session reads evidence and does not create the journal. Submit
    is the only method that appends. Closing the object commits nothing extra;
    a new session on the same path resumes from the file.
    """

    def __init__(
        self,
        reviews_dir: Path,
        batch_id: str,
        document_id: int,
        *,
        clock: Clock | None = None,
    ) -> None:
        self.reviews_dir = reviews_dir
        self.evidence = load_human_review_evidence(reviews_dir, batch_id, document_id)
        from transcription_review_agent.review.historical_apparatus_recovery import (
            apply_historical_recovery,
        )

        self.evidence = apply_historical_recovery(reviews_dir, self.evidence)
        self._clock = _utc_now if clock is None else clock
        self.ledger = HumanDecisionLedger(
            human_ledger_path(reviews_dir, batch_id, document_id),
            batch_id=batch_id,
            document_id=document_id,
            clock=self._clock,
        )

    @classmethod
    def open(
        cls,
        reviews_dir: Path,
        batch_id: str,
        document_id: int,
        *,
        clock: Clock | None = None,
    ) -> HumanVerificationSession:
        """Resume whatever decisions are already in the journal."""

        return cls(reviews_dir, batch_id, document_id, clock=clock)

    def alternatives(self, dispute_id: str) -> list[ReadingAlternative]:
        """Complete selectable readings. This does not record a decision."""

        return list(self._require_case(dispute_id).alternatives)

    def history(self, dispute_id: str) -> list[HumanDecisionEvent]:
        """Every stored revision, oldest first. This does not check freshness.

        A structurally valid journal can still be incompatible with the
        current evidence. Use :meth:`effective_decisions` for the current
        state. That method fails closed when the binding does not match.
        """

        if dispute_id == "":
            raise HumanVerificationRejected("unknown dispute")
        return [event for event in self.ledger.read() if event.dispute_id == dispute_id]

    def effective_decisions(self) -> dict[str, EffectiveHumanDecision]:
        """Latest decision for each dispute. An empty journal returns an empty map.

        A missing dispute key means unreviewed, not abstained. A corrupt or
        incompatible journal raises and returns nothing.
        """

        events = self.ledger.read()
        self._require_current(events)
        latest: dict[str, HumanDecisionEvent] = {}
        for event in events:
            latest[event.dispute_id] = event
        rendered: dict[str, EffectiveHumanDecision] = {}
        for dispute_id, event in latest.items():
            case = self._case(dispute_id)
            if case is None or not case.adjudicable:
                raise HumanVerificationIntegrityError(
                    f"recorded decision {dispute_id} is not applicable to the "
                    "current evidence; earlier records were not applied"
                )
            if case.requirement == "required":
                requirement: Literal["required", "optional"] = "required"
            elif case.requirement == "optional":
                requirement = "optional"
            else:
                raise HumanVerificationIntegrityError(
                    f"recorded decision {dispute_id} is not applicable to the "
                    "current evidence; earlier records were not applied"
                )
            rendered[dispute_id] = EffectiveHumanDecision(
                dispute_id=dispute_id,
                sequence=event.sequence,
                submission_id=event.submission_id,
                occurred_at=event.occurred_at,
                action=event.action,
                review_state=_review_state_for(event),
                alternative_id=event.alternative_id,
                selected_text=event.selected_text,
                alternative_provenance=event.alternative_provenance,
                human_text=event.human_text,
                empty_reading=event.empty_reading,
                canonical_human_text=event.canonical_human_text,
                revision_of=event.revision_of,
                decision_provenance=event.decision_provenance,
                requirement=requirement,
                historical_result_class=case.historical_result_class,
                historical_selected_reading=case.historical_selected_reading,
                blocks_model_fallback=event.action == "abstain",
                publication_approved=False,
                learning_eligible=False,
                closes_challenge=False,
                finalizes_review=False,
            )
        return rendered

    def cases(self) -> list[ReviewedCase]:
        """Queue in comparison order, including technical equivalences.

        Technical equivalences are listed so a viewer can show the canonical
        reading. They are not adjudicable. No decision is written.
        """

        decisions = self.effective_decisions()
        reviewed: list[ReviewedCase] = []
        for case in self.evidence.cases:
            decision = decisions.get(case.dispute_id)
            if decision is None:
                state: HumanReviewState = "not_reviewed"
                sequence = None
            else:
                state = decision.review_state
                sequence = decision.sequence
            reviewed.append(
                ReviewedCase(case=case, review_state=state, effective_sequence=sequence)
            )
        return reviewed

    def progress(self) -> ReviewProgress:
        """Required inspection is independent of optional cases.

        An abstention counts as reviewed and stays unresolved. Completing
        required inspection does not mean the transcription is verified.
        """

        required = optional = technical = historical_dependencies = 0
        required_reviewed = required_abstentions = required_with_reading = 0
        optional_with = optional_abstentions = abstentions = 0
        for item in self.cases():
            if item.case.presentation == "historical_defective_occurrence":
                historical_dependencies += 1
                continue
            if item.case.requirement == "technical_equivalence":
                technical += 1
                continue
            reviewed = item.review_state != "not_reviewed"
            abstained = item.review_state == "reviewed_unresolved"
            if item.case.requirement == "required":
                required += 1
                if reviewed:
                    required_reviewed += 1
                if abstained:
                    required_abstentions += 1
                    abstentions += 1
                elif reviewed:
                    required_with_reading += 1
            else:
                optional += 1
                if reviewed:
                    optional_with += 1
                if abstained:
                    optional_abstentions += 1
                    abstentions += 1
        return ReviewProgress(
            required_count=required,
            required_reviewed=required_reviewed,
            required_unreviewed=required - required_reviewed,
            required_abstentions=required_abstentions,
            required_with_reading=required_with_reading,
            abstention_count=abstentions,
            optional_count=optional,
            optional_with_decision=optional_with,
            optional_unreviewed=optional - optional_with,
            optional_abstentions=optional_abstentions,
            technical_equivalence_count=technical,
            unresolved_historical_dependencies=historical_dependencies,
            required_inspection_complete=required_reviewed == required,
        )

    def submit(
        self, submission: HumanDecisionSubmission, *, _locked: bool = False
    ) -> HumanDecisionEvent:
        """Validate and append one explicit human decision.

        The same ``submission_id`` and the same action return the stored
        event and do not append. A reused ``submission_id`` with a different
        action or a different evidence binding is rejected. A new id is a
        new revision only when ``revision_of`` names the current event.

        The ledger lock is acquired before the journal lock. Evidence is
        reloaded under that lock, so a session opened against an older
        comparison or reconciliation cannot append after that evidence changes.
        """

        if not _locked:
            store = ReviewStore(self.reviews_dir, self.evidence.batch_id)
            with store.exclusive_ledger():
                return self.submit(submission, _locked=True)
        self._rebind_evidence()
        case = self._require_case(submission.dispute_id)
        self._require_expected_context(submission, case)
        if not case.adjudicable:
            if case.presentation == "historical_defective_occurrence":
                raise HumanVerificationRejected(
                    "the historical dispute remains unresolved and is not "
                    "the recovery subject"
                )
            raise HumanVerificationRejected(
                "this dispute is a deterministic technical equivalence and "
                "does not take a human transcription decision"
            )
        selected_text, provenance, human_text, canonical = self._reading(
            submission, case
        )

        def interpret(
            events: Sequence[HumanDecisionEvent],
        ) -> HumanDecisionEvent:
            stale = self._staleness(events)
            existing = next(
                (
                    item
                    for item in events
                    if item.submission_id == submission.submission_id
                ),
                None,
            )
            if existing is not None:
                if not _same_submission(
                    existing,
                    submission,
                    selected_text=selected_text,
                    human_text=human_text,
                ):
                    raise HumanVerificationRejected(
                        "submission_id was already recorded with a different decision"
                    )
                if stale is not None:
                    raise HumanVerificationIntegrityError(stale)
                return existing
            if self._review_frozen():
                raise HumanVerificationRejected(
                    "the review is closed; a new human decision or revision is not accepted"
                )
            if stale is not None:
                raise HumanVerificationIntegrityError(
                    "existing human decisions do not match the current evidence; "
                    "refusing to append"
                )
            prior = next(
                (
                    item
                    for item in reversed(events)
                    if item.dispute_id == submission.dispute_id
                ),
                None,
            )
            expected_revision = None if prior is None else prior.sequence
            if submission.revision_of != expected_revision:
                raise HumanVerificationRejected(
                    "revision does not follow the recorded decision"
                )
            return HumanDecisionEvent(
                sequence=len(events) + 1,
                submission_id=submission.submission_id,
                occurred_at=self._clock(),
                batch_id=self.evidence.batch_id,
                document_id=self.evidence.document_id,
                source_bundle_sha256=self.evidence.source_bundle_sha256,
                dispute_id=submission.dispute_id,
                comparison_sha256=case.comparison_sha256,
                reconciliation_sha256=case.reconciliation_sha256,
                challenge_round_index=case.challenge_round_index,
                challenge_contract=case.challenge_contract,
                challenge_rounds=list(self.evidence.challenge_rounds),
                action=submission.action,
                alternative_id=submission.alternative_id,
                selected_text=selected_text,
                alternative_provenance=provenance,
                human_text=human_text,
                empty_reading=submission.empty_reading,
                canonical_human_text=canonical,
                revision_of=submission.revision_of,
            )

        event = self.ledger.commit(interpret)
        problem = self._event_problem(event)
        if problem is not None:
            raise HumanVerificationIntegrityError(problem)
        return event

    def _rebind_evidence(self) -> None:
        """Reload the evidence the caller is already holding the lifecycle lock for."""

        from transcription_review_agent.review.historical_apparatus_recovery import (
            apply_historical_recovery,
        )

        fresh = load_human_review_evidence(
            self.reviews_dir, self.evidence.batch_id, self.evidence.document_id
        )
        self.evidence = apply_historical_recovery(self.reviews_dir, fresh)

    def _review_frozen(self) -> bool:
        """Whether closure or finalization has already committed.

        Called under the human-journal lock, which the caller acquired only
        after the review-ledger lock. This read must not take the ledger lock
        again: flock is not reentrant across a second descriptor, and the
        caller already holds it. The state comes from the ledger replay when
        a ledger exists, not from a status cached when the session was opened.
        """

        store = ReviewStore(self.reviews_dir, self.evidence.batch_id)
        try:
            # Synthetic evidence may have a checkpoint and no review ledger.
            # A real review ledger is replayed so a closed checkpoint cannot
            # lag behind the committed closure.
            if store.ledger_path.is_file() and store.ledger_path.stat().st_size > 0:
                state = store.load()
            elif store.checkpoint_path.is_file():
                state = ReviewBatchState.model_validate_json(
                    store.checkpoint_path.read_text(encoding="utf-8")
                )
            else:
                state = None
        except (OSError, ValueError, ReviewIntegrityError) as exc:
            raise HumanVerificationIntegrityError(
                "review checkpoint is not readable"
            ) from exc
        if state is None:
            raise HumanVerificationIntegrityError("review checkpoint is not readable")
        document = find_document(state, self.evidence.document_id)
        return document.finalized or document.challenge_closure is not None

    def _reading(
        self,
        submission: HumanDecisionSubmission,
        case: EvidenceCase,
    ) -> tuple[str | None, AlternativeProvenance | None, str | None, str | None]:
        if submission.action == "abstain":
            return None, None, None, None
        if submission.action == "select_alternative":
            chosen = next(
                (
                    item
                    for item in case.alternatives
                    if item.alternative_id == submission.alternative_id
                ),
                None,
            )
            if chosen is None:
                raise HumanVerificationRejected(
                    f"unknown alternative {submission.alternative_id}"
                )
            return chosen.text, chosen.provenance, None, None
        human_text = "" if submission.empty_reading else submission.human_text
        if human_text is None:
            raise HumanVerificationRejected(
                "supply_reading requires human text or an explicit empty reading"
            )
        return None, None, human_text, canonicalize_typography(human_text)

    def _require_expected_context(
        self, submission: HumanDecisionSubmission, case: EvidenceCase
    ) -> None:
        mismatches: list[str] = []
        if submission.expected_comparison_sha256 != self.evidence.comparison_sha256:
            mismatches.append("comparison")
        if (
            submission.expected_source_bundle_sha256
            != self.evidence.source_bundle_sha256
        ):
            mismatches.append("source bundle")
        if submission.expected_reconciliation_sha256 != case.reconciliation_sha256:
            mismatches.append("reconciliation")
        if (
            submission.expected_challenge_round_index
            != self.evidence.challenge_round_index
        ):
            mismatches.append("challenge round")
        if submission.expected_challenge_contract != self.evidence.challenge_contract:
            mismatches.append("challenge contract")
        if mismatches:
            raise HumanVerificationRejected(
                "incompatible evidence context: " + ", ".join(mismatches)
            )

    def _require_case(self, dispute_id: str) -> EvidenceCase:
        case = self._case(dispute_id)
        if case is None:
            if dispute_id in self.evidence.unchallenged_substantive_ids:
                raise HumanVerificationRejected(
                    "this dispute is not an adjudicable human-review case"
                )
            raise HumanVerificationRejected("unknown dispute")
        return case

    def _case(self, dispute_id: str) -> EvidenceCase | None:
        for case in self.evidence.cases:
            if case.dispute_id == dispute_id:
                return case
        return None

    def _require_current(self, events: Sequence[HumanDecisionEvent]) -> None:
        problem = self._staleness(events)
        if problem is not None:
            raise HumanVerificationIntegrityError(problem)

    def _staleness(self, events: Sequence[HumanDecisionEvent]) -> str | None:
        for event in events:
            problem = self._event_problem(event)
            if problem is not None:
                return problem
        return None

    def _event_problem(self, event: HumanDecisionEvent) -> str | None:
        if (
            event.batch_id != self.evidence.batch_id
            or event.document_id != self.evidence.document_id
            or event.source_bundle_sha256 != self.evidence.source_bundle_sha256
            or event.comparison_sha256 != self.evidence.comparison_sha256
            or event.challenge_round_index != self.evidence.challenge_round_index
            or event.challenge_contract != self.evidence.challenge_contract
            or list(event.challenge_rounds) != list(self.evidence.challenge_rounds)
        ):
            return (
                "recorded human decisions do not match the current evidence; "
                "earlier records were not applied"
            )
        case = self._case(event.dispute_id)
        if case is None or not case.adjudicable:
            return (
                f"recorded decision {event.dispute_id} is not applicable to the "
                "current evidence; earlier records were not applied"
            )
        if event.reconciliation_sha256 != case.reconciliation_sha256:
            return (
                "recorded human decisions do not match the current reconciliation; "
                "earlier records were not applied"
            )
        if event.action == "select_alternative":
            chosen = next(
                (
                    item
                    for item in case.alternatives
                    if item.alternative_id == event.alternative_id
                ),
                None,
            )
            if chosen is None or chosen.text != event.selected_text:
                return (
                    "recorded alternative no longer matches the stored evidence; "
                    "earlier records were not applied"
                )
        return None


def _print_model(model: BaseModel) -> None:
    print(json.dumps(model.model_dump(mode="json"), ensure_ascii=False, indent=2))


def _command_queue(session: HumanVerificationSession) -> int:
    payload = {
        "cases": [item.model_dump(mode="json") for item in session.cases()],
        "unchallenged_substantive_ids": list(
            session.evidence.unchallenged_substantive_ids
        ),
        "progress": session.progress().model_dump(mode="json"),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _command_submit(session: HumanVerificationSession, path: Path) -> int:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HumanVerificationRejected(
            "decision submission is not readable JSON"
        ) from exc
    if not isinstance(payload, dict):
        raise HumanVerificationRejected("decision submission must be an object")
    try:
        submission = HumanDecisionSubmission.model_validate(payload)
    except ValueError as exc:
        raise HumanVerificationRejected(str(exc)) from exc
    _print_model(session.submit(submission))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Local entry point for the journal. It does not start a service.

    The viewer integration for Phase 4 is to call this module, or
    :class:`HumanVerificationSession` directly, from a local helper. This
    command does not serve HTTP and does not write a browser store.
    """

    parser = argparse.ArgumentParser(
        prog="python -m transcription_review_agent.review.human_verification",
        description="Record or resume explicit human transcription decisions.",
    )
    parser.add_argument("--reviews-dir", type=Path, required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--document-id", type=int, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("queue")
    commands.add_parser("progress")
    alternatives = commands.add_parser("alternatives")
    alternatives.add_argument("--dispute-id", required=True)
    history = commands.add_parser("history")
    history.add_argument("--dispute-id", required=True)
    submit = commands.add_parser("submit")
    submit.add_argument("--submission", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        session = HumanVerificationSession.open(
            args.reviews_dir, args.batch_id, args.document_id
        )
        if args.command == "queue":
            return _command_queue(session)
        if args.command == "progress":
            _print_model(session.progress())
            return 0
        if args.command == "alternatives":
            print(
                json.dumps(
                    [
                        item.model_dump(mode="json")
                        for item in session.alternatives(args.dispute_id)
                    ],
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if args.command == "history":
            print(
                json.dumps(
                    [
                        item.model_dump(mode="json")
                        for item in session.history(args.dispute_id)
                    ],
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        return _command_submit(session, args.submission)
    except HumanVerificationError as exc:
        print(str(exc), file=__import__("sys").stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
