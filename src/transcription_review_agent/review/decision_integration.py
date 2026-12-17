"""Integrate effective human decisions with historical reconciliation.

This module reads the append-only human journal and the immutable comparison,
reconciliation, and recovery records. It does not rewrite them. It does not
call a provider, close a review, or finalize a review unless a caller invokes
the controller with an explicit authorization.

Precedence for one adjudicable subject:

1. A valid effective human selection or supplied reading, including an
   intentional empty reading.
2. An explicit abstention, which stays unresolved and blocks model fallback.
3. Automatic reconciliation, only for optional review.
4. An explicit unresolved result when nothing supported may be applied.

A missing decision is not an abstention. A localization rectangle is not a
textual offset. A recovery subject does not resolve its historical dispute.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from transcription_review_agent.bundling.hashing import sha256_bytes, sha256_text
from transcription_review_agent.review.assemble import (
    _find_page,
    _linked_to,
    classify_quality,
    explicit_illegible_side,
)
from transcription_review_agent.review.formatting import (
    decision_selects_dispute,
    format_unlocated_unresolved,
    format_unresolved_alternatives,
    render_aligned_span,
    selected_span_text,
)
from transcription_review_agent.review.historical_apparatus_recovery import (
    HistoricalApparatusRecoverySubject,
    evaluate_recovery_safety,
)
from transcription_review_agent.review.human_verification import (
    EffectiveHumanDecision,
    EvidenceCase,
    HumanReviewEvidence,
    HumanVerificationIntegrityError,
    HumanVerificationSession,
    human_ledger_path,
)
from transcription_review_agent.review.models import (
    ComparisonFile,
    Dispute,
    FirstPassOutput,
    HumanIntegrationSeal,
    HumanIntegrationSummary,
    IntegratedFragmentRecord,
    PageTranscription,
    QualityLabel,
    ReconciledDecision,
    RegionAlignment,
)
from transcription_review_agent.review.paths import controller_dir, document_root
from transcription_review_agent.review.runtime import (
    DocumentReviewState,
    ReviewBatchState,
    find_document,
    provider_runtime,
)
from transcription_review_agent.review.typography import canonicalize_typography

HUMAN_INTEGRATED_CLOSURE_AUTHORIZATION = "AUTHORIZE_HUMAN_INTEGRATED_CLOSURE"
HUMAN_INTEGRATED_FINALIZATION_AUTHORIZATION = "AUTHORIZE_HUMAN_INTEGRATED_FINALIZATION"
LIVE_PILOT_ROOT = Path(
    "/mnt/c/Users/User/vs-archive-transcription-review-agent/desktop_pilot"
)

_ROLE_HE = {
    "human_selected": "נבחרה חלופה אנושית",
    "human_supplied": "הוזנה קריאה אנושית",
    "intentional_empty": "קריאה ריקה מכוונת",
    "automatic": "תמיכה אוטומטית, ללא הכרעה אנושית",
    "technical_equivalence": "שקילות טכנית",
    "reviewed_unresolved": "נבדק, ללא הכרעה",
    "unreviewed_required": "ממתין לבדיקה נדרשת",
    "unreviewed_optional": "אופציונלי, ללא הכרעה אנושית",
    "unchallenged_substantive": "מחלוקת מהותית שלא אותגרה",
    "historical_dependency": "תלות היסטורית שלא הוכרעה באתגר",
    "recovery_addressed": "הכרעת שחזור תיעודי",
    "recovery_unresolved": "שחזור תיעודי שלא הוכרע",
}


class IntegrationAssessment(BaseModel):
    """Readiness of the current evidence. Computing it writes nothing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    permitted: bool
    blockers: list[str]
    fragments: list[IntegratedFragmentRecord]
    seal: HumanIntegrationSeal | None = None
    comparison_sha256: str = ""
    source_bundle_sha256: str = ""
    recovery_evidence_sha256: str = ""
    journal_last_sequence: int = Field(default=0, ge=0)

    def fragment(self, subject_id: str) -> IntegratedFragmentRecord | None:
        for item in self.fragments:
            if item.subject_id == subject_id:
                return item
        return None

    def ids(self, role: str) -> list[str]:
        return [item.subject_id for item in self.fragments if item.role == role]


def live_pilot_reviews(reviews_dir: Path) -> bool:
    """Whether ``reviews_dir`` is the live document 482 pilot or inside it."""

    try:
        resolved = reviews_dir.resolve()
        live = LIVE_PILOT_ROOT.resolve()
    except OSError:
        return False
    return resolved == live or live in resolved.parents


def assess_integration(session: HumanVerificationSession) -> IntegrationAssessment:
    """Effective decisions plus reconciliation. A stale journal is a blocker."""

    try:
        decisions = session.effective_decisions()
        events = session.ledger.read()
    except HumanVerificationIntegrityError as exc:
        return IntegrationAssessment(
            permitted=False,
            blockers=[str(exc)],
            fragments=[],
        )
    comparison, comparison_problem = _load_comparison(session)
    if comparison_problem is not None or comparison is None:
        return IntegrationAssessment(
            permitted=False,
            blockers=[comparison_problem or "comparison artifact is not readable"],
            fragments=[],
        )
    subject, recovery_problem = _recovery_subject(session)
    decisions_by_id = {
        item.dispute_id: item for item in _reconciled(session.reviews_dir, session)
    }
    last_sequence = events[-1].sequence if events else 0
    fragments = _fragments(
        session.evidence,
        decisions,
        decisions_by_id,
        comparison,
        subject,
    )
    blockers = [recovery_problem] if recovery_problem else []
    blockers.extend(
        f"{item.subject_id}: {item.provenance}"
        for item in fragments
        if item.blocks_closure
    )
    recovery_sha = "" if subject is None else subject.evidence_sha256()
    seal = None
    if not blockers:
        seal = HumanIntegrationSeal(
            comparison_sha256=session.evidence.comparison_sha256,
            source_bundle_sha256=session.evidence.source_bundle_sha256,
            recovery_evidence_sha256=recovery_sha,
            effective_state_sha256=_state_sha256(fragments),
            journal_last_sequence=last_sequence,
        )
    return IntegrationAssessment(
        permitted=not blockers,
        blockers=blockers,
        fragments=fragments,
        seal=seal,
        comparison_sha256=session.evidence.comparison_sha256,
        source_bundle_sha256=session.evidence.source_bundle_sha256,
        recovery_evidence_sha256=recovery_sha,
        journal_last_sequence=last_sequence,
    )


def render_integrated_transcription(
    session: HumanVerificationSession,
    *,
    gpt: FirstPassOutput | None,
    grok: FirstPassOutput | None,
    assessment: IntegrationAssessment | None = None,
) -> str:
    """Diplomatic preview plus a Hebrew decision apparatus.

    The apparatus is not part of the diplomatic text. Unplaced readings stay
    outside the line they could not safely enter.
    """

    if gpt is None and grok is None:
        raise ValueError("a transcription requires a provider result")
    current = assessment if assessment is not None else assess_integration(session)
    comparison, problem = _load_comparison(session)
    if problem is not None or comparison is None:
        raise HumanVerificationIntegrityError(problem or "comparison is not readable")
    by_id = {item.subject_id: item for item in current.fragments}
    reconciled = {
        item.dispute_id: item for item in _reconciled(session.reviews_dir, session)
    }
    page_ids = [page.page_id for page in _document(session).pages]
    blocks: list[str] = []
    for page_id in page_ids:
        left = _find_page(gpt, page_id)
        right = _find_page(grok, page_id)
        if left is None or right is None:
            page = left or right
            if page is None:
                raise ValueError(f"missing page {page_id}")
            blocks.append(f"@@ {page_id}\n{_single_body(page)}")
            continue
        blocks.append(
            "@@ "
            + page_id
            + "\n"
            + _integrated_page(
                left,
                right,
                [item for item in comparison.disputes if item.page_id == page_id],
                [item for item in comparison.alignments if item.page_id == page_id],
                reconciled,
                by_id,
            )
        )
    body = "\n\n".join(blocks) + "\n"
    return body + "\n" + _apparatus(current)


def legacy_closure_forbidden(
    reviews_dir: Path,
    batch_id: str,
    document_id: int,
    document: DocumentReviewState,
) -> bool:
    """Whether a non-integrated close or finalize would skip human review.

    The obligation comes from the human-review readiness assessment. A missing
    journal is not evidence that inspection is optional. A saved journal or a
    human-integration seal still selects the integrated path so a decision
    cannot be dropped.

    A document with no required human case stays on the legacy path, including
    agreement, optional automatic support, and a single-provider review that
    has no comparison. An existing legacy closure is not reclassified: it
    stays readable, and repeating it is idempotent. This function does not
    write a journal, a seal, or a ledger entry.
    """

    if human_record_selects_integrated_path(
        reviews_dir, batch_id, document_id, document
    ):
        return True
    closure = document.challenge_closure
    if closure is not None:
        return False
    return _open_review_requires_human_inspection(
        reviews_dir, batch_id, document_id, document
    )


def human_record_selects_integrated_path(
    reviews_dir: Path,
    batch_id: str,
    document_id: int,
    document: DocumentReviewState,
) -> bool:
    """A saved journal or seal means legacy close would drop human state."""

    closure = document.challenge_closure
    if closure is not None and closure.human_integration is not None:
        return True
    return human_ledger_path(reviews_dir, batch_id, document_id).is_file()


def _open_review_requires_human_inspection(
    reviews_dir: Path,
    batch_id: str,
    document_id: int,
    document: DocumentReviewState,
) -> bool:
    """Required human cases from the same readiness assessment closure uses.

    No comparison means this is not a dual-provider human-review document.
    An unreadable comparison is not treated as permission to close.
    """

    if document.comparison_sha256 is None:
        return False
    try:
        session = HumanVerificationSession.open(reviews_dir, batch_id, document_id)
        assessment = assess_integration(session)
    except HumanVerificationIntegrityError:
        return True
    # ``permitted`` is the readiness result. An unreadable comparison or
    # another assessment blocker can leave ``fragments`` empty; that is still
    # a failed assessment and must not open the legacy path.
    return not assessment.permitted


def finalization_quality(
    assessment: IntegrationAssessment,
    *,
    single_provider: bool = False,
    gpt: FirstPassOutput | None = None,
    grok: FirstPassOutput | None = None,
    comparison: ComparisonFile | None = None,
) -> QualityLabel:
    """Quality of the integrated result, using the shared classification policy.

    Fragment status says which decisions were actually applied. It does not
    replace coverage gaps, unresolved source text, or an illegible span the
    applied reading does not cover. Closure does not erase that uncertainty,
    and it does not approve publication.
    """

    return classify_quality(
        single_provider=single_provider,
        gpt=gpt,
        grok=grok,
        comparison=comparison,
        fragments=list(assessment.fragments),
    )


def integration_summary(assessment: IntegrationAssessment) -> HumanIntegrationSummary:
    if assessment.seal is None:
        raise HumanVerificationIntegrityError(
            "a human integration summary requires a current seal"
        )
    return HumanIntegrationSummary(
        seal=assessment.seal, fragments=list(assessment.fragments)
    )


def _fragments(
    evidence: HumanReviewEvidence,
    human: dict[str, EffectiveHumanDecision],
    reconciled: dict[str, ReconciledDecision],
    comparison: ComparisonFile,
    subject: HistoricalApparatusRecoverySubject | None,
) -> list[IntegratedFragmentRecord]:
    recovery_case = next(
        (item for item in evidence.cases if item.presentation == "apparatus_recovery"),
        None,
    )
    recovery_human = (
        None if recovery_case is None else human.get(recovery_case.dispute_id)
    )
    recovery_alignment = None
    if subject is not None:
        recovery_alignment = _recovery_alignment(comparison, subject)
    records: list[IntegratedFragmentRecord] = []
    for case in evidence.cases:
        if case.presentation == "historical_defective_occurrence":
            records.append(
                _historical_fragment(
                    case,
                    recovery_case,
                    recovery_human,
                    recovery_alignment,
                )
            )
            continue
        if case.presentation == "apparatus_recovery":
            records.append(
                _recovery_fragment(case, recovery_human, recovery_alignment, subject)
            )
            continue
        dispute = next(
            (
                item
                for item in comparison.disputes
                if item.dispute_id == case.dispute_id
            ),
            None,
        )
        records.append(
            _ordinary_fragment(
                case,
                human.get(case.dispute_id),
                reconciled.get(case.dispute_id),
                dispute,
                comparison.alignments,
            )
        )
    known = {item.subject_id for item in records}
    for dispute_id in evidence.unchallenged_substantive_ids:
        if dispute_id in known:
            continue
        dispute = next(
            (item for item in comparison.disputes if item.dispute_id == dispute_id),
            None,
        )
        if dispute is None:
            continue
        placement, alignment_id = _dispute_placement(dispute, comparison.alignments)
        records.append(
            IntegratedFragmentRecord(
                subject_id=dispute_id,
                page_id=dispute.page_id,
                role="unchallenged_substantive",
                source="unchallenged",
                placement=placement,
                alignment_id=alignment_id,
                content_resolved=False,
                provenance=(
                    "substantive disagreement was not challenged and has no "
                    "human decision"
                ),
            )
        )
    return _commit_applications(records, comparison)


_HUMAN_ROLES = frozenset({"human_selected", "human_supplied", "intentional_empty"})
_HUMAN_SOURCES = frozenset({"human_selection", "human_supplied", "human_abstention"})


def _reading_key(fragment: IntegratedFragmentRecord) -> str:
    if fragment.empty_reading:
        return ""
    return fragment.reading or ""


def _is_abstention(fragment: IntegratedFragmentRecord) -> bool:
    """An abstention stays an abstention whether or not it has an alignment."""

    return fragment.action == "abstain" or fragment.source == "human_abstention"


def _commit_applications(
    records: list[IntegratedFragmentRecord],
    comparison: ComparisonFile,
) -> list[IntegratedFragmentRecord]:
    """One plan for what each decision does to the diplomatic transcription.

    A unique alignment is only a candidate. The reading is ``applied`` when
    every human reading on that alignment agrees and nothing else on the span
    still blocks assembly. Otherwise the decision stays ``unplaced``,
    ``conflicting``, ``abstained``, or ``preserved``. Recovery uses this same
    plan. The renderer does not choose a second outcome.
    """

    grouped: dict[str, list[IntegratedFragmentRecord]] = {}
    for item in records:
        if item.alignment_id:
            grouped.setdefault(item.alignment_id, []).append(item)
    updates: dict[str, dict[str, object]] = {}
    for group in grouped.values():
        updates.update(_alignment_applications(group))
    for item in records:
        if item.subject_id in updates:
            continue
        if _is_abstention(item):
            updates[item.subject_id] = {
                "application": "abstained",
                "content_resolved": False,
            }
            continue
        if item.source == "recovery_decision":
            updates[item.subject_id] = {
                "application": "applied" if item.content_resolved else "unplaced",
                "content_resolved": item.content_resolved,
            }
            continue
        if item.source in _HUMAN_SOURCES or item.role in _HUMAN_ROLES:
            updates[item.subject_id] = {
                "application": "unplaced",
                "content_resolved": False,
                "provenance": _unplaced_provenance(item),
            }
            continue
        if item.role == "automatic":
            placed = item.placement == "unique_full_span" and item.reading is not None
            updates[item.subject_id] = {
                "application": "automatic" if placed else "unplaced",
                "content_resolved": placed,
            }
            continue
        if item.content_resolved:
            updates[item.subject_id] = {"application": "recorded"}
        else:
            updates[item.subject_id] = {"application": "unresolved"}
    planned = [
        item.model_copy(update=updates[item.subject_id])
        if item.subject_id in updates
        else item
        for item in records
    ]
    return _preserve_reading_order(planned, comparison)


def _alignment_applications(
    group: list[IntegratedFragmentRecord],
) -> dict[str, dict[str, object]]:
    abstentions = [item for item in group if _is_abstention(item)]
    humans = [
        item
        for item in group
        if item.role in _HUMAN_ROLES
        and item.placement == "unique_full_span"
        and not _is_abstention(item)
    ]
    unsafe = [
        item
        for item in group
        if not _is_abstention(item)
        and item.source != "recovery_decision"
        and (item.source in _HUMAN_SOURCES or item.role in _HUMAN_ROLES)
        and item.placement != "unique_full_span"
    ]
    blockers = [
        item
        for item in group
        if item.role
        in {"unreviewed_required", "unreviewed_optional", "unchallenged_substantive"}
    ]
    automatics = [item for item in group if item.role == "automatic"]
    recoveries = [item for item in group if item.source == "recovery_decision"]
    updates: dict[str, dict[str, object]] = {}
    for item in unsafe:
        updates[item.subject_id] = {
            "application": "unplaced",
            "content_resolved": False,
            "provenance": _unplaced_provenance(item),
        }
    human_readings = {_reading_key(item) for item in humans}
    auto_conflict = bool(humans) and any(
        _reading_key(item) not in human_readings for item in automatics
    )
    recovery_conflict = bool(humans) and any(
        item.content_resolved and _reading_key(item) not in human_readings
        for item in recoveries
    )
    conflict = len(human_readings) > 1 or bool(
        humans
        and (unsafe or abstentions or blockers or auto_conflict or recovery_conflict)
    )
    if humans and not conflict:
        reading = next(iter(human_readings))
        for item in humans:
            updates[item.subject_id] = {
                "application": "applied",
                "content_resolved": True,
                "provenance": _applied_provenance(item),
            }
        for item in automatics:
            same = _reading_key(item) == reading
            updates[item.subject_id] = {
                "application": "automatic" if same else "conflicting",
                "content_resolved": same and _covers_alignment(item),
                "provenance": (
                    item.provenance
                    if same
                    else "automatic reading was not applied because it conflicts "
                    "with the human reading on this span"
                ),
            }
    elif humans:
        for item in humans:
            updates[item.subject_id] = {
                "application": "conflicting",
                "content_resolved": False,
                "provenance": _conflict_provenance(item),
            }
        for item in automatics:
            updates[item.subject_id] = {
                "application": "conflicting",
                "content_resolved": False,
                "provenance": (
                    "automatic reading was not applied because this span is "
                    "explicitly conflicting"
                ),
            }
        for item in recoveries:
            updates[item.subject_id] = {
                "application": "conflicting",
                "content_resolved": False,
            }
    else:
        resolved_recoveries = [item for item in recoveries if item.content_resolved]
        reading_keys = {
            _reading_key(item) for item in [*automatics, *resolved_recoveries]
        }
        recovery_disagrees = len(reading_keys) > 1
        pending_recovery = any(not item.content_resolved for item in recoveries)
        blocked = bool(
            abstentions or blockers or unsafe or recovery_disagrees or pending_recovery
        )
        safe_auto = (
            bool(automatics)
            and not blocked
            and len({_reading_key(item) for item in automatics}) == 1
        )
        for item in automatics:
            if recovery_disagrees:
                updates[item.subject_id] = {
                    "application": "conflicting",
                    "content_resolved": False,
                    "provenance": (
                        "automatic reading was not applied because it conflicts "
                        "with the human reading on this span"
                    ),
                }
                continue
            updates[item.subject_id] = {
                "application": "automatic" if safe_auto else "unresolved",
                "content_resolved": safe_auto and _covers_alignment(item),
                "provenance": (
                    item.provenance
                    if safe_auto
                    else "optional automatic reading was not applied because "
                    "the span is not safely resolved"
                ),
            }
        _plan_recoveries(updates, recoveries, blocked=blocked)
    if humans and not conflict:
        _plan_recoveries(
            updates,
            recoveries,
            blocked=False,
            agreed_reading=next(iter(human_readings)),
        )
    for item in abstentions:
        updates[item.subject_id] = {
            "application": "abstained",
            "content_resolved": False,
        }
    for item in blockers:
        updates.setdefault(
            item.subject_id, {"application": "unresolved", "content_resolved": False}
        )
    for item in group:
        updates.setdefault(
            item.subject_id,
            {
                "application": "recorded" if item.content_resolved else "unresolved",
                "content_resolved": item.content_resolved,
            },
        )
    return updates


def _covers_alignment(fragment: IntegratedFragmentRecord) -> bool:
    """Only a full aligned span may replace the line with one reading."""

    return fragment.placement == "unique_full_span"


def _replaces_line(fragment: IntegratedFragmentRecord) -> bool:
    """A planned full-span or recovery reading may stand in for its line."""

    return fragment.placement in {"unique_full_span", "recovery_span"}


def _plan_recoveries(
    updates: dict[str, dict[str, object]],
    recoveries: list[IntegratedFragmentRecord],
    *,
    blocked: bool,
    agreed_reading: str | None = None,
) -> None:
    """Recovery follows the alignment plan. It is not applied ahead of it."""

    for item in recoveries:
        if not item.content_resolved or blocked:
            updates[item.subject_id] = {
                "application": "unplaced"
                if not item.content_resolved
                else "conflicting",
                "content_resolved": False,
            }
            continue
        if agreed_reading is not None and _reading_key(item) != agreed_reading:
            updates[item.subject_id] = {
                "application": "conflicting",
                "content_resolved": False,
            }
            continue
        updates[item.subject_id] = {
            "application": "applied",
            "content_resolved": True,
        }


def _applied_provenance(fragment: IntegratedFragmentRecord) -> str:
    override = ""
    if "overrides the automatic result" in fragment.provenance:
        override = " This human decision overrides the automatic result."
    return "effective human reading applied to the diplomatic transcription" + override


def _unplaced_provenance(fragment: IntegratedFragmentRecord) -> str:
    override = ""
    if "overrides the automatic result" in fragment.provenance:
        override = " This human decision overrides the automatic result."
    return (
        "effective human reading has no safe textual position and stays unplaced"
        + override
    )


def _conflict_provenance(fragment: IntegratedFragmentRecord) -> str:
    override = ""
    if "overrides the automatic result" in fragment.provenance:
        override = " This human decision overrides the automatic result."
    return (
        "effective human reading cannot be safely combined with the other "
        "decisions on this span and stays explicitly conflicting" + override
    )


def _preserve_reading_order(
    records: list[IntegratedFragmentRecord],
    comparison: ComparisonFile,
) -> list[IntegratedFragmentRecord]:
    """A reading-order disagreement keeps every decision, assembled as neither side."""

    pages = {
        item.page_id
        for item in comparison.disputes
        if item.substantive and item.category.value == "READING_ORDER"
    }
    if not pages:
        return records
    preserved: list[IntegratedFragmentRecord] = []
    for item in records:
        if item.page_id not in pages or item.role == "technical_equivalence":
            preserved.append(item)
            continue
        if item.application in {"applied", "automatic"} or item.role in _HUMAN_ROLES:
            preserved.append(
                item.model_copy(
                    update={
                        "application": "preserved",
                        "content_resolved": False,
                        "provenance": (
                            "reading order is unresolved; the human decision is "
                            "preserved and was not assembled into one diplomatic order"
                        ),
                    }
                )
            )
            continue
        if item.content_resolved:
            preserved.append(
                item.model_copy(
                    update={
                        "application": "preserved",
                        "content_resolved": False,
                        "provenance": (
                            item.provenance
                            + " Reading order is unresolved, so this was not assembled."
                        ),
                    }
                )
            )
            continue
        preserved.append(item)
    return preserved


def _ordinary_fragment(
    case: EvidenceCase,
    human: EffectiveHumanDecision | None,
    decision: ReconciledDecision | None,
    dispute: Dispute | None,
    alignments: list[RegionAlignment],
) -> IntegratedFragmentRecord:
    placement, alignment_id = (
        ("not_textual", None)
        if dispute is None
        else _dispute_placement(dispute, alignments)
    )
    if case.requirement == "technical_equivalence":
        return IntegratedFragmentRecord(
            subject_id=case.dispute_id,
            page_id=case.page_id,
            role="technical_equivalence",
            source="technical_equivalence",
            placement=placement,
            alignment_id=alignment_id,
            reading=case.canonical_reading,
            content_resolved=True,
            provenance="deterministic typographic equivalence; no human decision",
        )
    if human is None:
        if (
            case.requirement == "optional"
            and case.challenge_evidence_status == "reconciled"
            and dispute is not None
        ):
            selected = _automatic_text(decision, dispute)
            placed = placement == "unique_full_span" and selected is not None
            if selected is None:
                return IntegratedFragmentRecord(
                    subject_id=case.dispute_id,
                    page_id=case.page_id,
                    role="unreviewed_optional",
                    source="automatic_reconciliation",
                    placement=placement,
                    alignment_id=alignment_id,
                    content_resolved=False,
                    provenance=(
                        "optional case has automatic classification but no "
                        "selectable reading"
                    ),
                )
            return IntegratedFragmentRecord(
                subject_id=case.dispute_id,
                page_id=case.page_id,
                role="automatic",
                source="automatic_reconciliation",
                placement=placement,
                alignment_id=alignment_id,
                reading=selected,
                content_resolved=placed,
                provenance=(
                    "optional review kept the automatically supported reading"
                    if placed
                    else "optional automatic reading has no safe textual position"
                ),
            )
        required = case.requirement == "required"
        return IntegratedFragmentRecord(
            subject_id=case.dispute_id,
            page_id=case.page_id,
            role="unreviewed_required" if required else "unreviewed_optional",
            source="unreviewed",
            placement=placement,
            alignment_id=alignment_id,
            blocks_closure=required,
            content_resolved=False,
            provenance=(
                "required inspection has no human decision"
                if required
                else "optional case has no human decision and no automatic reading"
            ),
        )
    reading, empty = _human_reading(human)
    action = human.action
    if action == "abstain":
        return IntegratedFragmentRecord(
            subject_id=case.dispute_id,
            page_id=case.page_id,
            role="reviewed_unresolved",
            action=action,
            source="human_abstention",
            placement=placement,
            alignment_id=alignment_id,
            sequence=human.sequence,
            blocks_model_fallback=True,
            content_resolved=False,
            provenance="explicit human abstention; model fallback is not permitted",
        )
    role: Literal["human_selected", "human_supplied", "intentional_empty"]
    source = "human_selection" if action == "select_alternative" else "human_supplied"
    if empty:
        role = "intentional_empty"
    elif action == "select_alternative":
        role = "human_selected"
    else:
        role = "human_supplied"
    placed = placement == "unique_full_span"
    override = ""
    if case.requirement == "optional":
        override = " This human decision overrides the automatic result."
    return IntegratedFragmentRecord(
        subject_id=case.dispute_id,
        page_id=case.page_id,
        role=role,
        action=action,
        source=source,
        placement=placement,
        alignment_id=alignment_id,
        reading=reading,
        empty_reading=empty,
        sequence=human.sequence,
        content_resolved=placed,
        provenance=(
            "effective human reading applied at the unique full span"
            if placed
            else "effective human reading has no safe textual position and stays unplaced"
        )
        + override,
    )


def _recovery_fragment(
    case: EvidenceCase,
    human: EffectiveHumanDecision | None,
    alignment: RegionAlignment | None,
    subject: HistoricalApparatusRecoverySubject | None,
) -> IntegratedFragmentRecord:
    if subject is None:
        return IntegratedFragmentRecord(
            subject_id=case.dispute_id,
            page_id=case.page_id,
            role="recovery_unresolved",
            source="historical_record",
            placement="unlinked",
            blocks_closure=True,
            content_resolved=False,
            provenance="recovery subject failed evidence validation",
        )
    placement = "recovery_span" if alignment is not None else "unlinked"
    alignment_id = None if alignment is None else alignment.alignment_id
    if human is None:
        return IntegratedFragmentRecord(
            subject_id=case.dispute_id,
            page_id=case.page_id,
            role="unreviewed_required",
            source="unreviewed",
            placement=placement,
            alignment_id=alignment_id,
            blocks_closure=True,
            content_resolved=False,
            provenance=(
                "recovery subject is required and has no human decision; "
                "the historical dispute stays unresolved"
            ),
        )
    reading, empty = _human_reading(human)
    if human.action == "abstain":
        return IntegratedFragmentRecord(
            subject_id=case.dispute_id,
            page_id=case.page_id,
            role="recovery_unresolved",
            action="abstain",
            source="human_abstention",
            placement=placement,
            alignment_id=alignment_id,
            sequence=human.sequence,
            blocks_model_fallback=True,
            content_resolved=False,
            provenance=(
                "recovery abstention leaves the documentary annotation unresolved "
                "and does not resolve the historical dispute"
            ),
        )
    placed = alignment is not None
    role = "intentional_empty" if empty else "recovery_addressed"
    return IntegratedFragmentRecord(
        subject_id=case.dispute_id,
        page_id=case.page_id,
        role=role if placed or empty else "recovery_addressed",
        action=human.action,
        source="recovery_decision",
        placement=placement,
        alignment_id=alignment_id,
        reading=reading,
        empty_reading=empty,
        sequence=human.sequence,
        content_resolved=placed,
        provenance=(
            "recovery decision applied at the recorded Salutations occurrence; "
            "the historical challenge remains unresolved"
            if placed
            else "recovery decision is recorded but the Salutations occurrence "
            "is not a safe textual position"
        ),
    )


def _historical_fragment(
    case: EvidenceCase,
    recovery_case: EvidenceCase | None,
    human: EffectiveHumanDecision | None,
    alignment: RegionAlignment | None,
) -> IntegratedFragmentRecord:
    recovery_id = case.recovery_subject_id or (
        "" if recovery_case is None else recovery_case.dispute_id
    )
    if recovery_case is None:
        return IntegratedFragmentRecord(
            subject_id=case.dispute_id,
            page_id=case.page_id,
            role="historical_dependency",
            source="historical_record",
            placement="suppressed_historical",
            blocks_closure=True,
            content_resolved=False,
            provenance="historical dependency has no evidence-bound recovery subject",
        )
    if human is None:
        detail = "awaiting a recovery decision"
        resolved = False
    elif human.action == "abstain":
        detail = "recovery abstained; dependency remains unresolved"
        resolved = False
    elif alignment is None:
        detail = "recovery reading is unplaced; dependency remains unresolved"
        resolved = False
    else:
        detail = f"addressed by recovery {recovery_id} without resolving the historical dispute"
        resolved = True
    return IntegratedFragmentRecord(
        subject_id=case.dispute_id,
        page_id=case.page_id,
        role="historical_dependency",
        source="historical_record",
        placement="suppressed_historical",
        content_resolved=resolved,
        provenance=f"historical dispute {case.dispute_id} is immutable; {detail}",
    )


def _integrated_page(
    left: PageTranscription,
    right: PageTranscription,
    disputes: list[Dispute],
    alignments: list[RegionAlignment],
    reconciled: dict[str, ReconciledDecision],
    fragments: dict[str, IntegratedFragmentRecord],
) -> str:
    substantive = [item for item in disputes if item.substantive]
    order = next(
        (item for item in substantive if item.category.value == "READING_ORDER"),
        None,
    )
    if order is not None and not _reading_order_ready(fragments.get(order.dispute_id)):
        body = format_unresolved_alternatives(
            left.diplomatic_transcription,
            right.diplomatic_transcription,
        )
        markers = _page_markers(fragments, left.page_id)
        if not markers:
            return body
        return body + "\n" + "\n".join(markers)
    parts: list[tuple[str, bool]] = []
    if not left.coverage.coverage_complete or not right.coverage.coverage_complete:
        parts.append(("[coverage-incomplete]", False))
    represented: set[str] = set()
    ordered = sorted(alignments, key=lambda item: item.sequence)
    for alignment in ordered:
        related = [
            item
            for item in substantive
            if item.category.value != "READING_ORDER"
            and item.dispute_id not in _historical_ids(fragments)
            and _linked_to(item, alignment, ordered)
        ]
        represented.update(item.dispute_id for item in related)
        rendered, keep_blank = _render_alignment(
            alignment,
            related,
            left,
            right,
            reconciled,
            fragments,
        )
        parts.append((rendered, keep_blank))
    for item in substantive:
        if item.category.value == "READING_ORDER" or item.dispute_id in represented:
            continue
        if item.dispute_id in _historical_ids(fragments):
            continue
        fragment = fragments.get(item.dispute_id)
        if fragment is not None and fragment.content_resolved:
            continue
        if fragment is not None and fragment.role == "technical_equivalence":
            continue
        parts.append((format_unlocated_unresolved(item), False))
    for fragment in fragments.values():
        if fragment.page_id not in {"", left.page_id}:
            continue
        if fragment.placement == "suppressed_historical":
            parts.append((_historical_marker(fragment), False))
            continue
        if fragment.application == "unplaced":
            parts.append((_unplaced_marker(fragment), False))
            continue
        if fragment.application == "preserved":
            parts.append((_preserved_marker(fragment), False))
            continue
        if fragment.application == "abstained" and fragment.placement not in {
            "unique_full_span",
            "recovery_span",
        }:
            parts.append((_abstained_marker(fragment), False))
    # A historical dependency can be content-resolved and still must stay visible.
    lines: list[str] = []
    for text, keep_blank in parts:
        if text == "" and not keep_blank:
            continue
        lines.append(text)
    return "\n".join(lines)


def _render_alignment(
    alignment: RegionAlignment,
    related: list[Dispute],
    left: PageTranscription,
    right: PageTranscription,
    reconciled: dict[str, ReconciledDecision],
    fragments: dict[str, IntegratedFragmentRecord],
) -> tuple[str, bool]:
    span = [
        item
        for item in fragments.values()
        if item.alignment_id == alignment.alignment_id
        and item.role != "technical_equivalence"
    ]
    conflicting = [item for item in span if item.application == "conflicting"]
    abstained = [item for item in span if item.application == "abstained"]
    blocking = [
        item
        for item in span
        if item.application in {"abstained", "preserved", "unresolved"}
        or item.role in {"unreviewed_required", "unchallenged_substantive"}
        or item.blocks_model_fallback
    ]
    applied = [item for item in span if item.application == "applied"]
    unplaced = [item for item in span if item.application == "unplaced"]
    if conflicting or (applied and (blocking or unplaced)):
        return _unresolved_with_decisions(
            alignment,
            related,
            left,
            right,
            [*conflicting, *applied, *abstained, *blocking],
            conflict=True,
        ), False
    if abstained:
        return _unresolved_with_decisions(
            alignment,
            related,
            left,
            right,
            abstained,
            conflict=False,
        ), False
    if (
        applied
        and all(_replaces_line(item) for item in applied)
        and len({_reading_key(item) for item in applied}) == 1
        and not blocking
    ):
        return _applied_reading(applied[0])
    automatics = [
        item
        for item in span
        if item.application == "automatic" and item.content_resolved
    ]
    if (
        automatics
        and not blocking
        and all(_replaces_line(item) for item in automatics)
        and len({_reading_key(item) for item in automatics}) == 1
    ):
        return _applied_reading(automatics[0])
    visible: dict[str, ReconciledDecision] = {}
    for dispute in related:
        fragment = fragments.get(dispute.dispute_id)
        decision = reconciled.get(dispute.dispute_id)
        if decision is None:
            continue
        if fragment is not None and (
            fragment.blocks_model_fallback
            or fragment.application
            in {"abstained", "conflicting", "preserved", "unplaced"}
        ):
            continue
        if (
            fragment is not None
            and fragment.application not in {"applied", "automatic"}
            and decision_selects_dispute(decision, dispute)
        ):
            continue
        visible[dispute.dispute_id] = decision
    return (
        render_aligned_span(
            alignment.gpt_text,
            alignment.grok_text,
            related,
            visible,
            left_illegible=explicit_illegible_side(
                left, alignment.gpt_region_ids, alignment.gpt_text
            ),
            right_illegible=explicit_illegible_side(
                right, alignment.grok_region_ids, alignment.grok_text
            ),
        ),
        False,
    )


def _applied_reading(chosen: IntegratedFragmentRecord) -> tuple[str, bool]:
    if chosen.empty_reading:
        return "", True
    if chosen.reading is None:
        return "", False
    return canonicalize_typography(chosen.reading), False


def _unresolved_with_decisions(
    alignment: RegionAlignment,
    related: list[Dispute],
    left: PageTranscription,
    right: PageTranscription,
    items: list[IntegratedFragmentRecord],
    *,
    conflict: bool,
) -> str:
    """Provider alternatives plus the human outcomes the plan kept visible.

    The unresolved formatter is the provider pair. A conflict marker is used
    only when the plan says the span is conflicting. Abstention alone keeps
    the abstention marker.
    """

    provider = render_aligned_span(
        alignment.gpt_text,
        alignment.grok_text,
        related,
        {},
        left_illegible=explicit_illegible_side(
            left, alignment.gpt_region_ids, alignment.gpt_text
        ),
        right_illegible=explicit_illegible_side(
            right, alignment.grok_region_ids, alignment.grok_text
        ),
    )
    if conflict:
        marker = _conflict_marker(items)
    else:
        marker = "\n".join(_abstained_marker(item) for item in items)
    if not marker or marker == "[conflict ]":
        return provider
    if provider and provider not in marker:
        return provider + "\n" + marker
    return marker


def _historical_ids(fragments: dict[str, IntegratedFragmentRecord]) -> set[str]:
    return {
        item.subject_id
        for item in fragments.values()
        if item.placement == "suppressed_historical"
    }


def _historical_marker(fragment: IntegratedFragmentRecord) -> str:
    return f"[historical-dependency {fragment.subject_id}: {fragment.provenance}]"


def _unplaced_marker(fragment: IntegratedFragmentRecord) -> str:
    return f"[unplaced {fragment.subject_id} {fragment.role}: {_marker_body(fragment)}]"


def _preserved_marker(fragment: IntegratedFragmentRecord) -> str:
    return (
        f"[preserved {fragment.subject_id} {fragment.role}: {_marker_body(fragment)}]"
    )


def _abstained_marker(fragment: IntegratedFragmentRecord) -> str:
    return f"[abstained {fragment.subject_id}: explicit abstention]"


def _marker_body(fragment: IntegratedFragmentRecord) -> str:
    if fragment.role == "reviewed_unresolved" or fragment.application == "abstained":
        return "explicit abstention"
    if fragment.empty_reading:
        return "intentional-empty"
    return fragment.reading or ""


def _conflict_marker(items: list[IntegratedFragmentRecord]) -> str:
    seen: set[str] = set()
    parts: list[str] = []
    for item in sorted(items, key=lambda record: record.subject_id):
        if item.subject_id in seen or item.role == "technical_equivalence":
            continue
        seen.add(item.subject_id)
        if item.role == "reviewed_unresolved" or item.application == "abstained":
            parts.append(f"{item.subject_id} abstained")
        else:
            parts.append(f"{item.subject_id} {item.role}: {_marker_body(item)}")
    return "[conflict " + "; ".join(parts) + "]"


def _page_markers(
    fragments: dict[str, IntegratedFragmentRecord],
    page_id: str,
) -> list[str]:
    markers: list[str] = []
    for fragment in sorted(fragments.values(), key=lambda record: record.subject_id):
        if fragment.page_id not in {"", page_id}:
            continue
        if fragment.application == "unplaced":
            markers.append(_unplaced_marker(fragment))
        elif fragment.application == "preserved":
            markers.append(_preserved_marker(fragment))
        elif fragment.application == "conflicting":
            markers.append(_conflict_marker([fragment]))
        elif fragment.application == "abstained":
            markers.append(_abstained_marker(fragment))
    return markers


def _apparatus(assessment: IntegrationAssessment) -> str:
    lines = [
        "---",
        "# הכרעות אנושיות (לא חלק מהטקסט הדיפלומטי)",
        "",
    ]
    if not assessment.fragments:
        lines.append("- אין רשומות שילוב.")
    for item in assessment.fragments:
        label = _ROLE_HE.get(item.role, item.role)
        sequence = "" if item.sequence is None else f", רשומה {item.sequence}"
        lines.append(f"- {item.subject_id}: {label}{sequence}. {item.provenance}")
    if assessment.blockers:
        lines.extend(["", "## חסמים", ""])
        lines.extend(f"- {item}" for item in assessment.blockers)
    else:
        lines.extend(["", "אין חסם סגירה מן הבדיקה האנושית.", ""])
    lines.append(
        "סגירה וסיום אינם מתבצעים משמירה של הכרעה. פרסום ולמידה אינם חלק מתוצאה זו."
    )
    return "\n".join(lines) + "\n"


def _reading_order_ready(fragment: IntegratedFragmentRecord | None) -> bool:
    if fragment is None:
        return False
    return fragment.content_resolved and fragment.role != "reviewed_unresolved"


def _human_reading(human: EffectiveHumanDecision) -> tuple[str | None, bool]:
    if human.action == "abstain":
        return None, False
    if human.action == "select_alternative":
        text = human.selected_text
        return text, text == ""
    if human.empty_reading:
        return "", True
    return human.canonical_human_text, False


def _automatic_text(
    decision: ReconciledDecision | None, dispute: Dispute
) -> str | None:
    if decision is None:
        return None
    return selected_span_text(decision, dispute, dispute.gpt_text, dispute.grok_text)


def _dispute_placement(
    dispute: Dispute, alignments: list[RegionAlignment]
) -> tuple[str, str | None]:
    from transcription_review_agent.review.spans import link_alignment

    if dispute.category.value == "READING_ORDER":
        return "not_textual", None
    linked = link_alignment(dispute, alignments)
    if linked is None:
        return "unlinked", None
    if dispute.gpt_text == linked.gpt_text and dispute.grok_text == linked.grok_text:
        return "unique_full_span", linked.alignment_id
    return "fragment_unsafe", linked.alignment_id


def _recovery_alignment(
    comparison: ComparisonFile, subject: HistoricalApparatusRecoverySubject
) -> RegionAlignment | None:
    matches = [
        item
        for item in comparison.alignments
        if item.alignment_id == subject.diagnostic.alignment_id
    ]
    if len(matches) != 1:
        return None
    item = matches[0]
    if (
        item.page_id != subject.page_id
        or item.gpt_text != subject.diplomatic_gpt_text
        or item.grok_text != subject.diplomatic_grok_text
        or item.sequence != subject.diagnostic.sequence
        or list(item.gpt_region_ids) != [subject.occurrence_gpt_region_id]
        or list(item.grok_region_ids) != [subject.occurrence_grok_region_id]
    ):
        return None
    return item


def _state_sha256(fragments: list[IntegratedFragmentRecord]) -> str:
    payload = [
        item.model_dump(mode="json")
        for item in sorted(fragments, key=lambda record: record.subject_id)
    ]
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return sha256_text(encoded)


def _recovery_subject(
    session: HumanVerificationSession,
) -> tuple[HistoricalApparatusRecoverySubject | None, str | None]:
    from transcription_review_agent.review.historical_apparatus_recovery import (
        recovery_file,
    )

    path = recovery_file(
        session.reviews_dir, session.evidence.batch_id, session.evidence.document_id
    )
    if not path.is_file():
        if any(
            item.presentation == "apparatus_recovery" for item in session.evidence.cases
        ):
            return None, "recovery case is present without a recovery subject file"
        return None, None
    gate = evaluate_recovery_safety(session.reviews_dir, session.evidence)
    if not gate.passed or gate.subject is None:
        detail = gate.failures[0] if gate.failures else "recovery subject is unsafe"
        return None, detail
    return gate.subject, None


def _load_comparison(
    session: HumanVerificationSession,
) -> tuple[ComparisonFile | None, str | None]:
    path = (
        document_root(
            session.reviews_dir, session.evidence.batch_id, session.evidence.document_id
        )
        / "comparison"
        / "comparison.json"
    )
    try:
        payload = path.read_bytes()
    except OSError:
        return None, "comparison artifact is not readable"
    if sha256_bytes(payload) != session.evidence.comparison_sha256:
        return None, "comparison file does not match the recorded comparison"
    try:
        return ComparisonFile.model_validate_json(payload), None
    except ValueError:
        return None, "comparison artifact does not match the schema"


def _document(session: HumanVerificationSession) -> DocumentReviewState:
    state = _state(session)
    return find_document(state, session.evidence.document_id)


def _reconciled(
    reviews_dir: Path, session: HumanVerificationSession
) -> list[ReconciledDecision]:
    return list(_document(session).reconciled_decisions)


def _state(session: HumanVerificationSession) -> ReviewBatchState:
    path = controller_dir(session.reviews_dir, session.evidence.batch_id) / "state.json"
    try:
        return ReviewBatchState.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HumanVerificationIntegrityError(
            "review checkpoint is not readable"
        ) from exc


def _single_body(page: PageTranscription) -> str:
    body = canonicalize_typography(page.diplomatic_transcription)
    if not page.coverage.coverage_complete:
        body = "[coverage-incomplete]\n" + body
    return body


def load_provider_outputs(
    reviews_dir: Path, batch_id: str, document_id: int
) -> tuple[FirstPassOutput | None, FirstPassOutput | None]:
    """Read accepted first-pass files. This does not replay the ledger."""

    state_path = controller_dir(reviews_dir, batch_id) / "state.json"
    state = ReviewBatchState.model_validate_json(state_path.read_text(encoding="utf-8"))
    document = find_document(state, document_id)
    doc_root = document_root(reviews_dir, batch_id, document_id)
    loaded: dict[str, FirstPassOutput | None] = {}
    for provider in ("gpt", "grok"):
        runtime = provider_runtime(
            document, stage="first_pass", provider=provider, round_index=0
        )
        if runtime.status.value != "SUCCEEDED" or runtime.output_sha256 is None:
            loaded[provider] = None
            continue
        if runtime.output_relative_path is None:
            raise HumanVerificationIntegrityError("accepted output is missing its path")
        path = doc_root / runtime.output_relative_path
        data = path.read_bytes()
        if sha256_bytes(data) != runtime.output_sha256:
            raise HumanVerificationIntegrityError(
                "accepted provider output changed on disk"
            )
        loaded[provider] = FirstPassOutput.model_validate_json(data)
    return loaded["gpt"], loaded["grok"]


def _print_assessment(assessment: IntegrationAssessment) -> None:
    print(json.dumps(assessment.model_dump(mode="json"), ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    """Inspect or, with an explicit phrase, close and finalize a copy.

    The live pilot path is refused even when the phrase is present.
    """

    parser = argparse.ArgumentParser(
        prog="python -m transcription_review_agent.review.decision_integration",
        description="Assess human-decision integration without publishing it.",
    )
    parser.add_argument("--reviews-dir", type=Path, required=True)
    parser.add_argument("--batches-dir", type=Path)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--document-id", type=int, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("readiness")
    commands.add_parser("preview")
    close = commands.add_parser("close")
    close.add_argument("--mode", required=True)
    close.add_argument("--reason", required=True)
    close.add_argument("--authorization", required=True)
    finalize = commands.add_parser("finalize")
    finalize.add_argument("--authorization", required=True)
    args = parser.parse_args(argv)
    session = HumanVerificationSession.open(
        args.reviews_dir, args.batch_id, args.document_id
    )
    if args.command == "readiness":
        _print_assessment(assess_integration(session))
        return 0
    if args.command == "preview":
        gpt, grok = load_provider_outputs(
            args.reviews_dir, args.batch_id, args.document_id
        )
        print(
            render_integrated_transcription(session, gpt=gpt, grok=grok),
            end="",
        )
        return 0
    if live_pilot_reviews(args.reviews_dir):
        raise SystemExit("refusing to close or finalize the live pilot")
    if args.batches_dir is None:
        raise SystemExit("close and finalize need --batches-dir")
    from transcription_review_agent.review.controller import ReviewController

    controller = ReviewController(
        batches_dir=args.batches_dir, reviews_dir=args.reviews_dir
    )
    if args.command == "close":
        status = controller.close_challenge(
            args.batch_id,
            args.document_id,
            mode=args.mode,
            reason=args.reason,
            integrate_human_decisions=True,
            authorization=args.authorization,
        )
        print(json.dumps(asdict(status), ensure_ascii=False, indent=2))
        return 0
    paths = controller.finalize(
        args.batch_id,
        args.document_id,
        integrate_human_decisions=True,
        authorization=args.authorization,
    )
    print(canonical_json_paths(paths))
    return 0


def canonical_json_paths(paths: dict[str, Path]) -> str:
    payload = {name: str(path) for name, path in paths.items()}
    return json.dumps(payload, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
