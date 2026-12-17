"""One evidence-bound human-review subject for the Salutations caret.

The historical comparison attached Grok's insertion note to the wrong
passage. The historical Challenge then asked an unlinked empty-versus-à
question. This module does not rewrite those artifacts and does not copy
their unresolved outcome onto the new subject.

The serialized comparison dispute still drops the alignment id that
identified the line. The recovery record points at that alignment from
outside the dispute. A future comparison contract should keep the id.
This module does not redesign that contract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from transcription_review_agent.bundling.hashing import sha256_bytes, sha256_text
from transcription_review_agent.bundling.publish import canonical_json
from transcription_review_agent.constants import SHA256_PATTERN
from transcription_review_agent.review.human_verification import (
    AlternativeProvenance,
    EvidenceCase,
    HumanReviewEvidence,
    HumanVerificationIntegrityError,
    ReadingAlternative,
    reconciliation_sha256,
)
from transcription_review_agent.review.models import (
    ChallengeOutput,
    ComparisonFile,
    FirstPassOutput,
    ReconciledDecision,
)
from transcription_review_agent.review.paths import (
    contained,
    controller_dir,
    document_root,
)
from transcription_review_agent.review.pending_localization import (
    ContextNote,
    PendingLocalizationInput,
    ProviderRegionRef,
    subject_id,
)
from transcription_review_agent.review.runtime import (
    DocumentReviewState,
    ReviewBatchState,
    find_document,
)

SCHEMA_VERSION = "historical-apparatus-occurrence-recovery-v1"
RECOVERY_FILENAME = "historical_apparatus_recovery.json"
DIAGNOSTIC_FILENAME = "diagnostic_comparison.json"
DIPLOMATIC_GPT = "Salutations à tout le monde, de la part de"
DIPLOMATIC_GROK = "Salutations ^à^ tout le monde, de la part de"
HISTORICAL_GPT = ""
HISTORICAL_GROK = "à"
REVIEW_QUESTION_HE = (
    "השאלה היא אם כתב היד המקורי תומך בסימון ההוספה שרשם Grok בשורת Salutations. "
    "שתי הקריאות הדיפלומטיות כוללות את המילה à. "
    "הסימן ^à^ הוא סימון תיעודי של הוספה אפשרית, והוא אינו מוכיח שההוספה כתובה בדף. "
    "GPT רשם את השורה בלי סימון הוספה. Grok רשם אותה עם הסימון. "
    "זו אינה השאלה ההיסטורית אם המילה à חסרה או קיימת במקום לא מזוהה בעמוד."
)
INCORRECT_ASSOCIATION_HE = (
    "ההשוואה ההיסטורית שייכה את הערת המנגנון של Grok למעבר הלא נכון. "
    "האתגור שאל שאלה לא מקושרת של היעדר טקסט מול à על העמוד כולו. "
    "השורה שנרשמה היא שורת Salutations, והיא אינה השאלה ההיא."
)
CHALLENGE_DISTINCTION_HE = (
    "תוצאות האתגור ההיסטוריות אינן חלות על נושא השחזור. "
    "שתיהן נשארו לא מוכרעות לגבי שאלה לא מקושרת, ולא קבעו דבר לגבי הסימן בשורת Salutations."
)
HISTORICAL_CASE_HE = (
    "זו עדות היסטורית בלבד. ההשוואה המקורית שייכה את הערת המנגנון של Grok למעבר הלא נכון, "
    "ולכן נשאלה שאלת עמוד מלא: היעדר טקסט מול à. "
    "השיוך הזה פגום. המחלוקת ההיסטורית לא נפתרה ולא נסגרה. "
    "אין להכריע כאן בשאלה המטעה. נושא השחזור הנפרד שואל על שורת Salutations."
)


class ProviderPassIdentity(BaseModel):
    """One original first-pass file. Later challenge output is not this file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str = Field(pattern=r"^(gpt|grok)$")
    task_id: str = Field(min_length=1)
    job_id: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256_PATTERN)
    relative_path: str = Field(min_length=1)


class ApparatusIdentity(BaseModel):
    """The recorded insertion annotation. The caret is not verified ink."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str = Field(pattern=r"^grok$")
    region_id: str = Field(min_length=1)
    note_text: str = Field(min_length=1)


class DiagnosticAlignmentProvenance(BaseModel):
    """Where the Salutations alignment was read. It is not a second dispute."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alignment_id: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    diagnostic_comparison_sha256: str = Field(pattern=SHA256_PATTERN)
    diagnostic_dispute_id: str = Field(min_length=1)
    diagnostic_relative_path: str = Field(min_length=1)
    non_authoritative: bool = True


class HistoricalApparatusRecoverySubject(BaseModel):
    """Versioned recovery subject. Creating it does not close the old dispute."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(pattern=f"^{SCHEMA_VERSION}$")
    subject_id: str = Field(pattern=r"^rcv_[0-9a-f]{16}$")
    batch_id: str
    document_id: int = Field(ge=1)
    page_id: str
    historical_dispute_id: str = Field(min_length=1)
    historical_comparison_sha256: str = Field(pattern=SHA256_PATTERN)
    historical_reconciliation_sha256: str = Field(pattern=SHA256_PATTERN)
    source_bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    source_image_sha256: str = Field(pattern=SHA256_PATTERN)
    source_image_filename: str = Field(min_length=1)
    source_image_width: int = Field(ge=1)
    source_image_height: int = Field(ge=1)
    gpt_first_pass: ProviderPassIdentity
    grok_first_pass: ProviderPassIdentity
    apparatus: ApparatusIdentity
    occurrence_gpt_region_id: str = Field(min_length=1)
    occurrence_grok_region_id: str = Field(min_length=1)
    historical_gpt_region_ids: list[str] = Field(min_length=1)
    historical_grok_region_ids: list[str] = Field(min_length=1)
    diplomatic_gpt_text: str
    diplomatic_grok_text: str
    historical_dispute_gpt_text: str
    historical_dispute_grok_text: str
    diagnostic: DiagnosticAlignmentProvenance
    incorrect_association_he: str
    challenge_distinction_he: str
    review_question_he: str
    human_review_requirement: str = Field(pattern=r"^required$")
    unresolved_historical_dependency: str
    challenge_round_index: int = Field(ge=1)
    challenge_contract: str | None
    historical_challenge_gpt_decision: str = Field(pattern=r"^UNRESOLVED$")
    historical_challenge_grok_decision: str = Field(pattern=r"^UNRESOLVED$")
    historical_challenge_evidence_id: str = Field(min_length=1)
    gpt_challenge_sha256: str = Field(pattern=SHA256_PATTERN)
    grok_challenge_sha256: str = Field(pattern=SHA256_PATTERN)
    gpt_challenge_relative_path: str
    grok_challenge_relative_path: str
    inherits_challenge_outcomes: bool = False
    resolves_historical_dispute: bool = False
    closure_integrated: bool = False

    def evidence_sha256(self) -> str:
        """Identity of this record. A later human decision binds to it."""

        return sha256_text(canonical_json(self))


class HistoricalRecoveryFile(BaseModel):
    """Sidecar read by a review session. It is not a comparison replacement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(pattern=f"^{SCHEMA_VERSION}$")
    subjects: list[HistoricalApparatusRecoverySubject] = Field(
        min_length=1, max_length=1
    )


@dataclass(frozen=True, slots=True)
class RecoverySafetyGate:
    """Result of the checks required before a recovery localization request."""

    passed: bool
    failures: tuple[str, ...]
    subject: HistoricalApparatusRecoverySubject | None
    localization_input: PendingLocalizationInput | None


def recovery_subject_id(payload: dict[str, object]) -> str:
    """Stable id for one evidence payload. The id itself is not an input."""

    body = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return "rcv_" + sha256_text(body)[:16]


def seal_recovery_subject(
    fields: dict[str, object],
) -> HistoricalApparatusRecoverySubject:
    """Validate a subject and assign the id its evidence produces."""

    payload = dict(fields)
    payload.pop("subject_id", None)
    payload["subject_id"] = recovery_subject_id(payload)
    try:
        subject = HistoricalApparatusRecoverySubject.model_validate(payload)
    except ValidationError as exc:
        raise HumanVerificationIntegrityError(
            "recovery subject does not match its contract"
        ) from exc
    if subject.subject_id != recovery_subject_id(
        subject.model_dump(mode="json", exclude={"subject_id"})
    ):
        raise HumanVerificationIntegrityError("recovery subject id is not stable")
    return subject


def recovery_file(reviews_dir: Path, batch_id: str, document_id: int) -> Path:
    return (
        document_root(reviews_dir, batch_id, document_id)
        / "human_verification"
        / RECOVERY_FILENAME
    )


def write_recovery_file(
    path: Path, subject: HistoricalApparatusRecoverySubject
) -> None:
    """Create the sidecar. An existing file is left untouched."""

    if path.exists():
        raise HumanVerificationIntegrityError(
            "refusing to overwrite a recovery subject file"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = HistoricalRecoveryFile(schema_version=SCHEMA_VERSION, subjects=[subject])
    path.write_text(canonical_json(payload), encoding="utf-8")


def apply_historical_recovery(
    reviews_dir: Path, evidence: HumanReviewEvidence
) -> HumanReviewEvidence:
    """Add the recovery case when its sidecar is present and checks pass.

    A missing sidecar leaves the loaded evidence unchanged. A present sidecar
    that fails its checks refuses the session instead of dropping the subject.
    """

    path = recovery_file(reviews_dir, evidence.batch_id, evidence.document_id)
    if not path.is_file():
        return evidence
    gate = evaluate_recovery_safety(reviews_dir, evidence)
    if not gate.passed or gate.subject is None:
        detail = gate.failures[0] if gate.failures else "recovery subject is unsafe"
        raise HumanVerificationIntegrityError(detail)
    return _with_subject(evidence, gate.subject)


def evaluate_recovery_safety(
    reviews_dir: Path, evidence: HumanReviewEvidence
) -> RecoverySafetyGate:
    """Check the sidecar against the files it names. This writes nothing."""

    path = recovery_file(reviews_dir, evidence.batch_id, evidence.document_id)
    if not path.is_file():
        return RecoverySafetyGate(False, ("recovery subject is absent",), None, None)
    try:
        sidecar = HistoricalRecoveryFile.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        return RecoverySafetyGate(
            False, (f"recovery sidecar is not readable: {exc}",), None, None
        )
    subject = sidecar.subjects[0]
    failures = _binding_failures(reviews_dir, evidence, subject)
    if failures:
        return RecoverySafetyGate(False, tuple(failures), subject, None)
    try:
        prepared = recovery_localization_input(reviews_dir, evidence, subject)
    except HumanVerificationIntegrityError as exc:
        return RecoverySafetyGate(False, (str(exc),), subject, None)
    return RecoverySafetyGate(True, (), subject, prepared)


def recovery_localization_input(
    reviews_dir: Path,
    evidence: HumanReviewEvidence,
    subject: HistoricalApparatusRecoverySubject,
) -> PendingLocalizationInput:
    """Locate the recorded Salutations passage. Do not judge the caret."""

    root = document_root(reviews_dir, evidence.batch_id, evidence.document_id)
    image = _file(root, subject.source_image_filename)
    note = (
        "The caret in the Grok reading is a recorded insertion annotation. "
        "Locate the Salutations passage. Do not decide whether the annotation "
        "is supported by the handwriting."
    )
    return PendingLocalizationInput(
        subject_id=subject_id(subject.subject_id, subject.historical_comparison_sha256),
        batch_id=evidence.batch_id,
        document_id=evidence.document_id,
        dispute_id=subject.subject_id,
        page_id=subject.page_id,
        page_image_sha256=subject.source_image_sha256,
        page_width=subject.source_image_width,
        page_height=subject.source_image_height,
        image_path=str(image),
        dispute_category="CANCELLATION_OR_INSERTION",
        requirement="required",
        comparison_sha256=subject.historical_comparison_sha256,
        reconciliation_sha256=subject.evidence_sha256(),
        source_bundle_sha256=subject.source_bundle_sha256,
        gpt_text=subject.diplomatic_gpt_text,
        grok_text=subject.diplomatic_grok_text,
        alternatives=[
            ("original_gpt", subject.diplomatic_gpt_text),
            ("original_grok", subject.diplomatic_grok_text),
        ],
        provider_regions=[
            ProviderRegionRef(
                provider="gpt",
                region_id=subject.occurrence_gpt_region_id,
                role="dispute_region",
            ),
            ProviderRegionRef(
                provider="grok",
                region_id=subject.occurrence_grok_region_id,
                role="dispute_region",
            ),
            ProviderRegionRef(
                provider="grok",
                region_id=subject.apparatus.region_id,
                role="apparatus_note",
            ),
        ],
        context_notes=[
            ContextNote(
                provenance=f"comparison.alignment:{subject.diagnostic.alignment_id}",
                text=subject.diplomatic_grok_text,
                uncertain=False,
            ),
            ContextNote(
                provenance="recovery.annotation",
                text=note,
                uncertain=False,
            ),
        ],
        occurrence_uncertain=False,
    )


def assemble_recovery_subject(
    reviews_dir: Path, batch_id: str, document_id: int
) -> HistoricalApparatusRecoverySubject:
    """Build the subject from a document directory. This does not write it."""

    root = document_root(reviews_dir, batch_id, document_id)
    comparison_path = root / "comparison" / "comparison.json"
    comparison_bytes = _read(comparison_path)
    try:
        comparison = ComparisonFile.model_validate_json(comparison_bytes)
    except ValidationError as exc:
        raise HumanVerificationIntegrityError(
            "comparison artifact does not match the schema"
        ) from exc
    state = _state(reviews_dir, batch_id)
    document = find_document(state, document_id)
    if comparison.batch_id != batch_id or comparison.document_id != document_id:
        raise HumanVerificationIntegrityError(
            "comparison artifact is for a different document"
        )
    historical = _historical_dispute(comparison)
    decision = _historical_decision(
        document.reconciled_decisions, historical.dispute_id
    )
    gpt_path = root / "first_pass" / "output" / "transcription_gpt.json"
    grok_path = root / "first_pass" / "output" / "transcription_grok.json"
    gpt = _first_pass(_read(gpt_path), "gpt")
    grok = _first_pass(_read(grok_path), "grok")
    gpt_challenge_path = root / "challenge_round_01" / "output" / "challenge_gpt.json"
    grok_challenge_path = root / "challenge_round_01" / "output" / "challenge_grok.json"
    gpt_challenge = _challenge(_read(gpt_challenge_path), "gpt")
    grok_challenge = _challenge(_read(grok_challenge_path), "grok")
    diagnostic_path = root / "human_verification" / DIAGNOSTIC_FILENAME
    diagnostic_bytes = _read(diagnostic_path)
    try:
        diagnostic = ComparisonFile.model_validate_json(diagnostic_bytes)
    except ValidationError as exc:
        raise HumanVerificationIntegrityError(
            "diagnostic comparison does not match the schema"
        ) from exc
    alignment = _alignment(comparison, diagnostic)
    page = next(
        (item for item in document.pages if item.page_id == alignment.page_id),
        None,
    )
    if page is None:
        raise HumanVerificationIntegrityError(
            "recovery page is missing from the review"
        )
    image_relative = f"input/{page.original_filename}"
    image = _file(root, image_relative)
    if sha256_bytes(_read(image)) != page.sha256:
        raise HumanVerificationIntegrityError("recovery page image hash does not match")
    gpt_decision = _challenge_decision(gpt_challenge, historical.dispute_id)
    grok_decision = _challenge_decision(grok_challenge, historical.dispute_id)
    if (
        gpt_decision.evidence_ref is None
        or grok_decision.evidence_ref is None
        or gpt_decision.evidence_ref.evidence_id
        != grok_decision.evidence_ref.evidence_id
    ):
        raise HumanVerificationIntegrityError(
            "historical challenge evidence is not one shared reference"
        )
    occurrence_gpt = alignment.gpt_region_ids[0]
    occurrence_grok = alignment.grok_region_ids[0]
    fields: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "batch_id": batch_id,
        "document_id": document_id,
        "page_id": alignment.page_id,
        "historical_dispute_id": historical.dispute_id,
        "historical_comparison_sha256": sha256_bytes(comparison_bytes),
        "historical_reconciliation_sha256": reconciliation_sha256(decision),
        "source_bundle_sha256": document.source_bundle_sha256,
        "source_image_sha256": page.sha256,
        "source_image_filename": image_relative,
        "source_image_width": page.width,
        "source_image_height": page.height,
        "gpt_first_pass": {
            "provider": "gpt",
            "task_id": gpt.task_id,
            "job_id": gpt.job_id,
            "sha256": sha256_bytes(_read(gpt_path)),
            "relative_path": "first_pass/output/transcription_gpt.json",
        },
        "grok_first_pass": {
            "provider": "grok",
            "task_id": grok.task_id,
            "job_id": grok.job_id,
            "sha256": sha256_bytes(_read(grok_path)),
            "relative_path": "first_pass/output/transcription_grok.json",
        },
        "apparatus": {
            "provider": "grok",
            "region_id": occurrence_grok,
            "note_text": HISTORICAL_GROK,
        },
        "occurrence_gpt_region_id": occurrence_gpt,
        "occurrence_grok_region_id": occurrence_grok,
        "historical_gpt_region_ids": list(historical.gpt_region_ids),
        "historical_grok_region_ids": list(historical.grok_region_ids),
        "diplomatic_gpt_text": DIPLOMATIC_GPT,
        "diplomatic_grok_text": DIPLOMATIC_GROK,
        "historical_dispute_gpt_text": HISTORICAL_GPT,
        "historical_dispute_grok_text": HISTORICAL_GROK,
        "diagnostic": {
            "alignment_id": alignment.alignment_id,
            "sequence": alignment.sequence,
            "diagnostic_comparison_sha256": sha256_bytes(diagnostic_bytes),
            "diagnostic_dispute_id": _diagnostic_dispute_id(diagnostic),
            "diagnostic_relative_path": f"human_verification/{DIAGNOSTIC_FILENAME}",
            "non_authoritative": True,
        },
        "incorrect_association_he": INCORRECT_ASSOCIATION_HE,
        "challenge_distinction_he": CHALLENGE_DISTINCTION_HE,
        "review_question_he": REVIEW_QUESTION_HE,
        "human_review_requirement": "required",
        "unresolved_historical_dependency": historical.dispute_id,
        "challenge_round_index": evidence_round(document),
        "challenge_contract": evidence_contract(document),
        "historical_challenge_gpt_decision": "UNRESOLVED",
        "historical_challenge_grok_decision": "UNRESOLVED",
        "historical_challenge_evidence_id": gpt_decision.evidence_ref.evidence_id,
        "gpt_challenge_sha256": sha256_bytes(_read(gpt_challenge_path)),
        "grok_challenge_sha256": sha256_bytes(_read(grok_challenge_path)),
        "gpt_challenge_relative_path": "challenge_round_01/output/challenge_gpt.json",
        "grok_challenge_relative_path": "challenge_round_01/output/challenge_grok.json",
        "inherits_challenge_outcomes": False,
        "resolves_historical_dispute": False,
        "closure_integrated": False,
    }
    subject = seal_recovery_subject(fields)
    failures = _content_failures(
        comparison,
        diagnostic,
        gpt,
        grok,
        gpt_challenge,
        grok_challenge,
        decision,
        subject,
    )
    if failures:
        raise HumanVerificationIntegrityError(failures[0])
    return subject


def evidence_round(document: DocumentReviewState) -> int:
    rounds = [item for item in document.challenge_rounds if item.reconciled]
    if len(rounds) != 1:
        raise HumanVerificationIntegrityError(
            "recovery evidence requires the one reconciled challenge round"
        )
    return int(rounds[0].round_index)


def evidence_contract(document: DocumentReviewState) -> str | None:
    rounds = [item for item in document.challenge_rounds if item.reconciled]
    return None if not rounds else rounds[-1].challenge_contract


def _with_subject(
    evidence: HumanReviewEvidence, subject: HistoricalApparatusRecoverySubject
) -> HumanReviewEvidence:
    cases: list[EvidenceCase] = []
    replaced = False
    for case in evidence.cases:
        if case.dispute_id != subject.historical_dispute_id:
            cases.append(case)
            continue
        cases.append(
            case.model_copy(
                update={
                    "presentation": "historical_defective_occurrence",
                    "adjudicable": False,
                    "recovery_subject_id": subject.subject_id,
                }
            )
        )
        replaced = True
    if not replaced:
        raise HumanVerificationIntegrityError(
            "historical dispute is missing from the review evidence"
        )
    cases.append(_recovery_case(evidence, subject))
    return evidence.model_copy(update={"cases": cases})


def _recovery_case(
    evidence: HumanReviewEvidence, subject: HistoricalApparatusRecoverySubject
) -> EvidenceCase:
    alternatives = [
        ReadingAlternative(
            alternative_id="original_gpt",
            text=subject.diplomatic_gpt_text,
            provenance=AlternativeProvenance(
                role="original_gpt",
                providers=["gpt"],
                sources=["first_pass.gpt.diplomatic_line"],
            ),
        ),
        ReadingAlternative(
            alternative_id="original_grok",
            text=subject.diplomatic_grok_text,
            provenance=AlternativeProvenance(
                role="original_grok",
                providers=["grok"],
                sources=[
                    "first_pass.grok.diplomatic_line",
                    "first_pass.grok.insertion_annotation",
                ],
            ),
        ),
    ]
    return EvidenceCase(
        dispute_id=subject.subject_id,
        page_id=subject.page_id,
        category="CANCELLATION_OR_INSERTION",
        requirement="required",
        adjudicable=True,
        presentation="apparatus_recovery",
        recovery_subject_id=subject.subject_id,
        historical_dependency_id=subject.historical_dispute_id,
        historical_result_class=None,
        historical_basis=None,
        historical_decision=None,
        historical_selected_reading=None,
        comparison_sha256=evidence.comparison_sha256,
        reconciliation_sha256=subject.evidence_sha256(),
        source_bundle_sha256=evidence.source_bundle_sha256,
        challenge_round_index=evidence.challenge_round_index,
        challenge_contract=evidence.challenge_contract,
        gpt_text=subject.diplomatic_gpt_text,
        grok_text=subject.diplomatic_grok_text,
        complete_readings={
            "gpt": subject.diplomatic_gpt_text,
            "grok": subject.diplomatic_grok_text,
        },
        alternatives=alternatives,
        model_selected_reading=None,
        model_selected_alternative_ids=[],
        partial_agreements_present=False,
        gpt_evidence_assessment=None,
        grok_evidence_assessment=None,
        canonical_reading=None,
    )


def _binding_failures(
    reviews_dir: Path,
    evidence: HumanReviewEvidence,
    subject: HistoricalApparatusRecoverySubject,
) -> list[str]:
    failures: list[str] = []
    expected_id = recovery_subject_id(
        subject.model_dump(mode="json", exclude={"subject_id"})
    )
    if subject.subject_id != expected_id:
        failures.append("recovery subject id does not match its evidence")
    if subject.schema_version != SCHEMA_VERSION:
        failures.append("recovery schema is not the supported version")
    if (
        subject.batch_id != evidence.batch_id
        or subject.document_id != evidence.document_id
        or subject.historical_comparison_sha256 != evidence.comparison_sha256
        or subject.source_bundle_sha256 != evidence.source_bundle_sha256
        or subject.challenge_round_index != evidence.challenge_round_index
        or subject.challenge_contract != evidence.challenge_contract
    ):
        failures.append("recovery subject is bound to different review evidence")
    if subject.inherits_challenge_outcomes or subject.resolves_historical_dispute:
        failures.append(
            "recovery subject must not inherit or resolve the historical dispute"
        )
    if subject.closure_integrated:
        failures.append("recovery closure is not part of this subject")
    if subject.unresolved_historical_dependency != subject.historical_dispute_id:
        failures.append(
            "unresolved historical dependency does not name the historical dispute"
        )
    if subject.subject_id in {
        subject.historical_dispute_id,
        subject.diagnostic.diagnostic_dispute_id,
    }:
        failures.append("recovery subject id collides with a historical dispute id")
    if (
        subject.review_question_he != REVIEW_QUESTION_HE
        or subject.incorrect_association_he != INCORRECT_ASSOCIATION_HE
        or subject.challenge_distinction_he != CHALLENGE_DISTINCTION_HE
    ):
        failures.append(
            "recovery review question does not match the Salutations contract"
        )
    if (
        subject.diplomatic_gpt_text != DIPLOMATIC_GPT
        or subject.diplomatic_grok_text != DIPLOMATIC_GROK
        or subject.historical_dispute_gpt_text != HISTORICAL_GPT
        or subject.historical_dispute_grok_text != HISTORICAL_GROK
    ):
        failures.append("recovery readings are not the recorded Salutations pair")
    if not subject.diagnostic.non_authoritative:
        failures.append("diagnostic comparison must stay non-authoritative")
    if (
        subject.diagnostic.diagnostic_comparison_sha256
        == subject.historical_comparison_sha256
    ):
        failures.append(
            "diagnostic comparison is not distinct from the historical comparison"
        )
    historical_case = next(
        (
            item
            for item in evidence.cases
            if item.dispute_id == subject.historical_dispute_id
        ),
        None,
    )
    if historical_case is None:
        failures.append("historical dispute is not in the loaded review")
    elif (
        historical_case.gpt_text != HISTORICAL_GPT
        or historical_case.grok_text != HISTORICAL_GROK
        or historical_case.historical_decision != "UNRESOLVED"
        or historical_case.reconciliation_sha256
        != subject.historical_reconciliation_sha256
    ):
        failures.append(
            "historical dispute evidence does not match the recovery binding"
        )
    root = document_root(reviews_dir, evidence.batch_id, evidence.document_id)
    try:
        comparison = ComparisonFile.model_validate_json(
            _read(root / "comparison" / "comparison.json")
        )
        diagnostic = ComparisonFile.model_validate_json(
            _read(_file(root, subject.diagnostic.diagnostic_relative_path))
        )
        gpt = _first_pass(
            _read(_file(root, subject.gpt_first_pass.relative_path)), "gpt"
        )
        grok = _first_pass(
            _read(_file(root, subject.grok_first_pass.relative_path)), "grok"
        )
        gpt_challenge = _challenge(
            _read(_file(root, subject.gpt_challenge_relative_path)), "gpt"
        )
        grok_challenge = _challenge(
            _read(_file(root, subject.grok_challenge_relative_path)), "grok"
        )
        state = _state(reviews_dir, evidence.batch_id)
        document = find_document(state, evidence.document_id)
        decision = _historical_decision(
            document.reconciled_decisions, subject.historical_dispute_id
        )
    except (OSError, ValidationError, HumanVerificationIntegrityError) as exc:
        failures.append(str(exc))
        return failures
    failures.extend(
        _content_failures(
            comparison,
            diagnostic,
            gpt,
            grok,
            gpt_challenge,
            grok_challenge,
            decision,
            subject,
        )
    )
    failures.extend(_hash_failures(root, subject))
    return failures


def _content_failures(
    comparison: ComparisonFile,
    diagnostic: ComparisonFile,
    gpt: FirstPassOutput,
    grok: FirstPassOutput,
    gpt_challenge: ChallengeOutput,
    grok_challenge: ChallengeOutput,
    decision: ReconciledDecision,
    subject: HistoricalApparatusRecoverySubject,
) -> list[str]:
    failures: list[str] = []
    if comparison.gpt_output_sha256 != subject.gpt_first_pass.sha256:
        failures.append("comparison does not bind the recorded GPT first pass")
    if comparison.grok_output_sha256 != subject.grok_first_pass.sha256:
        failures.append("comparison does not bind the recorded Grok first pass")
    historical = next(
        (
            item
            for item in comparison.disputes
            if item.dispute_id == subject.historical_dispute_id
        ),
        None,
    )
    if historical is None:
        failures.append("historical dispute is missing from the comparison file")
    elif (
        historical.gpt_text != HISTORICAL_GPT
        or historical.grok_text != HISTORICAL_GROK
        or list(historical.gpt_region_ids) != list(subject.historical_gpt_region_ids)
        or list(historical.grok_region_ids) != list(subject.historical_grok_region_ids)
    ):
        failures.append("historical dispute text or regions were not preserved")
    if set(subject.historical_gpt_region_ids) == {
        subject.occurrence_gpt_region_id
    } and set(subject.historical_grok_region_ids) == {
        subject.occurrence_grok_region_id
    }:
        failures.append(
            "historical regions are not distinct from the Salutations occurrence"
        )
    alignment = next(
        (
            item
            for item in comparison.alignments
            if item.alignment_id == subject.diagnostic.alignment_id
        ),
        None,
    )
    diagnostic_alignment = next(
        (
            item
            for item in diagnostic.alignments
            if item.alignment_id == subject.diagnostic.alignment_id
        ),
        None,
    )
    for item, label in (
        (alignment, "historical comparison"),
        (diagnostic_alignment, "diagnostic comparison"),
    ):
        if item is None:
            failures.append(f"{label} does not contain the recorded alignment")
            continue
        if (
            item.gpt_text != DIPLOMATIC_GPT
            or item.grok_text != DIPLOMATIC_GROK
            or item.sequence != subject.diagnostic.sequence
            or item.page_id != subject.page_id
            or item.gpt_region_ids != [subject.occurrence_gpt_region_id]
            or item.grok_region_ids != [subject.occurrence_grok_region_id]
        ):
            failures.append(f"{label} alignment does not match the recorded occurrence")
    if not _line(gpt, subject.occurrence_gpt_region_id, DIPLOMATIC_GPT):
        failures.append(
            "GPT first pass does not record the diplomatic Salutations line"
        )
    if not _line(grok, subject.occurrence_grok_region_id, DIPLOMATIC_GROK):
        failures.append(
            "Grok first pass does not record the diplomatic Salutations line"
        )
    if not any(
        note.region_id == subject.apparatus.region_id
        and note.text == subject.apparatus.note_text
        for page in grok.pages
        for note in page.insertions
    ):
        failures.append("Grok insertion annotation does not match the recovery subject")
    if (
        _challenge_decision(gpt_challenge, subject.historical_dispute_id).decision
        != "UNRESOLVED"
    ):
        failures.append(
            "historical GPT challenge outcome is not the recorded unresolved result"
        )
    if (
        _challenge_decision(grok_challenge, subject.historical_dispute_id).decision
        != "UNRESOLVED"
    ):
        failures.append(
            "historical Grok challenge outcome is not the recorded unresolved result"
        )
    if decision.decision != "UNRESOLVED" or decision.result_class != "UNRESOLVED":
        failures.append(
            "historical reconciliation is not the preserved unresolved record"
        )
    if reconciliation_sha256(decision) != subject.historical_reconciliation_sha256:
        failures.append("historical reconciliation hash does not match the controller")
    diagnostic_dispute = next(
        (
            item
            for item in diagnostic.disputes
            if item.dispute_id == subject.diagnostic.diagnostic_dispute_id
        ),
        None,
    )
    if diagnostic_dispute is None:
        failures.append("diagnostic dispute id is not in the diagnostic comparison")
    elif diagnostic_dispute.dispute_id == subject.subject_id:
        failures.append("diagnostic dispute was substituted for the recovery subject")
    return failures


def _hash_failures(
    root: Path, subject: HistoricalApparatusRecoverySubject
) -> list[str]:
    expected = {
        subject.gpt_first_pass.relative_path: subject.gpt_first_pass.sha256,
        subject.grok_first_pass.relative_path: subject.grok_first_pass.sha256,
        subject.gpt_challenge_relative_path: subject.gpt_challenge_sha256,
        subject.grok_challenge_relative_path: subject.grok_challenge_sha256,
        subject.diagnostic.diagnostic_relative_path: subject.diagnostic.diagnostic_comparison_sha256,
        subject.source_image_filename: subject.source_image_sha256,
        "comparison/comparison.json": subject.historical_comparison_sha256,
    }
    failures: list[str] = []
    for relative, digest in expected.items():
        try:
            found = sha256_bytes(_read(_file(root, relative)))
        except (OSError, HumanVerificationIntegrityError) as exc:
            failures.append(str(exc))
            continue
        if found != digest:
            failures.append(f"evidence hash mismatch for {relative}")
    return failures


def _historical_dispute(comparison: ComparisonFile):
    found = [
        item
        for item in comparison.disputes
        if item.gpt_text == HISTORICAL_GPT and item.grok_text == HISTORICAL_GROK
    ]
    if len(found) != 1:
        raise HumanVerificationIntegrityError(
            "the historical empty-versus-à dispute is not uniquely preserved"
        )
    return found[0]


def _historical_decision(
    decisions: list[ReconciledDecision], dispute_id: str
) -> ReconciledDecision:
    found = [item for item in decisions if item.dispute_id == dispute_id]
    if len(found) != 1:
        raise HumanVerificationIntegrityError(
            "historical reconciliation is missing or duplicated"
        )
    return found[0]


def _alignment(comparison: ComparisonFile, diagnostic: ComparisonFile):
    historical = [
        item
        for item in comparison.alignments
        if item.gpt_text == DIPLOMATIC_GPT and item.grok_text == DIPLOMATIC_GROK
    ]
    diagnostic_items = [
        item
        for item in diagnostic.alignments
        if item.gpt_text == DIPLOMATIC_GPT and item.grok_text == DIPLOMATIC_GROK
    ]
    if len(historical) != 1 or len(diagnostic_items) != 1:
        raise HumanVerificationIntegrityError(
            "the Salutations alignment is not uniquely recorded"
        )
    if historical[0].alignment_id != diagnostic_items[0].alignment_id:
        raise HumanVerificationIntegrityError(
            "diagnostic alignment id does not match the historical comparison"
        )
    return historical[0]


def _diagnostic_dispute_id(diagnostic: ComparisonFile) -> str:
    found = [
        item
        for item in diagnostic.disputes
        if item.gpt_text == HISTORICAL_GPT and item.grok_text == HISTORICAL_GROK
    ]
    if len(found) != 1:
        raise HumanVerificationIntegrityError(
            "diagnostic comparison does not preserve one unlinked insertion dispute"
        )
    return found[0].dispute_id


def _line(output: FirstPassOutput, region_id: str, text: str) -> bool:
    for page in output.pages:
        for region in page.regions:
            if region.region_id != region_id:
                continue
            if any(line.text == text for line in region.lines):
                return True
    return False


def _first_pass(payload: bytes, provider: str) -> FirstPassOutput:
    try:
        output = FirstPassOutput.model_validate_json(payload)
    except ValidationError as exc:
        raise HumanVerificationIntegrityError(
            f"{provider} first pass does not match the schema"
        ) from exc
    if output.provider != provider or output.stage != "first_pass":
        raise HumanVerificationIntegrityError(
            f"{provider} first pass identity does not match"
        )
    return output


def _challenge(payload: bytes, provider: str) -> ChallengeOutput:
    try:
        output = ChallengeOutput.model_validate_json(payload)
    except ValidationError as exc:
        raise HumanVerificationIntegrityError(
            f"{provider} challenge output does not match the schema"
        ) from exc
    if output.provider != provider or output.stage != "challenge":
        raise HumanVerificationIntegrityError(
            f"{provider} challenge identity does not match"
        )
    return output


def _challenge_decision(output: ChallengeOutput, dispute_id: str):
    found = [item for item in output.decisions if item.dispute_id == dispute_id]
    if len(found) != 1:
        raise HumanVerificationIntegrityError(
            "historical challenge decision is missing or duplicated"
        )
    return found[0]


def _state(reviews_dir: Path, batch_id: str) -> ReviewBatchState:
    path = controller_dir(reviews_dir, batch_id) / "state.json"
    try:
        state = ReviewBatchState.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise HumanVerificationIntegrityError(
            "review checkpoint is not readable"
        ) from exc
    if state.batch_id != batch_id:
        raise HumanVerificationIntegrityError(
            "review checkpoint is for a different batch"
        )
    return state


def _file(root: Path, relative: str) -> Path:
    if relative.startswith(("/", "\\")) or ".." in Path(relative).parts:
        raise HumanVerificationIntegrityError(
            "recovery evidence path escapes the document"
        )
    return contained(root, root / relative)


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise HumanVerificationIntegrityError(
            f"recovery evidence is not readable: {path.name}"
        ) from exc
