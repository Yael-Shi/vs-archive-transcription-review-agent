"""Localization inputs for a pending reconciled review.

The November contract still localizes one dispute on one page image and does
not choose a reading. This module builds that input without a learning
candidate and without closure or finalization. Region ids stay labeled by
provider. They are not pixel positions, and the same id string in two
provider files is not the same region.

A model rectangle that passes geometry checks is still not proof that the
handwriting inside it is the disputed occurrence.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from transcription_review_agent.bundling.hashing import sha256_bytes, sha256_text
from transcription_review_agent.bundling.publish import canonical_json
from transcription_review_agent.constants import SHA256_PATTERN
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPathError,
)
from transcription_review_agent.review.human_verification import (
    EvidenceCase,
    HumanReviewEvidence,
    load_human_review_evidence,
)
from transcription_review_agent.review.models import (
    ComparisonFile,
    Dispute,
    FirstPassOutput,
    PageTranscription,
    RegionAlignment,
)
from transcription_review_agent.review.paths import (
    contained,
    controller_dir,
    document_root,
)
from transcription_review_agent.review.reproducible_localization import (
    ModelResponse,
    PilotCase,
    _OUTPUT_SCHEMA,
    interpret_model_output,
    render_prompt,
)
from transcription_review_agent.review.reproducible_localization import (
    _image_dimensions as image_dimensions,
)
from transcription_review_agent.review.runtime import ReviewBatchState, find_document
from transcription_review_agent.review.visual_localization import (
    DISPUTE_ID_PATTERN,
    OCCURRENCE_WITHHELD_EXPLANATION,
    ProposalProvenance,
    VisualProposal,
)

PENDING_SCHEMA: Literal["pending-visual-proposal-v1"] = "pending-visual-proposal-v1"
PENDING_PROMPT = "pending-review-localization-context-1"
PENDING_METHOD = "pending-review-localization-1"
_WORD = re.compile(r"\w+", flags=re.UNICODE)
_PROTECTED_MARKERS = (
    "/desktop_pilot/doc482_e2e_01",
    "/doc482_phase4_preview/acceptance",
    "/doc482_phase4_preview/diagnostic",
)


class ProviderRegionRef(BaseModel):
    """A logical region id that belongs to one provider's transcription."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["gpt", "grok"]
    region_id: str = Field(min_length=1)
    role: Literal["dispute_region", "apparatus_note"]


class ContextNote(BaseModel):
    """Text that may help find an occurrence. It is not a coordinate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provenance: str = Field(min_length=1)
    text: str
    established_location: Literal[False] = False
    uncertain: bool


class PendingLocalizationInput(BaseModel):
    """One adjudicable dispute prepared for the existing localization prompt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    subject_id: str = Field(pattern=r"^lc_[0-9a-f]{20}$")
    batch_id: str
    document_id: int = Field(ge=1)
    dispute_id: str = Field(pattern=DISPUTE_ID_PATTERN)
    page_id: str
    page_image_sha256: str = Field(pattern=SHA256_PATTERN)
    page_width: int = Field(ge=1)
    page_height: int = Field(ge=1)
    image_path: str
    dispute_category: str
    requirement: Literal["required", "optional"]
    comparison_sha256: str = Field(pattern=SHA256_PATTERN)
    reconciliation_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    source_bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    gpt_text: str
    grok_text: str
    alternatives: list[tuple[str, str]]
    provider_regions: list[ProviderRegionRef]
    context_notes: list[ContextNote]
    occurrence_uncertain: bool
    learning_candidate_required: Literal[False] = False
    finalized: Literal[False] = False

    def as_pilot_case(self) -> PilotCase:
        """Readings and image identity in the historical case shape.

        ``subject_id`` is a localization subject. It is not a learning-candidate id.
        """

        return PilotCase(
            candidate_id=self.subject_id,
            dispute_id=self.dispute_id,
            document_id=self.document_id,
            page_id=self.page_id,
            page_image_sha256=self.page_image_sha256,
            page_width=self.page_width,
            page_height=self.page_height,
            dispute_category=self.dispute_category,
            gpt_text=self.gpt_text,
            grok_text=self.grok_text,
            image_path=self.image_path,
        )


class PendingProposalRecord(BaseModel):
    """One validated proposal bound to a pending dispute and one image."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["pending-visual-proposal-v1"] = PENDING_SCHEMA
    batch_id: str
    document_id: int = Field(ge=1)
    dispute_id: str
    comparison_sha256: str = Field(pattern=SHA256_PATTERN)
    reconciliation_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    source_bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    request_sha256: str = Field(pattern=SHA256_PATTERN)
    prompt_sha256: str = Field(pattern=SHA256_PATTERN)
    occurrence_uncertain: bool
    synthetic_fixture: bool = False
    proposal: VisualProposal


class PendingProposalSidecar(BaseModel):
    """Proposals for a pending review. This file is not a decision journal."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["pending-visual-proposal-v1"] = PENDING_SCHEMA
    packet_role: Literal["PENDING_VISUAL_PROPOSAL_SIDECAR"] = (
        "PENDING_VISUAL_PROPOSAL_SIDECAR"
    )
    human_verified_count: Literal[0] = 0
    decision_ledger_written: Literal[False] = False
    records: list[PendingProposalRecord]


def subject_id(dispute_id: str, comparison_sha256: str) -> str:
    """Stable localization subject. Not a learning-candidate id."""

    digest = sha256_text(
        f"pending-localization-subject-v1\n{dispute_id}\n{comparison_sha256}"
    )
    return "lc_" + digest[:20]


def render_pending_prompt(item: PendingLocalizationInput) -> str:
    """Historical localization prompt plus context that is not a decision."""

    base = render_prompt(item.as_pilot_case())
    lines = [
        PENDING_PROMPT,
        "Context below is text already stored. It is not a pixel location.",
        "Do not choose which reading is correct and do not correct the text.",
        "Do not transcribe the page. Locate the disputed handwriting only.",
        "Prefer a line or a short phrase over an unsupported tight word box.",
        "Region ids are logical labels. They are not coordinates.",
        "The same region id in two provider files is not the same region.",
        "recorded_alternatives:",
    ]
    for role, text in item.alternatives:
        lines.append(f"{role}: {text}")
    lines.append("context_notes:")
    if not item.context_notes:
        lines.append("(none)")
    for note in item.context_notes:
        certainty = "uncertain" if note.uncertain else "stored_text"
        lines.append(f"[{certainty}] {note.provenance}: {note.text}")
    if item.occurrence_uncertain:
        lines.extend(
            [
                "occurrence_identity: UNCERTAIN",
                "More than one occurrence may match, or the stored span may be",
                "the wrong provider region. Return AMBIGUOUS with each plausible",
                "region, or NOT_FOUND. Do not return PROPOSED for an arbitrary hit.",
            ]
        )
    else:
        lines.extend(
            [
                "occurrence_identity: TEXT_DISTINCTIVE",
                "Return PROPOSED for one useful region, AMBIGUOUS when several",
                "regions remain plausible, or NOT_FOUND when none is reliable.",
            ]
        )
    prompt = base + "\n" + "\n".join(lines) + "\n"
    return prompt


def pending_request_sha256(item: PendingLocalizationInput, prompt: str) -> str:
    """Identity of one pending localization request, including context."""

    payload = "\n".join(
        [
            PENDING_SCHEMA,
            item.subject_id,
            item.dispute_id,
            item.batch_id,
            str(item.document_id),
            item.page_id,
            item.page_image_sha256,
            item.comparison_sha256,
            "" if item.reconciliation_sha256 is None else item.reconciliation_sha256,
            item.gpt_text,
            item.grok_text,
            prompt,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_pending_localization_inputs(
    reviews_dir: Path, batch_id: str, document_id: int
) -> list[PendingLocalizationInput]:
    """Adjudicable cases only. Technical equivalence and non-substantive stay out.

    Reading the review does not write a learning candidate, close a challenge,
    or finalize the document.
    """

    evidence = load_human_review_evidence(reviews_dir, batch_id, document_id)
    root = document_root(reviews_dir, batch_id, document_id)
    comparison = _load_comparison(root, evidence.comparison_sha256)
    contained(reviews_dir, root)
    state = ReviewBatchState.model_validate_json(_state_text(reviews_dir, batch_id))
    document = find_document(state, document_id)
    pages = {page.page_id: page for page in document.pages}
    gpt_pages, grok_pages = _load_first_passes(root, document_id)
    disputes = {item.dispute_id: item for item in comparison.disputes}
    prepared: list[PendingLocalizationInput] = []
    for case in evidence.cases:
        if not case.adjudicable or case.presentation != "ordinary":
            continue
        dispute = disputes.get(case.dispute_id)
        if dispute is None:
            raise ReviewIntegrityError(
                f"{case.dispute_id} is missing from the comparison"
            )
        page = pages.get(case.page_id)
        if page is None:
            raise ReviewIntegrityError(f"{case.page_id} is missing from the review")
        image = contained(root, root / "input" / page.original_filename)
        data = _read_image(image, page.sha256, page.width, page.height)
        prepared.append(
            _one_input(
                evidence,
                case,
                dispute,
                comparison,
                image=image,
                image_bytes=data,
                gpt_page=gpt_pages.get(case.page_id),
                grok_page=grok_pages.get(case.page_id),
            )
        )
    return prepared


def interpret_pending_output(
    item: PendingLocalizationInput,
    payload: str,
    *,
    tool: str,
    model_id: str,
) -> VisualProposal:
    """Validate one reply. An uncertain occurrence cannot become one chosen box."""

    prompt = render_pending_prompt(item)
    request_sha = pending_request_sha256(item, prompt)
    response = ModelResponse(text=payload, model_id=model_id, tool=tool)
    proposal = interpret_model_output(item.as_pilot_case(), payload, response)
    proposal = _retarget_request(proposal, request_sha)
    if item.occurrence_uncertain and proposal.status == "PROPOSED":
        return _rejected_unique_box(item, request_sha, tool, model_id)
    return proposal


def proposal_path(root: Path) -> Path:
    """Sidecar location under a review document or an isolated output root."""

    return root / "localization" / "pending_visual_proposals.json"


def store_pending_proposal(
    path: Path, record: PendingProposalRecord
) -> PendingProposalSidecar:
    """Append one dispute. An existing different record for that dispute stays."""

    _refuse_protected(path)
    if path.is_file():
        sidecar = load_pending_sidecar(path)
        for existing in sidecar.records:
            if existing.dispute_id != record.dispute_id:
                continue
            if existing.model_dump(mode="json") == record.model_dump(mode="json"):
                return sidecar
            raise ReviewIntegrityError(
                "refusing to replace an accepted localization proposal"
            )
        sidecar.records.append(record)
    else:
        sidecar = PendingProposalSidecar(records=[record])
    _create_or_replace_sidecar(path, sidecar)
    return sidecar


def load_pending_sidecar(path: Path) -> PendingProposalSidecar:
    try:
        return PendingProposalSidecar.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise ReviewIntegrityError(
            "pending localization sidecar does not match the schema"
        ) from exc


def proposals_for_workspace(
    path: Path | None,
    cases: list[EvidenceCase],
    *,
    page_sha256: str,
    page_width: int,
    page_height: int,
    comparison_sha256: str,
) -> dict[str, PendingProposalRecord]:
    """Proposals whose image and comparison match the page being displayed.

    A missing file means localization has not been performed. A hash or
    comparison mismatch is an integrity failure, not a drawing on the wrong image.
    """

    if path is None or not path.is_file():
        return {}
    sidecar = load_pending_sidecar(path)
    by_dispute = {case.dispute_id: case for case in cases}
    found: dict[str, PendingProposalRecord] = {}
    for record in sidecar.records:
        case = by_dispute.get(record.dispute_id)
        if case is None:
            continue
        if (
            record.comparison_sha256 != comparison_sha256
            or record.comparison_sha256 != case.comparison_sha256
            or record.reconciliation_sha256 != case.reconciliation_sha256
            or record.proposal.page_image_sha256 != page_sha256
            or record.proposal.page_width != page_width
            or record.proposal.page_height != page_height
            or record.proposal.dispute_id != record.dispute_id
        ):
            raise ReviewIntegrityError(
                "localization proposal does not match the displayed page"
            )
        if record.dispute_id in found:
            raise ReviewIntegrityError("localization proposals repeat a dispute")
        found[record.dispute_id] = record
    return found


def output_schema_text() -> str:
    """The historical localization JSON schema. Desktop does not invent another."""

    return _OUTPUT_SCHEMA


def bind_record(
    item: PendingLocalizationInput, proposal: VisualProposal, *, synthetic: bool
) -> PendingProposalRecord:
    """Attach comparison identity. Geometry was already validated."""

    if (
        proposal.dispute_id != item.dispute_id
        or proposal.page_image_sha256 != item.page_image_sha256
        or proposal.page_width != item.page_width
        or proposal.page_height != item.page_height
        or proposal.candidate_id != item.subject_id
        or proposal.eligible_for_authoritative_learning
        or proposal.human_verification_status != "NOT_VERIFIED"
        or proposal.location_authority != "MODEL_PROPOSED"
    ):
        raise ReviewIntegrityError(
            "localization proposal does not match the pending dispute"
        )
    prompt = render_pending_prompt(item)
    request_sha = pending_request_sha256(item, prompt)
    if proposal.provenance.request_sha256 != request_sha:
        raise ReviewIntegrityError(
            "localization proposal was prepared for a different request"
        )
    return PendingProposalRecord(
        batch_id=item.batch_id,
        document_id=item.document_id,
        dispute_id=item.dispute_id,
        comparison_sha256=item.comparison_sha256,
        reconciliation_sha256=item.reconciliation_sha256,
        source_bundle_sha256=item.source_bundle_sha256,
        request_sha256=request_sha,
        prompt_sha256=sha256_text(prompt),
        occurrence_uncertain=item.occurrence_uncertain,
        synthetic_fixture=synthetic,
        proposal=proposal,
    )


def _one_input(
    evidence: HumanReviewEvidence,
    case: EvidenceCase,
    dispute: Dispute,
    comparison: ComparisonFile,
    *,
    image: Path,
    image_bytes: bytes,
    gpt_page: PageTranscription | None,
    grok_page: PageTranscription | None,
) -> PendingLocalizationInput:
    width, height = image_dimensions(image_bytes)
    regions = _provider_regions(dispute, gpt_page, grok_page)
    notes, uncertain = _context_notes(dispute, comparison, gpt_page, grok_page)
    alternatives: list[tuple[str, str]] = [
        (str(alternative.provenance.role), alternative.text)
        for alternative in case.alternatives
    ]
    if case.requirement == "required":
        requirement: Literal["required", "optional"] = "required"
    elif case.requirement == "optional":
        requirement = "optional"
    else:
        raise ReviewIntegrityError(f"{case.dispute_id} is not an adjudicable case")
    return PendingLocalizationInput(
        subject_id=subject_id(case.dispute_id, case.comparison_sha256),
        batch_id=evidence.batch_id,
        document_id=evidence.document_id,
        dispute_id=case.dispute_id,
        page_id=case.page_id,
        page_image_sha256=sha256_bytes(image_bytes),
        page_width=width,
        page_height=height,
        image_path=str(image),
        dispute_category=case.category,
        requirement=requirement,
        comparison_sha256=case.comparison_sha256,
        reconciliation_sha256=case.reconciliation_sha256,
        source_bundle_sha256=case.source_bundle_sha256,
        gpt_text=dispute.gpt_text,
        grok_text=dispute.grok_text,
        alternatives=alternatives,
        provider_regions=regions,
        context_notes=notes,
        occurrence_uncertain=uncertain,
    )


def _provider_regions(
    dispute: Dispute,
    gpt_page: PageTranscription | None,
    grok_page: PageTranscription | None,
) -> list[ProviderRegionRef]:
    refs = [
        ProviderRegionRef(provider="gpt", region_id=region_id, role="dispute_region")
        for region_id in dispute.gpt_region_ids
    ]
    refs.extend(
        ProviderRegionRef(provider="grok", region_id=region_id, role="dispute_region")
        for region_id in dispute.grok_region_ids
    )
    for provider, page in (("gpt", gpt_page), ("grok", grok_page)):
        if page is None:
            continue
        for note in (*page.insertions, *page.cancellations, *page.marginal_notes):
            if note.text in {dispute.gpt_text, dispute.grok_text} and note.text.strip():
                refs.append(
                    ProviderRegionRef(
                        provider=provider,  # type: ignore[arg-type]
                        region_id=note.region_id,
                        role="apparatus_note",
                    )
                )
    return refs


def _context_notes(
    dispute: Dispute,
    comparison: ComparisonFile,
    gpt_page: PageTranscription | None,
    grok_page: PageTranscription | None,
) -> tuple[list[ContextNote], bool]:
    notes: list[ContextNote] = []
    matched = [
        item
        for item in comparison.alignments
        if item.page_id == dispute.page_id
        and item.gpt_text == dispute.gpt_text
        and item.grok_text == dispute.grok_text
    ]
    for item in matched:
        notes.append(
            ContextNote(
                provenance=f"comparison.alignment:{item.alignment_id}",
                text=_clip(item.gpt_text or item.grok_text),
                uncertain=False,
            )
        )
        notes.extend(_neighbors(comparison, item))
    collision = _apparatus_collision(dispute, gpt_page, grok_page)
    if collision:
        notes.extend(collision)
    uncertain = occurrence_identity_uncertain(
        dispute,
        comparison,
        gpt_page,
        grok_page,
        collision,
    )
    if not matched and not collision:
        notes.append(
            ContextNote(
                provenance="comparison.dispute_text",
                text=_clip(dispute.gpt_text or dispute.grok_text),
                uncertain=uncertain,
            )
        )
    return notes, uncertain


def _neighbors(
    comparison: ComparisonFile, current: RegionAlignment
) -> list[ContextNote]:
    notes: list[ContextNote] = []
    for other in comparison.alignments:
        if other.page_id != current.page_id:
            continue
        if abs(other.sequence - current.sequence) != 1:
            continue
        if (
            other.gpt_region_ids != current.gpt_region_ids
            or other.grok_region_ids != current.grok_region_ids
        ):
            continue
        text = other.gpt_text or other.grok_text
        if not text.strip():
            continue
        notes.append(
            ContextNote(
                provenance=f"comparison.neighbor:{other.alignment_id}",
                text=_clip(text),
                uncertain=False,
            )
        )
    return notes


def _apparatus_collision(
    dispute: Dispute,
    gpt_page: PageTranscription | None,
    grok_page: PageTranscription | None,
) -> list[ContextNote]:
    """A stored dispute whose note region is not that provider's own region.

    Historical comparison could attach a note because the raw region-id
    string also occurred in the other provider's file. The note is kept
    with both texts. Neither text is a confirmed location.
    """

    notes: list[ContextNote] = []
    pages = {"gpt": gpt_page, "grok": grok_page}
    own_ids = {
        "gpt": set(dispute.gpt_region_ids),
        "grok": set(dispute.grok_region_ids),
    }
    readings = {dispute.gpt_text, dispute.grok_text}
    for provider, page in pages.items():
        if page is None:
            continue
        other = "grok" if provider == "gpt" else "gpt"
        for note in (*page.insertions, *page.cancellations, *page.marginal_notes):
            if note.text not in readings or not note.text.strip():
                continue
            shared = note.region_id in own_ids[other]
            misplaced = note.region_id not in own_ids[provider]
            if not shared and not misplaced:
                line = _region_lines(page, note.region_id)
                if line:
                    notes.append(
                        ContextNote(
                            provenance=f"{provider}.apparatus_region:{note.region_id}",
                            text=_clip(line),
                            uncertain=False,
                        )
                    )
                continue
            notes.append(
                ContextNote(
                    provenance=(
                        f"{provider}.apparatus_note:{note.region_id}:"
                        "region_id_not_provider_scoped"
                    ),
                    text=note.text,
                    uncertain=True,
                )
            )
            line = _region_lines(page, note.region_id)
            if line:
                notes.append(
                    ContextNote(
                        provenance=f"{provider}.diplomatic_region:{note.region_id}",
                        text=_clip(line),
                        uncertain=True,
                    )
                )
            other_page = pages[other]
            if other_page is not None and note.region_id in own_ids[other]:
                other_line = _region_lines(other_page, note.region_id)
                if other_line:
                    notes.append(
                        ContextNote(
                            provenance=(
                                f"{other}.region_id_string:{note.region_id}:"
                                "not_the_same_region"
                            ),
                            text=_clip(other_line),
                            uncertain=True,
                        )
                    )
    return notes


def _region_lines(page: PageTranscription, region_id: str) -> str:
    for region in page.regions:
        if region.region_id == region_id:
            return " | ".join(line.text for line in region.lines)
    return ""


def occurrence_identity_uncertain(
    dispute: Dispute,
    comparison: ComparisonFile,
    gpt_page: PageTranscription | None,
    grok_page: PageTranscription | None,
    collision: list[ContextNote] | None = None,
) -> bool:
    """True when the recorded text does not identify one intended occurrence.

    Reading length is not evidence. One identifiable occurrence still does
    not show that a later rectangle contains the handwriting.
    """

    notes = (
        _apparatus_collision(dispute, gpt_page, grok_page)
        if collision is None
        else collision
    )
    if any(note.uncertain for note in notes):
        return True
    readings = [dispute.gpt_text.strip(), dispute.grok_text.strip()]
    present = [reading for reading in readings if reading]
    if not present:
        return True
    passages = [
        alignment
        for alignment in comparison.alignments
        if alignment.page_id == dispute.page_id
        and _alignment_mentions(alignment, present)
    ]
    if passages:
        if len(passages) != 1:
            return True
        return not _one_passage(passages[0], dispute.gpt_text, dispute.grok_text)
    return not _regions_identify(dispute, gpt_page, grok_page)


def _alignment_mentions(alignment: RegionAlignment, readings: list[str]) -> bool:
    return any(
        _word_count(alignment.gpt_text, reading)
        or _word_count(alignment.grok_text, reading)
        for reading in readings
    )


def _one_passage(alignment: RegionAlignment, gpt_text: str, grok_text: str) -> bool:
    """True when each recorded reading occurs once on its own side of one span."""

    for reading, side in (
        (gpt_text.strip(), alignment.gpt_text),
        (grok_text.strip(), alignment.grok_text),
    ):
        if not reading:
            continue
        if _word_count(side, reading) != 1:
            return False
    return True


def _regions_identify(
    dispute: Dispute,
    gpt_page: PageTranscription | None,
    grok_page: PageTranscription | None,
) -> bool:
    """True when each reading occurs once, in the dispute's own region.

    Used when no alignment span contains the reading. A second region that
    also contains it is another plausible context.
    """

    sides = (
        (
            "gpt",
            dispute.gpt_text.strip(),
            gpt_page,
            dispute.gpt_region_ids,
            grok_page,
            dispute.grok_region_ids,
        ),
        (
            "grok",
            dispute.grok_text.strip(),
            grok_page,
            dispute.grok_region_ids,
            gpt_page,
            dispute.gpt_region_ids,
        ),
    )
    saw_reading = False
    for _side, reading, page, cited, other_page, other_cited in sides:
        if not reading:
            continue
        saw_reading = True
        if page is None:
            return False
        hits = _page_hits(page, reading)
        if len(hits) != 1 or hits[0][1] != 1:
            return False
        if cited and hits[0][0] not in cited:
            return False
        if other_page is None:
            continue
        for region_id, count in _page_hits(other_page, reading):
            if count != 1 or not other_cited or region_id not in other_cited:
                return False
    return saw_reading


def _page_hits(page: PageTranscription, reading: str) -> list[tuple[str, int]]:
    hits: list[tuple[str, int]] = []
    for region in page.regions:
        text = "\n".join(line.text for line in region.lines)
        count = _word_count(text, reading)
        if count:
            hits.append((region.region_id, count))
    return hits


def _word_count(text: str, reading: str) -> int:
    words = _WORD.findall(text)
    needle = _WORD.findall(reading)
    if not needle:
        return 0
    width = len(needle)
    return sum(
        words[index : index + width] == needle
        for index in range(0, len(words) - width + 1)
    )


def _load_comparison(root: Path, expected_sha: str) -> ComparisonFile:
    path = root / "comparison" / "comparison.json"
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ReviewIntegrityError("comparison artifact is not readable") from exc
    if sha256_bytes(data) != expected_sha:
        raise ReviewIntegrityError(
            "comparison file does not match the recorded comparison"
        )
    try:
        return ComparisonFile.model_validate_json(data)
    except ValidationError as exc:
        raise ReviewIntegrityError(
            "comparison artifact does not match the schema"
        ) from exc


def _state_text(reviews_dir: Path, batch_id: str) -> str:
    path = controller_dir(reviews_dir, batch_id) / "state.json"
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReviewIntegrityError("review checkpoint is not readable") from exc


def _load_first_passes(
    root: Path, document_id: int
) -> tuple[dict[str, PageTranscription], dict[str, PageTranscription]]:
    return (
        _pass_pages(
            root / "first_pass" / "output" / "transcription_gpt.json",
            "gpt",
            document_id,
        ),
        _pass_pages(
            root / "first_pass" / "output" / "transcription_grok.json",
            "grok",
            document_id,
        ),
    )


def _pass_pages(
    path: Path, provider: str, document_id: int
) -> dict[str, PageTranscription]:
    """Pages from one accepted first pass. A missing file leaves identity unset."""

    if not path.is_file():
        return {}
    try:
        output = FirstPassOutput.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise ReviewIntegrityError(
            f"{provider} first pass does not match the schema"
        ) from exc
    if output.provider != provider or output.document_id != document_id:
        raise ReviewIntegrityError(f"{provider} first pass is for a different document")
    pages: dict[str, PageTranscription] = {}
    for page in output.pages:
        if page.page_id in pages:
            raise ReviewIntegrityError(f"{provider} first pass repeats {page.page_id}")
        pages[page.page_id] = page
    return pages


def _read_image(path: Path, expected_sha: str, width: int, height: int) -> bytes:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ReviewIntegrityError("source page image is missing") from exc
    if sha256_bytes(data) != expected_sha:
        raise ReviewIntegrityError("source page image does not match the review record")
    parsed_width, parsed_height = image_dimensions(data)
    if parsed_width != width or parsed_height != height:
        raise ReviewIntegrityError(
            "source page dimensions do not match the review record"
        )
    return data


def _retarget_request(proposal: VisualProposal, request_sha: str) -> VisualProposal:
    provenance = proposal.provenance.model_copy(
        update={
            "request_sha256": request_sha,
            "method_version": PENDING_METHOD,
            "tool": proposal.provenance.tool,
        }
    )
    return proposal.model_copy(update={"provenance": provenance})


def _rejected_unique_box(
    item: PendingLocalizationInput, request_sha: str, tool: str, model_id: str
) -> VisualProposal:
    return VisualProposal(
        candidate_id=item.subject_id,
        dispute_id=item.dispute_id,
        document_id=item.document_id,
        page_id=item.page_id,
        page_image_sha256=item.page_image_sha256,
        page_width=item.page_width,
        page_height=item.page_height,
        dispute_category=item.dispute_category,
        status="ERROR",
        method="MODEL_PROPOSAL",
        provenance=ProposalProvenance(
            image_sha256=item.page_image_sha256,
            method_version=PENDING_METHOD,
            model_id=model_id,
            tool=tool,
            request_sha256=request_sha,
            executed=True,
        ),
        boxes=[],
        explanation=OCCURRENCE_WITHHELD_EXPLANATION,
    )


def _create_or_replace_sidecar(path: Path, sidecar: PendingProposalSidecar) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(canonical_json(sidecar), encoding="utf-8")
    temporary.replace(path)


def _refuse_protected(path: Path) -> None:
    text = str(path.resolve()).replace("\\", "/")
    for marker in _PROTECTED_MARKERS:
        if marker in text:
            raise ReviewPathError(
                "localization output must not be written into the live pilot "
                "or the operator acceptance preview"
            )


def _clip(text: str) -> str:
    compact = " ".join(text.split())
    if len(compact) <= 400:
        return compact
    return compact[:397] + "..."
