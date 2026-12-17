"""Choose which stored localization record a workspace may draw.

The choice is display-only. It does not rewrite a proposal, confirm a
location, or create another proposal store. Rejected rectangles stay out
of the displayed sidecar.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from transcription_review_agent.bundling.hashing import sha256_text
from transcription_review_agent.bundling.publish import canonical_json
from transcription_review_agent.review.errors import ReviewIntegrityError
from transcription_review_agent.review.paths import document_root
from transcription_review_agent.review.pending_localization import PendingProposalRecord

SELECTION_SCHEMA = "display-proposal-selection-v1"
SUPERSEDED_NOTE_HE = (
    "מוצגת הצעת מיקום חדשה. ההצעה הקודמת נשמרת ולא נמחקה, והיא אינה מוצגת. "
    "ההחלפה היא לתצוגה בלבד ואינה מתקנת או מאשרת את המיקום השמור."
)


class SourcedProposal(BaseModel):
    """One existing record and the display role it is allowed to have."""

    model_config = ConfigDict(extra="forbid")

    source_label: str = Field(min_length=1)
    role: str = Field(pattern=r"^(accepted|new|superseded|rejected|retained)$")
    record: PendingProposalRecord


class WithheldProposal(BaseModel):
    """A record that remains in its source and is not drawn."""

    model_config = ConfigDict(extra="forbid")

    dispute_id: str
    source_label: str
    request_sha256: str
    record_sha256: str
    role: str = Field(pattern=r"^(superseded|rejected)$")
    reason_he: str


class DisplayChoice(BaseModel):
    """The one record drawn for a dispute, with the record it replaces."""

    model_config = ConfigDict(extra="forbid")

    dispute_id: str
    displayed_source_label: str
    displayed_request_sha256: str
    displayed_record_sha256: str
    supersedes_source_label: str | None = None
    supersedes_request_sha256: str | None = None
    supersedes_record_sha256: str | None = None
    effect: str = Field(pattern=r"^display_only$", default="display_only")
    operator_note_he: str = ""


class DisplayProposalSelection(BaseModel):
    """Manifest of the display choice. It is not a proposal database."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(
        pattern=f"^{SELECTION_SCHEMA}$", default=SELECTION_SCHEMA
    )
    choices: list[DisplayChoice]
    withheld: list[WithheldProposal]


def record_sha256(record: PendingProposalRecord) -> str:
    return sha256_text(canonical_json(record))


def choose_display_proposals(
    sources: list[SourcedProposal],
) -> tuple[list[PendingProposalRecord], DisplayProposalSelection]:
    """Pick one display record per dispute. Accepted records cannot be replaced."""

    grouped: dict[str, list[SourcedProposal]] = {}
    for source in sources:
        grouped.setdefault(source.record.dispute_id, []).append(source)
    chosen: list[PendingProposalRecord] = []
    choices: list[DisplayChoice] = []
    withheld: list[WithheldProposal] = []
    for dispute_id in sorted(grouped):
        group = grouped[dispute_id]
        _refuse_duplicates(dispute_id, group)
        displayed = _displayed(dispute_id, group)
        superseded = next((item for item in group if item.role == "superseded"), None)
        for source in group:
            if source.role not in {"superseded", "rejected"}:
                continue
            withheld.append(
                WithheldProposal(
                    dispute_id=dispute_id,
                    source_label=source.source_label,
                    request_sha256=source.record.request_sha256,
                    record_sha256=record_sha256(source.record),
                    role=source.role,
                    reason_he=_withheld_reason(source.role),
                )
            )
        if displayed is None:
            continue
        note = SUPERSEDED_NOTE_HE if superseded is not None else ""
        choices.append(
            DisplayChoice(
                dispute_id=dispute_id,
                displayed_source_label=displayed.source_label,
                displayed_request_sha256=displayed.record.request_sha256,
                displayed_record_sha256=record_sha256(displayed.record),
                supersedes_source_label=None
                if superseded is None
                else superseded.source_label,
                supersedes_request_sha256=None
                if superseded is None
                else superseded.record.request_sha256,
                supersedes_record_sha256=None
                if superseded is None
                else record_sha256(superseded.record),
                operator_note_he=note,
            )
        )
        chosen.append(displayed.record)
    return chosen, DisplayProposalSelection(choices=choices, withheld=withheld)


def selection_path(reviews_dir: Path, batch_id: str, document_id: int) -> Path:
    return (
        document_root(reviews_dir, batch_id, document_id)
        / "localization"
        / "display_proposal_selection.json"
    )


def load_display_notes(
    reviews_dir: Path, batch_id: str, document_id: int
) -> dict[str, str]:
    """Hebrew display notes. A missing manifest means there is no supersession."""

    path = selection_path(reviews_dir, batch_id, document_id)
    if not path.is_file():
        return {}
    try:
        selection = DisplayProposalSelection.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise ReviewIntegrityError(
            "display proposal selection does not match the schema"
        ) from exc
    return {
        choice.dispute_id: choice.operator_note_he
        for choice in selection.choices
        if choice.operator_note_he.strip()
    }


def _refuse_duplicates(dispute_id: str, group: list[SourcedProposal]) -> None:
    for role in ("accepted", "new", "retained", "superseded"):
        if sum(item.role == role for item in group) > 1:
            raise ReviewIntegrityError(
                f"{dispute_id} has more than one {role} localization record"
            )
    if any(item.role == "accepted" for item in group) and any(
        item.role == "new" for item in group
    ):
        raise ReviewIntegrityError(
            f"refusing to replace an accepted localization proposal for {dispute_id}"
        )


def _displayed(dispute_id: str, group: list[SourcedProposal]) -> SourcedProposal | None:
    accepted = [item for item in group if item.role == "accepted"]
    fresh = [item for item in group if item.role == "new"]
    retained = [item for item in group if item.role == "retained"]
    if retained and retained[0].record.proposal.boxes:
        raise ReviewIntegrityError(
            f"{dispute_id} cannot display a rectangle from a retained record"
        )
    if accepted:
        return accepted[0]
    if fresh:
        return fresh[0]
    if retained:
        return retained[0]
    return None


def _withheld_reason(role: str) -> str:
    if role == "rejected":
        return "המלבן שנדחה לא הוצג."
    return "ההצעה הקודמת נשמרה ואינה מוצגת."
