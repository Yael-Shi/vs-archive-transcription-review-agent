"""Localization by indexed overlapping horizontal bands.

The review workflow asks a provider to choose stable band identifiers. This
process converts those identifiers to a source-image rectangle through the
manifest. The provider cannot supply that rectangle. Pixel-box replies remain
a separate contract and are not an automatic fallback.

The document 482 configuration is fixed for every request in the experiment.
Bands are 520 pixels high on the 4000-pixel page, which is 13 percent of the
page and inside the 10–15 percent starting range. Neighboring bands overlap
by 200 pixels, about one line of handwriting, so a line on a boundary remains
inside both bands. A proposed location may name at most two neighboring bands.
Their union is 840 pixels, 21 percent of the page, under the one-quarter cap.
Those numbers follow the page size and the need to show a few lines. They are
not fitted to a known target.

The derived image places band labels in a left gutter. That gutter is outside
the original page. Source coordinates always refer to the unmodified page.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from transcription_review_agent.bundling.hashing import sha256_bytes, sha256_text
from transcription_review_agent.bundling.publish import canonical_json
from transcription_review_agent.codex_desktop.models import CodexRequest
from transcription_review_agent.constants import SHA256_PATTERN
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPathError,
    ReviewUsageError,
)
from transcription_review_agent.review.jpegutil import decode_jpeg
from transcription_review_agent.review.localization import NormalizedBox
from transcription_review_agent.review.pending_localization import (
    PendingLocalizationInput,
    PendingProposalRecord,
)
from transcription_review_agent.review.pending_localization import (
    _refuse_protected as refuse_protected_output,
)
from transcription_review_agent.review.pngutil import encode_png
from transcription_review_agent.review.reproducible_localization import (
    LocalizationRunError,
    extract_model_json,
)
from transcription_review_agent.review.visual_localization import (
    OCCURRENCE_WITHHELD_EXPLANATION,
    ProposalProvenance,
    VisualProposal,
    normalize_measured_pixels,
)

METHOD_VERSION: Literal["indexed-overlapping-horizontal-bands-1"] = (
    "indexed-overlapping-horizontal-bands-1"
)
MANIFEST_SCHEMA: Literal["indexed-band-manifest-v1"] = "indexed-band-manifest-v1"
EXPERIMENT_STAGE = "indexed-band-localization-experiment"
_TASK_SCHEMA = "indexed-band-localization-task-v1"
_DERIVED_NOTE = (
    "Gutter pixels are outside the source image. "
    "Source rectangles are the band records, not positions in this file."
)
_OUTPUT_SCHEMA = """{
  "type": "object",
  "additionalProperties": false,
  "required": [
    "candidate_id",
    "dispute_id",
    "page_image_sha256",
    "manifest_sha256",
    "status",
    "selections"
  ],
  "properties": {
    "candidate_id": {"type": "string"},
    "dispute_id": {"type": "string"},
    "page_image_sha256": {"type": "string"},
    "manifest_sha256": {"type": "string"},
    "status": {"enum": ["PROPOSED", "AMBIGUOUS", "NOT_FOUND"]},
    "selections": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["band_ids"],
        "properties": {
          "band_ids": {"type": "array", "items": {"type": "string"}}
        }
      }
    }
  }
}
"""

# 5x7 glyphs. Bit 4 is the leftmost column.
_GLYPHS: dict[str, tuple[int, ...]] = {
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111),
    "3": (0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100),
    "b": (0b11110, 0b10001, 0b11110, 0b10001, 0b10001, 0b10001, 0b11110),
    "O": (0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "L": (0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111),
    "D": (0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110),
    "N": (0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001),
    "E": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111),
    "W": (0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010),
    " ": (0, 0, 0, 0, 0, 0, 0),
}


@dataclass(frozen=True, slots=True)
class BandGenerationConfig:
    """Geometry shared by every request in one experiment."""

    band_height_px: int
    overlap_px: int
    max_contiguous_bands: int
    max_union_height_numerator: int
    max_union_height_denominator: int
    gutter_px: int = 280

    @property
    def step_px(self) -> int:
        return self.band_height_px - self.overlap_px


# 520 / 4000 = 0.13. Overlap 200. Two bands union to 840, and 840 * 4 <= 4000.
EXPERIMENT_BAND_CONFIG = BandGenerationConfig(
    band_height_px=520,
    overlap_px=200,
    max_contiguous_bands=2,
    max_union_height_numerator=1,
    max_union_height_denominator=4,
    gutter_px=280,
)


class IndexedBand(BaseModel):
    """One source-image band. The identifier is the only provider-facing name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    band_id: str = Field(pattern=r"^[0-9]{2}$")
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(ge=1)
    height: int = Field(ge=1)


class DerivedVisualIdentity(BaseModel):
    """The labeled image. Its pixels are not source coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    filename: str
    sha256: str = Field(pattern=SHA256_PATTERN)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    gutter_px: int = Field(ge=1)
    gutter_side: Literal["left"] = "left"
    page_origin_x: int = Field(ge=1)
    page_origin_y: Literal[0] = 0
    note: str


class BandManifest(BaseModel):
    """Authoritative map from band identifiers to source-image rectangles."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["indexed-band-manifest-v1"] = MANIFEST_SCHEMA
    method_version: Literal["indexed-overlapping-horizontal-bands-1"] = METHOD_VERSION
    source_image_sha256: str = Field(pattern=SHA256_PATTERN)
    source_width: int = Field(ge=1)
    source_height: int = Field(ge=1)
    band_height_px: int = Field(ge=1)
    overlap_px: int = Field(ge=1)
    step_px: int = Field(ge=1)
    max_contiguous_bands: int = Field(ge=1)
    max_union_height_numerator: int = Field(ge=1)
    max_union_height_denominator: int = Field(ge=1)
    bands: list[IndexedBand]
    derived_visual: DerivedVisualIdentity


class BandSelectionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    band_ids: list[str] = Field(min_length=1)


class BandResponseBody(BaseModel):
    """Provider reply. It has no pixel rectangle."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    dispute_id: str
    page_image_sha256: str
    manifest_sha256: str
    status: Literal["PROPOSED", "AMBIGUOUS", "NOT_FOUND"]
    selections: list[BandSelectionBody]


@dataclass(frozen=True, slots=True)
class IndexedBandMaterials:
    """One derived image and the manifest that names its source bands."""

    manifest: BandManifest
    manifest_sha256: str
    derived_png: bytes
    derived_sha256: str


@dataclass(frozen=True, slots=True)
class BandValidationResult:
    """A checked reply. An unaccepted reply has no derived rectangle."""

    accepted: bool
    provider_status: str
    reason: str
    selections: tuple[tuple[str, ...], ...]
    source_rectangles: tuple[tuple[int, int, int, int], ...]
    normalized_boxes: tuple[NormalizedBox, ...]


@dataclass(frozen=True, slots=True)
class IndexedBandTaskPlan:
    """A prepared experimental task. ``executed`` stays false here."""

    stage: str
    task_id: str
    dispute_id: str
    attempt: int
    task_dir: Path
    source_image_path: Path
    derived_image_path: Path
    source_sha256: str
    derived_sha256: str
    manifest_sha256: str
    message: str
    prompt_sha256: str
    request_sha256: str
    executed: bool = False


def output_schema_text() -> str:
    """Experimental response schema. It does not accept pixel boxes."""

    return _OUTPUT_SCHEMA


def validate_config(config: BandGenerationConfig) -> None:
    """Refuse a configuration that cannot partition a page."""

    if config.band_height_px < 2 or config.overlap_px < 1:
        raise ReviewUsageError("band height and overlap must be positive")
    if config.overlap_px >= config.band_height_px:
        raise ReviewUsageError("overlap must be smaller than the band height")
    if config.max_contiguous_bands < 1:
        raise ReviewUsageError("a proposed region needs at least one band")
    if (
        config.max_union_height_numerator < 1
        or config.max_union_height_denominator < 1
        or config.max_union_height_numerator >= config.max_union_height_denominator
    ):
        raise ReviewUsageError("the union cap must be a fraction below one")
    if config.gutter_px < 80:
        raise ReviewUsageError("the band gutter is too narrow for labels")


def generate_bands(
    width: int, height: int, config: BandGenerationConfig
) -> list[IndexedBand]:
    """Partition a page into overlapping full-width bands, top to bottom."""

    validate_config(config)
    if width < 1 or height < 1:
        raise ReviewUsageError("page dimensions must be positive")
    band_height = min(config.band_height_px, height)
    step = config.step_px
    starts = [0]
    if band_height < height:
        y = 0
        while y + band_height < height:
            nxt = y + step
            if nxt + band_height >= height:
                final = height - band_height
                if final > y:
                    starts.append(final)
                break
            starts.append(nxt)
            y = nxt
    if len(starts) > 99:
        raise ReviewUsageError("band identifiers are limited to 01 through 99")
    bands = [
        IndexedBand(
            band_id=f"{index:02d}",
            x=0,
            y=start,
            width=width,
            height=band_height,
        )
        for index, start in enumerate(starts, start=1)
    ]
    _assert_partition(bands, height, config.overlap_px)
    return bands


def build_indexed_band_materials(
    image_bytes: bytes,
    config: BandGenerationConfig,
    *,
    derived_filename: str = "indexed_bands.png",
) -> IndexedBandMaterials:
    """Build the manifest and the gutter image from unmodified JPEG bytes."""

    source_sha = sha256_bytes(image_bytes)
    width, height, rows, bpp = decode_jpeg(image_bytes)
    bands = generate_bands(width, height, config)
    derived = render_indexed_visual(
        rows,
        width=width,
        bpp=bpp,
        bands=bands,
        gutter_px=config.gutter_px,
    )
    derived_sha = sha256_bytes(derived)
    manifest = BandManifest(
        source_image_sha256=source_sha,
        source_width=width,
        source_height=height,
        band_height_px=bands[0].height,
        overlap_px=config.overlap_px,
        step_px=config.step_px,
        max_contiguous_bands=config.max_contiguous_bands,
        max_union_height_numerator=config.max_union_height_numerator,
        max_union_height_denominator=config.max_union_height_denominator,
        bands=bands,
        derived_visual=DerivedVisualIdentity(
            filename=derived_filename,
            sha256=derived_sha,
            width=width + config.gutter_px,
            height=height,
            gutter_px=config.gutter_px,
            page_origin_x=config.gutter_px,
            note=_DERIVED_NOTE,
        ),
    )
    digest = sha256_text(canonical_json(manifest))
    return IndexedBandMaterials(
        manifest=manifest,
        manifest_sha256=digest,
        derived_png=derived,
        derived_sha256=derived_sha,
    )


def render_indexed_visual(
    rows: list[bytearray],
    *,
    width: int,
    bpp: int,
    bands: list[IndexedBand],
    gutter_px: int,
) -> bytes:
    """Copy the page to the right of a labeled gutter. The page pixels stay put."""

    if bpp not in {1, 3} or width < 1 or len(rows) < 1:
        raise ReviewUsageError("indexed visual needs a decoded page")
    height = len(rows)
    canvas = _blank_rows(width + gutter_px, height, bpp)
    for y, source in enumerate(rows):
        if len(source) != width * bpp:
            raise ReviewIntegrityError("decoded row does not match the page width")
        destination = canvas[y]
        page_at = gutter_px * bpp
        destination[page_at : page_at + width * bpp] = source
    _paint_separator(canvas, gutter_px, bpp)
    lanes = (24, 24 + 124)
    colors = ((20, 70, 140), (150, 55, 30))
    scale = 3 if bands[0].height >= 80 else 2
    for index, band in enumerate(bands):
        lane = lanes[index % 2]
        color = colors[index % 2]
        _fill_rect(
            canvas,
            x=lane,
            y=band.y,
            width=112,
            height=band.height,
            color=color,
            bpp=bpp,
            limit_x=gutter_px - 8,
        )
    for index, band in enumerate(bands):
        label_w, label_h = _text_size(band.band_id, scale)
        x = lanes[index % 2] + 8
        y = band.y + max(0, (band.height - label_h) // 2)
        y = min(y, height - label_h)
        _fill_rect(
            canvas,
            x=x - 2,
            y=y - 2,
            width=label_w + 4,
            height=label_h + 4,
            color=(255, 255, 255),
            bpp=bpp,
            limit_x=gutter_px - 8,
        )
        paint_text(
            canvas,
            width + gutter_px,
            bpp,
            x,
            y,
            band.band_id,
            (0, 0, 0),
            scale=scale,
        )
    return encode_png(width + gutter_px, height, canvas, bpp)


def paint_text(
    rows: list[bytearray],
    width: int,
    bpp: int,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int],
    *,
    scale: int = 3,
) -> None:
    """Draw a small bitmap label. Unknown glyphs are refused."""

    cursor = x
    for character in text:
        glyph = _GLYPHS.get(character)
        if glyph is None:
            raise ReviewUsageError(f"no bitmap glyph for {character!r}")
        for row_index, bits in enumerate(glyph):
            for column in range(5):
                if bits & (1 << (4 - column)):
                    _fill_rect(
                        rows,
                        x=cursor + column * scale,
                        y=y + row_index * scale,
                        width=scale,
                        height=scale,
                        color=color,
                        bpp=bpp,
                        limit_x=width,
                    )
        cursor += 6 * scale


def render_band_prompt(
    item: PendingLocalizationInput,
    materials: IndexedBandMaterials,
    *,
    source_filename: str,
    derived_filename: str,
    windows_source_path: str = "",
    windows_derived_path: str = "",
    transport_request_id: str,
) -> str:
    """Ask for band identifiers. Pixel rectangles and prior results are absent."""

    manifest = materials.manifest
    if manifest.source_image_sha256 != item.page_image_sha256:
        raise ReviewIntegrityError("band manifest names a different page image")
    lines = [
        METHOD_VERSION,
        "Locate the disputed handwriting by choosing indexed horizontal bands.",
        "Reply with one JSON object and no other text. Match the output schema.",
        "status is PROPOSED, AMBIGUOUS, or NOT_FOUND.",
        "PROPOSED is one selection and names one occurrence.",
        "A selection contains one band id, or two neighboring band ids when",
        "the handwriting continues from one band into the next.",
        "AMBIGUOUS lists two or more selections. Each selection is a different",
        "possible occurrence. Do not split one passage into separate selections.",
        "NOT_FOUND uses an empty selections array. Do not guess a band.",
        "Echo candidate_id, dispute_id, page_image_sha256, and manifest_sha256.",
        "Do not return pixel positions. Do not return x, y, width, or height.",
        "Band geometry is fixed by the manifest. Do not propose a different one.",
        f"candidate_id: {item.subject_id}",
        f"dispute_id: {item.dispute_id}",
        f"document_id: {item.document_id}",
        f"page_id: {item.page_id}",
        f"page_image_sha256: {item.page_image_sha256}",
        f"manifest_sha256: {materials.manifest_sha256}",
        f"page_width: {item.page_width}",
        f"page_height: {item.page_height}",
        f"dispute_category: {item.dispute_category}",
        "gpt_reading:",
        item.gpt_text,
        "grok_reading:",
        item.grok_text,
        "Do not choose which reading is correct and do not correct the text.",
        "Do not transcribe the page. Locate the disputed handwriting only.",
        "A useful selection contains the disputed line, or that line with a",
        "few neighboring lines. It does not need a tight word box.",
        "Region ids in the notes are logical labels. They are not coordinates",
        "and they are not band identifiers.",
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
                "More than one occurrence may match. Return AMBIGUOUS with each",
                "plausible band selection, or NOT_FOUND. Do not return PROPOSED.",
            ]
        )
    else:
        lines.extend(
            [
                "occurrence_identity: TEXT_DISTINCTIVE",
                "Return PROPOSED for one band selection, AMBIGUOUS when several",
                "separate regions remain plausible, or NOT_FOUND when none is.",
            ]
        )
    lines.extend(
        [
            "band_ids_top_to_bottom:",
            " ".join(band.band_id for band in manifest.bands),
            "Each band id is the two-digit label printed in the left gutter.",
            f"max_bands_in_one_selection: {manifest.max_contiguous_bands}",
            "Neighboring ids in that list may share one selection.",
            "Ids that are not neighbors are different regions, not one selection.",
            "desktop_delivery: reply_with_one_json_object",
            "Do not write any file.",
            f"stage: {EXPERIMENT_STAGE}",
            f"source_image_filename: {source_filename}",
            f"indexed_band_filename: {derived_filename}",
            f"source_image_sha256: {item.page_image_sha256}",
            f"indexed_band_sha256: {materials.derived_sha256}",
            "The indexed image is wider than the page. Its left gutter is not",
            "part of the document and is not a coordinate system.",
            "The page to the right of the gutter is a copy of the original.",
            "Read the band id printed in the gutter. Do not measure pixels.",
            "Use only the original page and that indexed image.",
        ]
    )
    if windows_source_path.strip() and windows_derived_path.strip():
        lines.extend(
            [
                f"windows_source_image_path: {windows_source_path.strip()}",
                f"windows_indexed_band_path: {windows_derived_path.strip()}",
                "Read those two images by their absolute Windows paths.",
                "Do not open any other document, task, or directory.",
            ]
        )
    lines.append(f"transport_request_id: {transport_request_id}")
    prompt = "\n".join(lines) + "\n"
    return prompt


def request_sha256(
    item: PendingLocalizationInput, materials: IndexedBandMaterials, prompt: str
) -> str:
    """Identity of one experimental request. It is not the pixel-prompt hash."""

    payload = "\n".join(
        [
            METHOD_VERSION,
            item.subject_id,
            item.dispute_id,
            item.page_image_sha256,
            materials.manifest_sha256,
            prompt,
        ]
    )
    return sha256_text(payload)


def interpret_indexed_band_response(
    item: PendingLocalizationInput,
    materials: IndexedBandMaterials,
    payload: str,
) -> BandValidationResult:
    """Map a valid band reply to source pixels. Reject everything else."""

    if (
        materials.manifest.source_width != item.page_width
        or materials.manifest.source_height != item.page_height
        or materials.manifest.source_image_sha256 != item.page_image_sha256
    ):
        raise ReviewIntegrityError(
            "band manifest does not match the localization input"
        )
    try:
        body = json.loads(extract_model_json(payload))
    except (json.JSONDecodeError, LocalizationRunError, TypeError, ValueError) as exc:
        return _rejected(f"malformed response: {exc}")
    if not isinstance(body, dict):
        return _rejected("malformed response: the reply is not an object")
    if _geometry_keys(body):
        return _rejected("response supplied coordinate geometry")
    try:
        parsed = BandResponseBody.model_validate(body)
    except ValidationError as exc:
        return _rejected(f"invalid response structure: {exc.errors()[0]['type']}")
    if parsed.candidate_id != item.subject_id or parsed.dispute_id != item.dispute_id:
        return _rejected("response names a different localization subject")
    if parsed.page_image_sha256 != item.page_image_sha256:
        return _rejected("response names a different source image")
    if parsed.manifest_sha256 != materials.manifest_sha256:
        return _rejected("response names a different band manifest")
    if parsed.status == "NOT_FOUND":
        if parsed.selections:
            return _rejected("NOT_FOUND included a band selection")
        return BandValidationResult(
            True, "NOT_FOUND", "provider reported NOT_FOUND", (), (), ()
        )
    if parsed.status == "PROPOSED" and len(parsed.selections) != 1:
        return _rejected("PROPOSED must name exactly one selection")
    if parsed.status == "AMBIGUOUS" and len(parsed.selections) < 2:
        return _rejected("AMBIGUOUS must name at least two selections")
    if item.occurrence_uncertain and parsed.status == "PROPOSED":
        return _rejected(OCCURRENCE_WITHHELD_EXPLANATION)
    try:
        mapped = [
            _map_selection(item, materials.manifest, selection.band_ids)
            for selection in parsed.selections
        ]
    except _SelectionRejected as exc:
        return _rejected(str(exc))
    if parsed.status == "AMBIGUOUS":
        try:
            _assert_distinct_alternatives(mapped)
        except _SelectionRejected as exc:
            return _rejected(str(exc))
    rectangles = tuple(item_rect for item_rect, _ids, _span in mapped)
    boxes = []
    for rectangle in rectangles:
        x, y, rect_w, rect_h = rectangle
        try:
            boxes.append(
                normalize_measured_pixels(
                    x=x,
                    y=y,
                    width=rect_w,
                    height=rect_h,
                    page_width=item.page_width,
                    page_height=item.page_height,
                )
            )
        except ReviewIntegrityError as exc:
            return _rejected(str(exc))
    distinct = {(box.x, box.y, box.width, box.height) for box in boxes}
    if len(distinct) != len(boxes):
        return _rejected("selections collapse to the same source rectangle")
    return BandValidationResult(
        True,
        parsed.status,
        "band ids mapped through the manifest",
        tuple(ids for _rect, ids, _span in mapped),
        rectangles,
        tuple(boxes),
    )


def build_experimental_record(
    item: PendingLocalizationInput,
    materials: IndexedBandMaterials,
    prompt: str,
    result: BandValidationResult,
    *,
    tool: str,
    model_id: str,
    synthetic: bool,
) -> PendingProposalRecord:
    """Store a derived proposal. The rectangle is not a model-drawn box."""

    if not result.accepted or result.provider_status not in {
        "PROPOSED",
        "AMBIGUOUS",
        "NOT_FOUND",
    }:
        raise ReviewUsageError("an unaccepted band reply is not a proposal")
    request_sha = request_sha256(item, materials, prompt)
    if result.provider_status == "PROPOSED":
        shown = "+".join(result.selections[0])
        explanation = (
            f"{METHOD_VERSION}. Source rectangle derived from selected bands "
            f"{shown}. The model did not supply pixel coordinates."
        )
    elif result.provider_status == "AMBIGUOUS":
        shown = " | ".join("+".join(selection) for selection in result.selections)
        explanation = (
            f"{METHOD_VERSION}. Separate regions were not merged: {shown}. "
            "Rectangles were derived from those band ids."
        )
    else:
        explanation = (
            f"{METHOD_VERSION}. The provider reported NOT_FOUND and selected no band."
        )
    if len(explanation) > 400:
        raise ReviewIntegrityError("band proposal explanation exceeds the stored limit")
    proposal = VisualProposal(
        candidate_id=item.subject_id,
        dispute_id=item.dispute_id,
        document_id=item.document_id,
        page_id=item.page_id,
        page_image_sha256=item.page_image_sha256,
        page_width=item.page_width,
        page_height=item.page_height,
        dispute_category=item.dispute_category,
        status=result.provider_status,  # type: ignore[arg-type]
        method="MODEL_PROPOSAL",
        provenance=ProposalProvenance(
            image_sha256=item.page_image_sha256,
            method_version=METHOD_VERSION,
            model_id=model_id,
            tool=tool,
            request_sha256=request_sha,
            executed=True,
        ),
        boxes=list(result.normalized_boxes),
        explanation=explanation,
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


def prepare_indexed_band_task(
    item: PendingLocalizationInput,
    task_dir: Path,
    materials: IndexedBandMaterials,
    *,
    attempt: int = 1,
    windows_source_path: str = "",
    windows_derived_path: str = "",
    transport_request_id: str = "",
) -> IndexedBandTaskPlan:
    """Write the page, the gutter image, and the prompt. Nothing is sent."""

    refuse_protected_output(task_dir)
    if attempt < 1:
        raise ReviewUsageError("localization attempt starts at 1")
    if task_dir.exists() and any(task_dir.iterdir()):
        raise ReviewIntegrityError(
            "refusing to overwrite an existing indexed-band task directory"
        )
    source = Path(item.image_path)
    data = source.read_bytes()
    if sha256_bytes(data) != item.page_image_sha256:
        raise ReviewIntegrityError("source image changed before band preparation")
    if materials.manifest.source_image_sha256 != item.page_image_sha256:
        raise ReviewIntegrityError("band materials were built for a different image")
    if (materials.manifest.source_width, materials.manifest.source_height) != (
        item.page_width,
        item.page_height,
    ):
        raise ReviewIntegrityError("band materials use different page dimensions")
    if sha256_bytes(materials.derived_png) != materials.derived_sha256:
        raise ReviewIntegrityError("derived band image does not match its hash")
    if sha256_text(canonical_json(materials.manifest)) != materials.manifest_sha256:
        raise ReviewIntegrityError("band manifest does not match its hash")
    task_id = (
        f"{item.batch_id}:{item.document_id}:{EXPERIMENT_STAGE}:"
        f"{item.dispute_id}:a{attempt}"
    )
    correlation = transport_request_id.strip() or task_id
    prompt = render_band_prompt(
        item,
        materials,
        source_filename=source.name,
        derived_filename=materials.manifest.derived_visual.filename,
        windows_source_path=windows_source_path,
        windows_derived_path=windows_derived_path,
        transport_request_id=correlation,
    )
    task_dir.mkdir(parents=True)
    image_path = task_dir / "input" / source.name
    derived_path = task_dir / "input" / materials.manifest.derived_visual.filename
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(data)
    derived_path.write_bytes(materials.derived_png)
    if sha256_bytes(image_path.read_bytes()) != item.page_image_sha256:
        raise ReviewIntegrityError("copied source image does not match")
    schema_path = task_dir / "model_output_schema.json"
    schema_path.write_text(output_schema_text(), encoding="utf-8")
    (task_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    (task_dir / "band_manifest.json").write_text(
        canonical_json(materials.manifest), encoding="utf-8"
    )
    manifest_body = {
        "schema_version": _TASK_SCHEMA,
        "stage": EXPERIMENT_STAGE,
        "task_id": task_id,
        "dispute_id": item.dispute_id,
        "attempt": attempt,
        "executed": False,
        "experimental_method": True,
        "production_default": False,
        "source_filename": image_path.name,
        "derived_filename": derived_path.name,
        "windows_source_path": windows_source_path,
        "windows_derived_path": windows_derived_path,
        "source_sha256": item.page_image_sha256,
        "derived_sha256": materials.derived_sha256,
        "manifest_sha256": materials.manifest_sha256,
        "page_width": item.page_width,
        "page_height": item.page_height,
        "prompt_sha256": sha256_text(prompt),
        "request_sha256": request_sha256(item, materials, prompt),
        "retries": 0,
    }
    (task_dir / "task.json").write_text(
        json.dumps(manifest_body, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return IndexedBandTaskPlan(
        stage=EXPERIMENT_STAGE,
        task_id=task_id,
        dispute_id=item.dispute_id,
        attempt=attempt,
        task_dir=task_dir,
        source_image_path=image_path,
        derived_image_path=derived_path,
        source_sha256=item.page_image_sha256,
        derived_sha256=materials.derived_sha256,
        manifest_sha256=materials.manifest_sha256,
        message=prompt,
        prompt_sha256=str(manifest_body["prompt_sha256"]),
        request_sha256=str(manifest_body["request_sha256"]),
        executed=False,
    )


def indexed_band_desktop_request(
    plan: IndexedBandTaskPlan,
    *,
    thread_id: str,
    transport_request_id: str,
) -> CodexRequest:
    """Build the send object. This function does not call the Desktop pipe."""

    if plan.stage != EXPERIMENT_STAGE or plan.executed:
        raise ReviewUsageError("indexed-band request requires a prepared task")
    if transport_request_id != plan.task_id:
        raise ReviewUsageError("indexed-band transport id must be the prepared task id")
    if not thread_id.strip():
        raise ReviewUsageError("thread id is required")
    _verify_plan_files(plan)
    if "first_pass" in plan.task_id or ":challenge:" in plan.task_id:
        raise ReviewIntegrityError("indexed-band task id collides with a review stage")
    return CodexRequest(
        thread_id=thread_id,
        request_id=transport_request_id,
        message=plan.message,
        image_sha256=(plan.source_sha256, plan.derived_sha256),
    )


class _SelectionRejected(ReviewUsageError):
    """One selection cannot be mapped. The caller keeps the raw reply."""


def _assert_partition(bands: list[IndexedBand], height: int, overlap_px: int) -> None:
    if not bands or bands[0].y != 0 or bands[-1].y + bands[-1].height != height:
        raise ReviewIntegrityError("bands do not cover the page")
    covered = [False] * height
    for band in bands:
        if band.x != 0 or band.y < 0 or band.y + band.height > height:
            raise ReviewIntegrityError("a band leaves the source image")
        for y in range(band.y, band.y + band.height):
            covered[y] = True
    if not all(covered):
        raise ReviewIntegrityError("bands leave a vertical gap")
    for earlier, later in zip(bands, bands[1:], strict=False):
        shared = earlier.y + earlier.height - later.y
        if shared < overlap_px:
            raise ReviewIntegrityError("neighboring bands do not overlap enough")
    ids = [band.band_id for band in bands]
    if len(ids) != len(set(ids)):
        raise ReviewIntegrityError("band identifiers are not unique")


def _map_selection(
    item: PendingLocalizationInput,
    manifest: BandManifest,
    band_ids: list[str],
) -> tuple[tuple[int, int, int, int], tuple[str, ...], tuple[int, int]]:
    if len(band_ids) != len(set(band_ids)):
        raise _SelectionRejected("a selection repeats a band id")
    index_of = {band.band_id: index for index, band in enumerate(manifest.bands)}
    try:
        indexes = sorted(index_of[band_id] for band_id in band_ids)
    except KeyError as exc:
        raise _SelectionRejected("selection names an unknown band id") from exc
    if indexes[-1] - indexes[0] + 1 != len(indexes):
        raise _SelectionRejected("selection is not a contiguous band group")
    if len(indexes) > manifest.max_contiguous_bands:
        raise _SelectionRejected("selection exceeds the contiguous band limit")
    chosen = [manifest.bands[index] for index in indexes]
    y0 = min(band.y for band in chosen)
    y1 = max(band.y + band.height for band in chosen)
    height = y1 - y0
    if height >= item.page_height:
        raise _SelectionRejected("selection reconstructs the entire page")
    if (
        height * manifest.max_union_height_denominator
        > item.page_height * manifest.max_union_height_numerator
    ):
        raise _SelectionRejected("selection is broader than the allowed union")
    ordered = tuple(manifest.bands[index].band_id for index in indexes)
    return (0, y0, item.page_width, height), ordered, (indexes[0], indexes[-1])


def _assert_distinct_alternatives(
    mapped: list[tuple[tuple[int, int, int, int], tuple[str, ...], tuple[int, int]]],
) -> None:
    ordered = sorted(mapped, key=lambda item: item[0][1])
    for earlier, later in zip(ordered, ordered[1:], strict=False):
        earlier_ids = set(earlier[1])
        later_ids = set(later[1])
        if earlier_ids & later_ids:
            raise _SelectionRejected(
                "ambiguous selections share a band and were not merged"
            )
        earlier_end = earlier[0][1] + earlier[0][3]
        later_start = later[0][1]
        if later_start < earlier_end:
            raise _SelectionRejected(
                "ambiguous selections overlap and were not merged or chosen"
            )
        earlier_last = earlier[2][1]
        later_first = later[2][0]
        if later_first <= earlier_last + 1:
            raise _SelectionRejected(
                "adjacent bands were returned as separate alternatives "
                "and were not merged or chosen"
            )


def _geometry_keys(body: dict[str, object]) -> bool:
    if any(key in body for key in ("boxes", "x", "y", "width", "height", "bbox")):
        return True
    selections = body.get("selections")
    if not isinstance(selections, list):
        return False
    for selection in selections:
        if isinstance(selection, dict) and any(
            key in selection for key in ("x", "y", "width", "height", "bbox", "boxes")
        ):
            return True
    return False


def _rejected(reason: str) -> BandValidationResult:
    return BandValidationResult(False, "", reason, (), (), ())


def _verify_plan_files(plan: IndexedBandTaskPlan) -> None:
    try:
        manifest = json.loads((plan.task_dir / "task.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReviewIntegrityError("indexed-band task manifest is missing") from exc
    if (
        manifest.get("stage") != EXPERIMENT_STAGE
        or manifest.get("executed") is not False
    ):
        raise ReviewIntegrityError("indexed-band task manifest is not a prepared task")
    if sha256_bytes(plan.source_image_path.read_bytes()) != plan.source_sha256:
        raise ReviewIntegrityError("source image bytes changed after preparation")
    if sha256_bytes(plan.derived_image_path.read_bytes()) != plan.derived_sha256:
        raise ReviewIntegrityError("derived band image changed after preparation")
    if manifest.get("source_sha256") != plan.source_sha256:
        raise ReviewPathError("indexed-band manifest names a different source image")


def _blank_rows(width: int, height: int, bpp: int) -> list[bytearray]:
    row = bytearray([255]) * (width * bpp)
    return [bytearray(row) for _ in range(height)]


def _paint_separator(rows: list[bytearray], gutter_px: int, bpp: int) -> None:
    for row in rows:
        for x in range(gutter_px - 6, gutter_px):
            _put(row, x, bpp, (0, 0, 0))


def _fill_rect(
    rows: list[bytearray],
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    color: tuple[int, int, int],
    bpp: int,
    limit_x: int,
    limit_y: int | None = None,
) -> None:
    if width < 1 or height < 1:
        return
    bottom = len(rows) if limit_y is None else min(limit_y, len(rows))
    y0 = max(0, y)
    y1 = min(bottom, y + height)
    x0 = max(0, x)
    x1 = min(limit_x, x + width)
    for row_index in range(y0, y1):
        row = rows[row_index]
        for column in range(x0, x1):
            _put(row, column, bpp, color)


def _put(row: bytearray, x: int, bpp: int, color: tuple[int, int, int]) -> None:
    if bpp == 1:
        row[x] = (color[0] + color[1] + color[2]) // 3
        return
    start = x * 3
    row[start : start + 3] = bytes(color)


def _text_size(text: str, scale: int) -> tuple[int, int]:
    return 6 * scale * len(text) - scale, 7 * scale
