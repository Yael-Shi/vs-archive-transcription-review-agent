"""Occurrence identity is evidence about which passage is meant.

It is not a word-count rule, and it is not evidence that a rectangle
contains the handwriting.
"""

from __future__ import annotations

import json

from transcription_review_agent.review.models import (
    ApparatusNote,
    ComparisonFile,
    CoverageReport,
    Dispute,
    DisputeCategory,
    LineReading,
    PageTranscription,
    RegionAlignment,
    TextRegion,
)
from transcription_review_agent.review.pending_localization import (
    PendingLocalizationInput,
    interpret_pending_output,
    occurrence_identity_uncertain,
)
from transcription_review_agent.review.visual_localization import (
    OCCURRENCE_WITHHELD_EXPLANATION,
)

SHA = "ab" * 32
SHORT = "à la gare"
LONG = "Je te prie d envoyer les feuilles du dossier"


def _region(region_id: str, order: int, text: str) -> TextRegion:
    return TextRegion(
        region_id=region_id,
        order=order,
        lines=[LineReading(line_id=f"{region_id}-l{order}", text=text)],
    )


def _page(
    regions: list[TextRegion], insertions: list[ApparatusNote] | None = None
) -> PageTranscription:
    return PageTranscription(
        page_id="page_001",
        reading_order=1,
        diplomatic_transcription="\n".join(
            line.text for region in regions for line in region.lines
        ),
        regions=regions,
        unreadable_spans=[],
        alternative_readings=[],
        attention_items=[],
        coverage=CoverageReport(
            coverage_complete=True,
            unresolved_text_present=False,
            examined_region_ids=[region.region_id for region in regions],
        ),
        cancellations=[],
        insertions=[] if insertions is None else insertions,
        marginal_notes=[],
        inaccessible_or_ambiguous=[],
    )


def _alignment(
    alignment_id: str,
    sequence: int,
    gpt_text: str,
    grok_text: str,
    *,
    gpt_regions: list[str],
    grok_regions: list[str],
) -> RegionAlignment:
    return RegionAlignment(
        alignment_id=alignment_id,
        page_id="page_001",
        kind="matched",
        gpt_region_ids=gpt_regions,
        grok_region_ids=grok_regions,
        gpt_text=gpt_text,
        grok_text=grok_text,
        sequence=sequence,
    )


def _comparison(alignments: list[RegionAlignment]) -> ComparisonFile:
    return ComparisonFile(
        schema_version="review-comparison-v1",
        batch_id="batch-000001",
        document_id=1,
        source_bundle_sha256=SHA,
        gpt_output_sha256=SHA,
        grok_output_sha256=SHA,
        page_originals=[],
        alignments=alignments,
        disputes=[],
        unresolved_text_page_ids=[],
    )


def _dispute(
    dispute_id: str,
    gpt_text: str,
    grok_text: str,
    *,
    gpt_regions: list[str] | None = None,
    grok_regions: list[str] | None = None,
    category: DisputeCategory = DisputeCategory.WORDING,
) -> Dispute:
    return Dispute(
        dispute_id=dispute_id,
        category=category,
        page_id="page_001",
        region_id=(gpt_regions or grok_regions or [None])[0],
        gpt_region_ids=[] if gpt_regions is None else gpt_regions,
        grok_region_ids=[] if grok_regions is None else grok_regions,
        gpt_text=gpt_text,
        grok_text=grok_text,
        substantive=True,
    )


def _uncertain(
    dispute: Dispute,
    gpt: PageTranscription | None,
    grok: PageTranscription | None,
    alignments: list[RegionAlignment],
) -> bool:
    return occurrence_identity_uncertain(dispute, _comparison(alignments), gpt, grok)


def test_short_distinctive_phrase_with_one_span_is_identifiable() -> None:
    gpt = "à la gare"
    grok = "vers la gare"
    dispute = _dispute(
        "dsp_" + "a" * 16,
        gpt,
        grok,
        gpt_regions=["r1"],
        grok_regions=["r9"],
    )
    alignment = _alignment(
        "aln-short", 1, gpt, grok, gpt_regions=["r1"], grok_regions=["r9"]
    )
    assert (
        _uncertain(
            dispute,
            _page([_region("r1", 1, gpt)]),
            _page([_region("r9", 1, grok)]),
            [alignment],
        )
        is False
    )
    assert len(gpt.split()) < 4


def test_short_token_in_several_passages_stays_uncertain() -> None:
    dispute = _dispute(
        "dsp_" + "b" * 16,
        "à",
        "à",
        gpt_regions=["r1"],
        grok_regions=["r1"],
    )
    alignments = [
        _alignment(
            "aln-1",
            1,
            "réponse à ma lettre",
            "réponse à ma lettre",
            gpt_regions=["r1"],
            grok_regions=["r1"],
        ),
        _alignment(
            "aln-2",
            2,
            "hommages à Méira",
            "hommages à Méira",
            gpt_regions=["r2"],
            grok_regions=["r2"],
        ),
    ]
    page = _page(
        [
            _region("r1", 1, "réponse à ma lettre"),
            _region("r2", 2, "hommages à Méira"),
        ]
    )
    assert _uncertain(dispute, page, page, alignments) is True


def test_short_token_with_one_surrounding_span_is_identifiable() -> None:
    line = "mes hommages à Méira seulement"
    dispute = _dispute(
        "dsp_" + "c" * 16,
        "à",
        "à",
        gpt_regions=["r1"],
        grok_regions=["r7"],
    )
    alignment = _alignment(
        "aln-one", 1, line, line, gpt_regions=["r1"], grok_regions=["r7"]
    )
    assert (
        _uncertain(
            dispute,
            _page([_region("r1", 1, line)]),
            _page([_region("r7", 1, line)]),
            [alignment],
        )
        is False
    )


def test_long_phrase_in_two_passages_stays_uncertain() -> None:
    dispute = _dispute(
        "dsp_" + "d" * 16,
        LONG,
        LONG,
        gpt_regions=["r1"],
        grok_regions=["r1"],
    )
    alignments = [
        _alignment("aln-a", 1, LONG, LONG, gpt_regions=["r1"], grok_regions=["r1"]),
        _alignment(
            "aln-b",
            2,
            "puis " + LONG,
            "puis " + LONG,
            gpt_regions=["r2"],
            grok_regions=["r2"],
        ),
    ]
    assert len(LONG.split()) >= 4
    assert (
        _uncertain(
            dispute,
            _page([_region("r1", 1, LONG)]),
            _page([_region("r1", 1, LONG)]),
            alignments,
        )
        is True
    )


def test_provider_region_conflict_stays_uncertain() -> None:
    dispute = _dispute(
        "dsp_" + "e" * 16,
        "",
        "à",
        gpt_regions=["page_001-r04"],
        grok_regions=["page_001-r02"],
        category=DisputeCategory.CANCELLATION_OR_INSERTION,
    )
    gpt = _page(
        [_region("page_001-r04", 1, "J'attends toujours ta réponse à ma lettre.")]
    )
    grok = _page(
        [
            _region("page_001-r02", 1, "J'attends toujours ta réponse à ma lettre."),
            _region("page_001-r04", 2, "Salutations ^à^ tout le monde"),
        ],
        [ApparatusNote(region_id="page_001-r04", text="à")],
    )
    alignment = _alignment(
        "aln-letter",
        1,
        "J'attends toujours ta réponse à ma lettre.",
        "J'attends toujours ta réponse à ma lettre.",
        gpt_regions=["page_001-r04"],
        grok_regions=["page_001-r02"],
    )
    assert _uncertain(dispute, gpt, grok, [alignment]) is True


def test_missing_occurrence_evidence_stays_uncertain() -> None:
    dispute = _dispute(
        "dsp_" + "f" * 16,
        "aucun passage",
        "aucune trace",
        gpt_regions=["r1"],
        grok_regions=["r1"],
    )
    page = _page([_region("r1", 1, "bonjour le monde")])
    assert _uncertain(dispute, page, page, []) is True


def test_region_fallback_identifies_one_short_token_and_rejects_a_second() -> None:
    once = _dispute(
        "dsp_" + "1" * 16,
        "oui",
        "oui",
        gpt_regions=["r1"],
        grok_regions=["r2"],
    )
    gpt = _page([_region("r1", 1, "il a dit oui hier")])
    grok = _page([_region("r2", 1, "il a dit oui hier")])
    assert _uncertain(once, gpt, grok, []) is False
    twice = _dispute(
        "dsp_" + "2" * 16,
        "oui",
        "oui",
        gpt_regions=["r1"],
        grok_regions=["r2"],
    )
    gpt_twice = _page(
        [
            _region("r1", 1, "il a dit oui hier"),
            _region("r3", 2, "et puis oui encore"),
        ]
    )
    assert _uncertain(twice, gpt_twice, grok, []) is True


def _input(
    gpt_text: str, grok_text: str, *, uncertain: bool
) -> PendingLocalizationInput:
    return PendingLocalizationInput(
        subject_id="lc_" + "a" * 20,
        batch_id="batch-000001",
        document_id=1,
        dispute_id="dsp_" + "a" * 16,
        page_id="page_001",
        page_image_sha256=SHA,
        page_width=8,
        page_height=6,
        image_path="unused",
        dispute_category="WORDING",
        requirement="required",
        comparison_sha256=SHA,
        reconciliation_sha256=SHA,
        source_bundle_sha256=SHA,
        gpt_text=gpt_text,
        grok_text=grok_text,
        alternatives=[],
        provider_regions=[],
        context_notes=[],
        occurrence_uncertain=uncertain,
    )


def _reply(
    item: PendingLocalizationInput, status: str, boxes: list[dict[str, int]]
) -> str:
    return json.dumps(
        {
            "candidate_id": item.subject_id,
            "page_image_sha256": item.page_image_sha256,
            "status": status,
            "boxes": boxes,
        }
    )


def test_uncertain_occurrence_rejects_a_unique_box_and_keeps_not_found() -> None:
    item = _input(SHORT, SHORT, uncertain=True)
    refused = interpret_pending_output(
        item,
        _reply(item, "PROPOSED", [{"x": 1, "y": 1, "width": 2, "height": 2}]),
        tool="synthetic",
        model_id="fixture",
    )
    assert refused.status == "ERROR"
    assert refused.boxes == []
    assert refused.explanation == OCCURRENCE_WITHHELD_EXPLANATION
    missing = interpret_pending_output(
        item, _reply(item, "NOT_FOUND", []), tool="synthetic", model_id="fixture"
    )
    assert missing.status == "NOT_FOUND"
    assert missing.boxes == []
    ambiguous = interpret_pending_output(
        item,
        _reply(
            item,
            "AMBIGUOUS",
            [
                {"x": 0, "y": 0, "width": 2, "height": 2},
                {"x": 3, "y": 1, "width": 2, "height": 2},
            ],
        ),
        tool="synthetic",
        model_id="fixture",
    )
    assert ambiguous.status == "AMBIGUOUS"


def test_identifiable_short_phrase_still_accepts_one_box() -> None:
    gpt = "à la gare"
    grok = "vers la gare"
    dispute = _dispute(
        "dsp_" + "a" * 16, gpt, grok, gpt_regions=["r1"], grok_regions=["r9"]
    )
    alignment = _alignment(
        "aln-short", 1, gpt, grok, gpt_regions=["r1"], grok_regions=["r9"]
    )
    uncertain = _uncertain(
        dispute,
        _page([_region("r1", 1, gpt)]),
        _page([_region("r9", 1, grok)]),
        [alignment],
    )
    assert uncertain is False
    item = _input(gpt, grok, uncertain=uncertain)
    proposed = interpret_pending_output(
        item,
        _reply(item, "PROPOSED", [{"x": 1, "y": 1, "width": 2, "height": 2}]),
        tool="synthetic",
        model_id="fixture",
    )
    assert proposed.status == "PROPOSED"
    assert proposed.boxes
