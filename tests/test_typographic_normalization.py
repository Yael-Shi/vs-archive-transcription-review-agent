"""Phase 2: typographic normalization and unresolved-content preservation.

Pure fixtures. No provider call, no live pilot write, and no closure.
"""

from __future__ import annotations

import hashlib
import unicodedata

from transcription_review_agent.review.adjudicate import reconcile_challenge
from transcription_review_agent.review.assemble import render_transcription
from transcription_review_agent.review.compare import (
    challengeable_disputes,
    compare_transcriptions,
)
from transcription_review_agent.review.formatting import (
    complete_alternative_readings,
    content_is_unresolved,
    format_unresolved_alternatives,
)
from transcription_review_agent.review.models import (
    ApparatusNote,
    ChallengeDecision,
    ComparisonFile,
    CoverageReport,
    Dispute,
    DisputeCategory,
    EvidenceReference,
    FirstPassOutput,
    LineReading,
    PageTranscription,
    ReconciledDecision,
    RegionAlignment,
    TextRegion,
)
from transcription_review_agent.review.provider_output_contract import (
    challenge_instructions,
    challenge_schema_text,
    evidence_bound_v1_instructions,
    evidence_bound_v1_schema_text,
)
from transcription_review_agent.review.typography import (
    CANONICAL_APOSTROPHE,
    CANONICAL_DOUBLE_QUOTE,
    CANONICAL_HYPHEN,
    CANONICAL_PUNCTUATION,
    canonicalize_typography,
    effective_reading_treatment,
    typographic_equivalence,
)

SHA = "ab" * 32
BATCH = "batch-000001"

_DOUBLE_QUOTES = {
    "\u0022": "QUOTATION MARK",
    "\u05f4": "HEBREW PUNCTUATION GERSHAYIM",
    "\u201c": "LEFT DOUBLE QUOTATION MARK",
    "\u201d": "RIGHT DOUBLE QUOTATION MARK",
    "\u201e": "DOUBLE LOW-9 QUOTATION MARK",
    "\u201f": "DOUBLE HIGH-REVERSED-9 QUOTATION MARK",
    "\uff02": "FULLWIDTH QUOTATION MARK",
}
_APOSTROPHES = {
    "\u0027": "APOSTROPHE",
    "\u05f3": "HEBREW PUNCTUATION GERESH",
    "\u2018": "LEFT SINGLE QUOTATION MARK",
    "\u2019": "RIGHT SINGLE QUOTATION MARK",
    "\u201a": "SINGLE LOW-9 QUOTATION MARK",
    "\u201b": "SINGLE HIGH-REVERSED-9 QUOTATION MARK",
    "\uff07": "FULLWIDTH APOSTROPHE",
}
_HYPHENS = {
    "\u002d": "HYPHEN-MINUS",
    "\u05be": "HEBREW PUNCTUATION MAQAF",
    "\u2010": "HYPHEN",
    "\u2011": "NON-BREAKING HYPHEN",
    "\u2012": "FIGURE DASH",
    "\u2013": "EN DASH",
    "\u2014": "EM DASH",
    "\u2015": "HORIZONTAL BAR",
    "\u2212": "MINUS SIGN",
    "\u2e3a": "TWO-EM DASH",
    "\u2e3b": "THREE-EM DASH",
    "\ufe58": "SMALL EM DASH",
    "\ufe63": "SMALL HYPHEN-MINUS",
    "\uff0d": "FULLWIDTH HYPHEN-MINUS",
}
_HYPHEN_EXTENSIONS = {
    "\u058a": "ARMENIAN HYPHEN",
    "\u1400": "CANADIAN SYLLABICS HYPHEN",
    "\u2e17": "DOUBLE OBLIQUE HYPHEN",
    "\u2e40": "DOUBLE HYPHEN",
    "\u2e5d": "OBLIQUE HYPHEN",
    "\u30a0": "KATAKANA-HIRAGANA DOUBLE HYPHEN",
    "\ufe31": "PRESENTATION FORM FOR VERTICAL EM DASH",
    "\ufe32": "PRESENTATION FORM FOR VERTICAL EN DASH",
    "\U00010ead": "YEZIDI HYPHENATION MARK",
}
_EXCLUDED = {
    "\u005f": "LOW LINE",
    "\u00ad": "SOFT HYPHEN",
    "\u00ab": "LEFT-POINTING DOUBLE ANGLE QUOTATION MARK",
    "\u00bb": "RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK",
    "\u02bc": "MODIFIER LETTER APOSTROPHE",
    "\u1806": "MONGOLIAN TODO SOFT HYPHEN",
    "\u2017": "DOUBLE LOW LINE",
    "\u2043": "HYPHEN BULLET",
    "\u2e1a": "HYPHEN WITH DIAERESIS",
    "\u301c": "WAVE DASH",
    "\u3030": "WAVY DASH",
    "\u0336": "COMBINING LONG STROKE OVERLAY",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _coverage() -> CoverageReport:
    return CoverageReport(
        coverage_complete=True,
        unresolved_text_present=False,
        examined_region_ids=["r1"],
    )


def _page(
    text: str,
    *,
    lines: list[str] | None = None,
    regions: list[TextRegion] | None = None,
    insertions: list[ApparatusNote] | None = None,
) -> PageTranscription:
    if regions is None:
        line_text = [text] if lines is None else lines
        regions = [
            TextRegion(
                region_id="r1",
                order=1,
                lines=[
                    LineReading(line_id=f"l{index}", text=line)
                    for index, line in enumerate(line_text, start=1)
                ],
            )
        ]
    return PageTranscription(
        page_id="page_001",
        reading_order=1,
        diplomatic_transcription=text,
        regions=regions,
        unreadable_spans=[],
        alternative_readings=[],
        attention_items=[],
        coverage=_coverage(),
        cancellations=[],
        insertions=[] if insertions is None else insertions,
        marginal_notes=[],
        inaccessible_or_ambiguous=[],
    )


def _output(page: PageTranscription, provider: str = "gpt") -> FirstPassOutput:
    interface = "GPT_WORK" if provider == "gpt" else "GROK"
    return FirstPassOutput(
        provider=provider,  # type: ignore[arg-type]
        provider_interface=interface,  # type: ignore[arg-type]
        task_id=f"task-{provider}",
        job_id=f"job-{provider}",
        batch_id=BATCH,
        document_id=482,
        attempt=1,
        source_bundle_sha256=SHA,
        pages=[page],
    )


def _compare(left: PageTranscription, right: PageTranscription) -> ComparisonFile:
    return compare_transcriptions(
        _output(left),
        _output(right, "grok"),
        gpt_sha256=SHA,
        grok_sha256=SHA,
    )


def _region(region_id: str, order: int, lines: list[str]) -> TextRegion:
    return TextRegion(
        region_id=region_id,
        order=order,
        lines=[
            LineReading(line_id=f"{region_id}-{index}", text=line)
            for index, line in enumerate(lines, start=1)
        ],
    )


def _dispute(
    category: DisputeCategory,
    gpt_text: str,
    grok_text: str,
    *,
    dispute_id: str,
    substantive: bool = True,
    gpt_regions: list[str] | None = None,
    grok_regions: list[str] | None = None,
) -> Dispute:
    gpt_ids = ["r1"] if gpt_regions is None else gpt_regions
    grok_ids = ["r1"] if grok_regions is None else grok_regions
    return Dispute(
        dispute_id=dispute_id,
        category=category,
        page_id="page_001",
        region_id=gpt_ids[0] if gpt_ids else None,
        gpt_region_ids=list(gpt_ids),
        grok_region_ids=list(grok_ids),
        gpt_text=gpt_text,
        grok_text=grok_text,
        substantive=substantive,
    )


def _alignment(
    gpt_text: str,
    grok_text: str,
    *,
    alignment_id: str,
    sequence: int,
    gpt_regions: list[str] | None = None,
    grok_regions: list[str] | None = None,
) -> RegionAlignment:
    return RegionAlignment(
        alignment_id=alignment_id,
        page_id="page_001",
        kind="matched",
        gpt_region_ids=["r1"] if gpt_regions is None else list(gpt_regions),
        grok_region_ids=["r1"] if grok_regions is None else list(grok_regions),
        gpt_text=gpt_text,
        grok_text=grok_text,
        sequence=sequence,
    )


def _comparison(
    gpt: FirstPassOutput,
    grok: FirstPassOutput,
    disputes: list[Dispute],
    alignments: list[RegionAlignment],
) -> ComparisonFile:
    return ComparisonFile(
        schema_version="review-comparison-v1",
        batch_id=BATCH,
        document_id=482,
        source_bundle_sha256=SHA,
        gpt_output_sha256=SHA,
        grok_output_sha256=SHA,
        page_originals=[],
        alignments=alignments,
        disputes=disputes,
        unresolved_text_page_ids=[],
    )


def _render(
    gpt: FirstPassOutput,
    grok: FirstPassOutput,
    comparison: ComparisonFile,
    decisions: list[ReconciledDecision] | None = None,
) -> str:
    return render_transcription(
        page_ids=["page_001"],
        gpt=gpt,
        grok=grok,
        comparison=comparison,
        decisions=[] if decisions is None else decisions,
    )


def _unresolved_decision(dispute: Dispute) -> ReconciledDecision:
    return ReconciledDecision(
        dispute_id=dispute.dispute_id,
        decision="UNRESOLVED",
        third_reading=None,
        agreed=False,
        gpt_decision="UNRESOLVED",
        grok_decision="UNRESOLVED",
        gpt_visual_evidence="The page does not locate it.",
        grok_visual_evidence="The page does not locate it.",
        remaining_uncertainty=True,
        result_class="UNRESOLVED",
        basis="PROVIDER_UNRESOLVED",
        selected_reading=None,
        candidate_x_text=dispute.gpt_text,
        candidate_y_text=dispute.grok_text,
        gpt_evidence_assessment="INSUFFICIENT",
        grok_evidence_assessment="INSUFFICIENT",
        gpt_evidence_ref=EvidenceReference(
            kind="GROUP", evidence_id="group-1", page_id="page_001"
        ),
        grok_evidence_ref=EvidenceReference(
            kind="GROUP", evidence_id="group-1", page_id="page_001"
        ),
    )


# --- D1. Normalization -------------------------------------------------------


def test_listed_quotation_apostrophe_and_hyphen_variants_map_to_canonical() -> None:
    for source, name in _DOUBLE_QUOTES.items():
        assert unicodedata.name(source) == name
        assert canonicalize_typography(source) == CANONICAL_DOUBLE_QUOTE
        assert CANONICAL_PUNCTUATION[source] == "\u0022"
    for source, name in _APOSTROPHES.items():
        assert unicodedata.name(source) == name
        assert canonicalize_typography(source) == CANONICAL_APOSTROPHE
    for source, name in {**_HYPHENS, **_HYPHEN_EXTENSIONS}.items():
        assert unicodedata.name(source) == name
        assert canonicalize_typography(source) == CANONICAL_HYPHEN
        assert len(canonicalize_typography(source)) == 1


def test_canonical_characters_are_idempotent_and_keep_length() -> None:
    sample = "ב״ה\nl’homme — Jean‐Pierre\ntexte – texte\n"
    once = canonicalize_typography(sample)
    assert canonicalize_typography(once) == once
    assert len(once) == len(sample)
    assert once == "ב\"ה\nl'homme - Jean-Pierre\ntexte - texte\n"
    assert canonicalize_typography("\"'-") == "\"'-"


def test_normalization_preserves_structure_and_leaves_unrelated_marks() -> None:
    source = "Sœur — [biffé : cette]\nLES 4 feuilles\tline"
    result = canonicalize_typography(source)
    assert result == "Sœur - [biffé : cette]\nLES 4 feuilles\tline"
    assert "œ" in result
    assert result.count("\n") == source.count("\n")
    assert "  " in canonicalize_typography("a  b")
    doubled = canonicalize_typography("texte\u2014\u2014texte")
    assert doubled == "texte--texte"
    assert canonicalize_typography("texte -- texte") == "texte -- texte"
    for source_char in _EXCLUDED:
        assert canonicalize_typography(source_char) == source_char
    struck = "mot\u0336"
    assert canonicalize_typography(struck) == struck


def test_mixed_text_and_raw_provider_strings_stay_intact() -> None:
    raw = "Manchester 1/2/52\nב״ה l’homme Jean‐Pierre"
    copied = raw
    canonical = canonicalize_typography(raw)
    assert raw == copied
    assert canonical == "Manchester 1/2/52\nב\"ה l'homme Jean-Pierre"
    assert raw[raw.index("ב")] == "ב"
    left = _page("“déjà” — l’œuvre")
    right = _page('"déjà" - l\'œuvre')
    before = (left.diplomatic_transcription, right.diplomatic_transcription)
    comparison = _compare(left, right)
    assert (left.diplomatic_transcription, right.diplomatic_transcription) == before
    assert comparison.page_originals[0].gpt_diplomatic_transcription == before[0]
    assert comparison.disputes == []


# --- D2. Comparison ----------------------------------------------------------


def test_approved_variants_are_not_substantive_disputes() -> None:
    pairs = [
        ("ב״ה", 'ב"ה'),
        ("“texte”", '"texte"'),
        ("l’homme", "l'homme"),
        ("Jean\u2010Pierre", "Jean-Pierre"),
        ("Jean\u2011Pierre", "Jean-Pierre"),
        ("texte \u2013 texte", "texte \u2014 texte"),
        ("texte\u2014texte", "texte-texte"),
        ("בית\u05beספר", "בית-ספר"),
    ]
    for left, right in pairs:
        comparison = _compare(_page(left), _page(right))
        assert comparison.disputes == [], (left, right)
        assert challengeable_disputes(comparison) == []
        assert comparison.alignments[0].gpt_text == left
        assert comparison.alignments[0].grok_text == right


def test_real_differences_remain_when_typography_also_differs() -> None:
    wording = _compare(
        _page("Jean\u2010Pierre went home"),
        _page("Jean-Pierre went house"),
    )
    assert [item.category for item in wording.disputes] == [DisputeCategory.WORDING]
    assert wording.disputes[0].substantive is True
    assert "\u2010" in wording.disputes[0].gpt_text
    assert challengeable_disputes(wording) == wording.disputes

    number = _compare(_page("les 4 feuilles"), _page("les feuilles"))
    assert number.disputes[0].category is DisputeCategory.DATE_OR_NUMBER
    assert number.disputes[0].substantive is True

    ligature = _compare(_page("sa sœur"), _page("sa soeur"))
    assert ligature.disputes[0].category is DisputeCategory.WORDING

    struck = _compare(_page("[biffé : cette] lettre"), _page("cette lettre"))
    assert struck.disputes[0].substantive is True
    assert "[biffé : cette]" in struck.disputes[0].gpt_text


def test_punctuation_presence_and_count_stay_distinguishable() -> None:
    missing = _compare(_page("texte - texte"), _page("texte texte"))
    assert missing.disputes[0].category is DisputeCategory.PUNCTUATION
    assert missing.disputes[0].substantive is False
    assert typographic_equivalence("texte - texte", "texte texte") is None

    counted = _compare(_page("texte -- texte"), _page("texte - texte"))
    assert counted.disputes[0].category is DisputeCategory.PUNCTUATION
    assert counted.disputes[0].gpt_text == "texte -- texte"

    spaced = _compare(_page("texte-texte"), _page("texte - texte"))
    assert spaced.disputes[0].category is DisputeCategory.PUNCTUATION
    names = _compare(_page("Jean-Pierre"), _page("Jean Pierre"))
    assert names.disputes[0].category is DisputeCategory.PUNCTUATION
    assert challengeable_disputes(names) == []


def test_equivalent_apparatus_note_is_not_a_challenge_dispute() -> None:
    left = _page(
        "Manchester 1/2/52\nב״ה",
        lines=["Manchester 1/2/52", "ב״ה"],
        insertions=[ApparatusNote(region_id="r1", text="ב״ה")],
    )
    right = _page(
        'Manchester 1/2/52\nב"ה',
        lines=["Manchester 1/2/52", 'ב"ה'],
        insertions=[ApparatusNote(region_id="r1", text='ב"ה')],
    )
    comparison = _compare(left, right)
    assert comparison.disputes == []
    assert left.insertions[0].text == "ב״ה"


def test_spacing_beside_an_equivalent_quote_is_not_a_new_substantive_dispute() -> None:
    left_text = "Manchester 1/2/52\nב״ה"
    right_text = 'Manchester 1/2/52   ב"ה'
    left = _page(left_text, lines=["Manchester 1/2/52", "ב״ה"])
    right = _page(right_text, lines=[right_text])
    comparison = _compare(left, right)
    # The quote variants are equivalent. The remaining newline-versus-spaces
    # difference is the kind of whitespace comparison already collapses, so
    # a new comparison emits no dispute. The strings are still not one
    # canonical reading.
    assert comparison.disputes == []
    assert typographic_equivalence(left_text, right_text) is None
    assert challengeable_disputes(comparison) == []


# --- D3. Canonical rendering -------------------------------------------------


def test_agreed_and_equivalent_readings_render_canonically() -> None:
    curly = "“texte” — l’homme"
    straight = '"texte" - l\'homme'
    gpt = _output(_page(curly))
    grok = _output(_page(straight), "grok")
    comparison = _compare(_page(curly), _page(straight))
    forward = _render(gpt, grok, comparison)
    backward = _render(
        _output(_page(straight)),
        _output(_page(curly), "grok"),
        _compare(_page(straight), _page(curly)),
    )
    assert forward == '@@ page_001\n"texte" - l\'homme\n'
    assert backward == forward
    assert comparison.page_originals[0].gpt_diplomatic_transcription == curly
    assert "[biffé : cette] — suite" not in forward


def test_renderer_markers_and_annotations_are_not_rewritten_as_markup() -> None:
    shown = format_unresolved_alternatives("[biffé : cette] —", "[cette] \u2014")
    assert shown == "[[biffé : cette] - / [cette] -]"
    assert "[biffé : cette]" in shown
    assert "\u2014" not in shown
    marker = format_unresolved_alternatives("Alpha", "Alfa")
    assert marker == "[Alpha / Alfa]"
    assert canonicalize_typography(marker) == marker


def test_genuine_unresolved_alternative_keeps_canonical_punctuation() -> None:
    left = "“Canard” home"
    right = '"canard" house'
    gpt = _output(_page(left))
    grok = _output(_page(right), "grok")
    dispute = _dispute(DisputeCategory.WORDING, left, right, dispute_id="dsp-word")
    text = _render(
        gpt,
        grok,
        _comparison(
            gpt,
            grok,
            [dispute],
            [_alignment(left, right, alignment_id="aln", sequence=0)],
        ),
    )
    assert '"Canard"' in text or '"canard"' in text
    assert "\u201c" not in text
    assert "[home / house]" in text or "home" in text and "house" in text
    assert dispute.gpt_text == left


# --- D4. Unresolved content --------------------------------------------------


def _two_line_page(first: str, second: str) -> tuple[FirstPassOutput, FirstPassOutput]:
    regions_gpt = [_region("r-gpt", 1, [first, second])]
    regions_grok = [_region("r-grok", 1, [first, second])]
    gpt = _output(_page(f"{first}\n{second}", regions=regions_gpt))
    grok = _output(_page(f"{first}\n{second}", regions=regions_grok), "grok")
    return gpt, grok


def test_unresolved_insertion_elsewhere_is_represented_once() -> None:
    letter = "Bonjour. J'attends toujours ta réponse à ma lettre."
    other = "ci-joints dans un Canard enchaîné à l'adresse"
    gpt, grok = _two_line_page(letter, other)
    insertion = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "",
        "à",
        dispute_id="dsp_5e13a40e85916f80",
        gpt_regions=["r-gpt"],
        grok_regions=["r-grok"],
    )
    alignments = [
        _alignment(
            letter,
            letter,
            alignment_id="aln-letter",
            sequence=0,
            gpt_regions=["r-gpt"],
            grok_regions=["r-grok"],
        ),
        _alignment(
            other,
            other,
            alignment_id="aln-other",
            sequence=1,
            gpt_regions=["r-gpt"],
            grok_regions=["r-grok"],
        ),
    ]
    text = _render(gpt, grok, _comparison(gpt, grok, [insertion], alignments))
    marker = "[unlocated dsp_5e13a40e85916f80: [∅ / à]]"
    assert text.count(marker) == 1
    assert text.index(letter) < text.index(marker)
    assert text.index(other) < text.index(marker)
    lines = text.splitlines()
    assert lines[1] == letter
    assert lines[2] == other
    assert "à" in letter and "à" in other
    decision = _unresolved_decision(insertion)
    assert decision.result_class == "UNRESOLVED"
    assert decision.selected_reading is None


def test_unresolved_omission_elsewhere_is_represented_once() -> None:
    first = "les feuilles de l'année"
    second = "les feuilles suivantes"
    gpt, grok = _two_line_page(first, second)
    omission = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "feuilles",
        "",
        dispute_id="dsp-omit",
        gpt_regions=["r-gpt"],
        grok_regions=["r-grok"],
    )
    alignments = [
        _alignment(
            first,
            first,
            alignment_id="aln-1",
            sequence=0,
            gpt_regions=["r-gpt"],
            grok_regions=["r-grok"],
        ),
        _alignment(
            second,
            second,
            alignment_id="aln-2",
            sequence=1,
            gpt_regions=["r-gpt"],
            grok_regions=["r-grok"],
        ),
    ]
    text = _render(gpt, grok, _comparison(gpt, grok, [omission], alignments))
    assert text.count("[unlocated dsp-omit: [feuilles / ∅]]") == 1
    assert text.splitlines()[1] == first
    assert text.splitlines()[2] == second


def test_distinct_unlinked_disputes_with_the_same_token_both_remain() -> None:
    line = "à la maison"
    gpt, grok = _two_line_page(line, "encore à demain")
    first = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "",
        "à",
        dispute_id="dsp-a",
        gpt_regions=["r-gpt"],
        grok_regions=["r-grok"],
    )
    second = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "",
        "à",
        dispute_id="dsp-b",
        gpt_regions=["r-gpt"],
        grok_regions=["r-grok"],
    )
    alignments = [
        _alignment(
            line,
            line,
            alignment_id="aln-1",
            sequence=0,
            gpt_regions=["r-gpt"],
            grok_regions=["r-grok"],
        ),
        _alignment(
            "encore à demain",
            "encore à demain",
            alignment_id="aln-2",
            sequence=1,
            gpt_regions=["r-gpt"],
            grok_regions=["r-grok"],
        ),
    ]
    text = _render(gpt, grok, _comparison(gpt, grok, [first, second], alignments))
    assert "[unlocated dsp-a: [∅ / à]]" in text
    assert "[unlocated dsp-b: [∅ / à]]" in text
    assert text.count("[∅ / à]") == 2


def test_dispute_already_represented_on_its_line_is_not_duplicated() -> None:
    left = "Alpha one"
    right = "Alfa one"
    gpt = _output(_page(left))
    grok = _output(_page(right), "grok")
    wording = _dispute(DisputeCategory.WORDING, left, right, dispute_id="dsp-line")
    text = _render(
        gpt,
        grok,
        _comparison(
            gpt,
            grok,
            [wording],
            [_alignment(left, right, alignment_id="aln", sequence=0)],
        ),
    )
    assert text.count("[Alpha / Alfa]") == 1
    assert "unlocated" not in text
    note = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "and",
        "",
        dispute_id="dsp-and",
    )
    shared = "youth and the middle"
    noted = _render(
        _output(_page(shared)),
        _output(_page(shared), "grok"),
        _comparison(
            _output(_page(shared)),
            _output(_page(shared), "grok"),
            [note],
            [_alignment(shared, shared, alignment_id="aln-and", sequence=0)],
        ),
    )
    assert noted.count(shared) == 1
    assert "[and / ∅]" in noted
    assert "unlocated" not in noted


def test_unknown_location_is_not_invented_for_an_empty_reading() -> None:
    gpt, grok = _two_line_page("ligne sans marque", "autre ligne")
    dispute = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "",
        "à",
        dispute_id="dsp-unlinked",
        gpt_regions=["r-gpt"],
        grok_regions=["r-grok"],
    )
    alignments = [
        _alignment(
            "ligne sans marque",
            "ligne sans marque",
            alignment_id="aln-1",
            sequence=0,
            gpt_regions=["r-gpt"],
            grok_regions=["r-grok"],
        ),
        _alignment(
            "autre ligne",
            "autre ligne",
            alignment_id="aln-2",
            sequence=1,
            gpt_regions=["r-gpt"],
            grok_regions=["r-grok"],
        ),
    ]
    text = _render(gpt, grok, _comparison(gpt, grok, [dispute], alignments))
    assert text.splitlines()[1:] == [
        "ligne sans marque",
        "autre ligne",
        "[unlocated dsp-unlinked: [∅ / à]]",
    ]


def test_repeated_canonical_punctuation_does_not_drop_distinct_disputes() -> None:
    gpt, grok = _two_line_page("première ligne", "deuxième ligne")
    em = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "",
        "\u2014",
        dispute_id="dsp-em",
        gpt_regions=["r-gpt"],
        grok_regions=["r-grok"],
    )
    en = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "",
        "\u2013",
        dispute_id="dsp-en",
        gpt_regions=["r-gpt"],
        grok_regions=["r-grok"],
    )
    alignments = [
        _alignment(
            "première ligne",
            "première ligne",
            alignment_id="aln-1",
            sequence=0,
            gpt_regions=["r-gpt"],
            grok_regions=["r-grok"],
        ),
        _alignment(
            "deuxième ligne",
            "deuxième ligne",
            alignment_id="aln-2",
            sequence=1,
            gpt_regions=["r-gpt"],
            grok_regions=["r-grok"],
        ),
    ]
    text = _render(gpt, grok, _comparison(gpt, grok, [em, en], alignments))
    assert "[unlocated dsp-em: [∅ / -]]" in text
    assert "[unlocated dsp-en: [∅ / -]]" in text
    assert "\u2014" not in text
    assert "\u2013" not in text


def test_several_disputes_on_one_line_stay_one_view() -> None:
    left = "Alpha one"
    right = "Alfa one"
    gpt = _output(_page(left))
    grok = _output(_page(right), "grok")
    wording = _dispute(DisputeCategory.WORDING, left, right, dispute_id="dsp-word")
    name = _dispute(DisputeCategory.NAME_OR_ENTITY, left, right, dispute_id="dsp-name")
    text = _render(
        gpt,
        grok,
        _comparison(
            gpt,
            grok,
            [wording, name],
            [_alignment(left, right, alignment_id="aln", sequence=0)],
        ),
    )
    assert text == "@@ page_001\n[Alpha / Alfa] one\n"
    assert "unlocated" not in text


def test_partial_agreement_still_shows_the_unresolved_span() -> None:
    from transcription_review_agent.review.adjudicate import (
        DisputeEvidenceScope,
        reconcile_challenge,
    )

    left = "alpha shared tail"
    right = "beta shared tail"
    dispute = _dispute(DisputeCategory.WORDING, left, right, dispute_id="dsp-part")
    ref = EvidenceReference(kind="GROUP", evidence_id="group-1", page_id="page_001")
    scope = DisputeEvidenceScope(
        dispute_id=dispute.dispute_id,
        page_id="page_001",
        allowed=frozenset({("GROUP", "group-1")}),
    )

    def _choice(label: str) -> ChallengeDecision:
        return ChallengeDecision(
            dispute_id=dispute.dispute_id,
            decision=label,  # type: ignore[arg-type]
            third_reading=None,
            visual_evidence="The shared tail is clear and the first word is not.",
            evidence_ref=ref,
            evidence_assessment="SUPPORTS_DECISION",
        )

    decision = reconcile_challenge(
        dispute, _choice("CANDIDATE_X"), _choice("CANDIDATE_Y"), scope
    )
    assert decision.result_class == "UNRESOLVED"
    assert decision.partial_agreements
    gpt = _output(_page(left))
    grok = _output(_page(right), "grok")
    text = _render(
        gpt,
        grok,
        _comparison(
            gpt,
            grok,
            [dispute],
            [_alignment(left, right, alignment_id="aln", sequence=0)],
        ),
        [decision],
    )
    assert "shared tail" in text
    assert "alpha" in text and "beta" in text
    assert "unlocated" not in text
    assert decision.selected_reading is None


def test_typographic_equivalence_is_not_an_unresolved_marker() -> None:
    left = "Manchester 1/2/52\nב״ה"
    right = 'Manchester 1/2/52\nב"ה'
    quote = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "ב״ה",
        'ב"ה',
        dispute_id="dsp_d136a74dc363fcfc",
        gpt_regions=["r1", "r2"],
        grok_regions=["r1"],
    )
    gpt = _output(_page(left, lines=["Manchester 1/2/52", "ב״ה"]))
    grok = _output(_page(right, lines=["Manchester 1/2/52", 'ב"ה']), "grok")
    alignment = _alignment(
        left,
        right,
        alignment_id="aln-header",
        sequence=0,
        gpt_regions=["r1", "r2"],
        grok_regions=["r1"],
    )
    # The page regions above do not use r1/r2; the alignment record does.
    comparison = _comparison(gpt, grok, [quote], [alignment])
    text = _render(gpt, grok, comparison, [_unresolved_decision(quote)])
    assert 'ב"ה' in text
    assert "ב״ה" not in text
    assert "unlocated" not in text
    assert "[A:" not in text
    treatment = typographic_equivalence(quote.gpt_text, quote.grok_text)
    assert treatment is not None
    assert treatment.canonical_reading == 'ב"ה'
    assert treatment.gpt_reading == "ב״ה"
    assert content_is_unresolved(comparison, [_unresolved_decision(quote)]) is True


# --- D5. Historical compatibility -------------------------------------------


def test_frozen_challenge_contract_bytes_are_unchanged() -> None:
    assert _sha(evidence_bound_v1_instructions()) == (
        "0537b61076abe2f3b30032d81164dfe7568a8384a5644bcb2add0ddce706d70a"
    )
    assert _sha(evidence_bound_v1_schema_text()) == (
        "4f392c8482390e8eb89e0a72c02b36a3aac837e3306fcd393791ceeac4bb4286"
    )
    assert _sha(challenge_instructions(evidence_bound=True)) == (
        "bb68ca1702fab28663e5fb89cebbce28805841a10dee341a05b4770116025945"
    )
    assert _sha(challenge_schema_text(evidence_bound=True)) == (
        "bfd18ce3d5f62a32b3291e48532cb2af6d1006c840d2df5dac70afea6e290866"
    )


def test_historical_unresolved_record_is_not_rewritten_by_equivalence() -> None:
    dispute = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "ב״ה",
        'ב"ה',
        dispute_id="dsp_d136a74dc363fcfc",
    )
    decision = _unresolved_decision(dispute)
    before = decision.model_dump()
    treatment = effective_reading_treatment(dispute.gpt_text, dispute.grok_text)
    equivalence = typographic_equivalence(dispute.gpt_text, dispute.grok_text)
    assert treatment == "TECHNICAL_EQUIVALENCE"
    assert equivalence is not None and equivalence.canonical_reading == 'ב"ה'
    assert decision.model_dump() == before
    assert decision.result_class == "UNRESOLVED"
    assert decision.basis == "PROVIDER_UNRESOLVED"
    assert dispute.gpt_text == "ב״ה"


def test_phase1_tentative_support_still_cannot_select() -> None:
    dispute = Dispute(
        dispute_id="dsp-phase1",
        category=DisputeCategory.WORDING,
        page_id="page_001",
        region_id="r1",
        gpt_region_ids=["r1"],
        grok_region_ids=["r1"],
        gpt_text="Alpha",
        grok_text="Alfa",
        substantive=True,
    )
    scope_allowed = {("GROUP", "group-1")}
    from transcription_review_agent.review.adjudicate import DisputeEvidenceScope

    scope = DisputeEvidenceScope(
        dispute_id=dispute.dispute_id,
        page_id="page_001",
        allowed=frozenset(scope_allowed),
    )
    result = reconcile_challenge(
        dispute,
        ChallengeDecision(
            dispute_id=dispute.dispute_id,
            decision="CANDIDATE_X",
            third_reading=None,
            visual_evidence="hedged",
            evidence_ref=EvidenceReference(
                kind="GROUP", evidence_id="group-1", page_id="page_001"
            ),
            evidence_assessment="TENTATIVE_SUPPORT",
        ),
        ChallengeDecision(
            dispute_id=dispute.dispute_id,
            decision="CANDIDATE_X",
            third_reading=None,
            visual_evidence="hedged",
            evidence_ref=EvidenceReference(
                kind="GROUP", evidence_id="group-1", page_id="page_001"
            ),
            evidence_assessment="TENTATIVE_SUPPORT",
        ),
        scope,
    )
    assert result.result_class == "UNRESOLVED"
    assert result.basis == "TENTATIVE_SUPPORT"
    assert result.selected_reading is None
    assert result.decision == "UNRESOLVED"


def test_mixed_typographic_and_real_difference_is_not_technical_equivalence() -> None:
    left = "ב״ה extra"
    right = 'ב"ה other'
    assert typographic_equivalence(left, right) is None
    assert effective_reading_treatment(left, right) == "DISTINCT_READINGS"
    comparison = _compare(_page(left), _page(right))
    assert comparison.disputes[0].substantive is True
    assert comparison.disputes[0].gpt_text == left


def _line(left: str, right: str, disputes: list[Dispute]) -> str:
    gpt = _output(_page(left))
    grok = _output(_page(right), "grok")
    return _render(
        gpt,
        grok,
        _comparison(
            gpt,
            grok,
            disputes,
            [_alignment(left, right, alignment_id="aln", sequence=1)],
        ),
    )


def test_represented_change_hunk_is_not_duplicated() -> None:
    left = "alpha beta"
    right = "alpha gamma"
    dispute = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "beta",
        "gamma",
        dispute_id="dsp-hunk",
    )
    text = _line(left, right, [dispute])
    assert text.count("[beta / gamma]") == 1
    assert "dsp-hunk" not in text


def test_same_line_token_does_not_hide_a_separate_insertion() -> None:
    line = "mot à mot"
    insertion = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "",
        "à",
        dispute_id="dsp-extra-a",
    )
    text = _line(line, line, [insertion])
    assert "mot à mot" in text
    assert "[∅ / à]" in text


def test_two_identical_notes_on_one_line_stay_distinguishable() -> None:
    line = "mot à mot"
    first = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "",
        "à",
        dispute_id="dsp-a-1",
    )
    second = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "",
        "à",
        dispute_id="dsp-a-2",
    )
    text = _line(line, line, [first, second])
    assert "[dsp-a-1: [∅ / à]]" in text
    assert "[dsp-a-2: [∅ / à]]" in text


def test_unlocated_note_is_not_silently_suppressed() -> None:
    left = _page(
        "alpha", regions=[_region("r1", 1, ["alpha"]), _region("r2", 2, ["beta"])]
    )
    right = _page(
        "alpha", regions=[_region("r1", 1, ["alpha"]), _region("r2", 2, ["beta"])]
    )
    note = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "",
        "à",
        dispute_id="dsp-unplaced",
        gpt_regions=["r1", "r2"],
        grok_regions=["r1", "r2"],
    )
    gpt = _output(left)
    grok = _output(right, "grok")
    text = _render(
        gpt,
        grok,
        _comparison(
            gpt,
            grok,
            [note],
            [
                _alignment("alpha", "alpha", alignment_id="aln-1", sequence=1),
                _alignment(
                    "beta",
                    "beta",
                    alignment_id="aln-2",
                    sequence=2,
                    gpt_regions=["r2"],
                    grok_regions=["r2"],
                ),
            ],
        ),
    )
    assert "[unlocated dsp-unplaced: [∅ / à]]" in text


def test_canonical_punctuation_does_not_merge_distinct_notes() -> None:
    line = "word"
    em = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "word\u2014",
        "word",
        dispute_id="dsp-em",
    )
    en = _dispute(
        DisputeCategory.CANCELLATION_OR_INSERTION,
        "word\u2013",
        "word",
        dispute_id="dsp-en",
    )
    text = _line(line, line, [em, en])
    assert "[dsp-em:" in text
    assert "[dsp-en:" in text
    assert em.gpt_text == "word\u2014"
    assert en.gpt_text == "word\u2013"


def test_partial_agreement_preview_does_not_replace_complete_readings() -> None:
    dispute = _dispute(
        DisputeCategory.WORDING,
        "ci-jointes dans un Canard enchaîné",
        "ci-joints dans un canard enchaîné",
        dispute_id="dsp_6b319f0ea344747c",
    )
    from transcription_review_agent.review.adjudicate import DisputeEvidenceScope

    scope = DisputeEvidenceScope(
        dispute_id=dispute.dispute_id,
        page_id="page_001",
        allowed=frozenset({("GROUP", "group-1")}),
    )
    reference = EvidenceReference(
        kind="GROUP", evidence_id="group-1", page_id="page_001"
    )
    result = reconcile_challenge(
        dispute,
        ChallengeDecision(
            dispute_id=dispute.dispute_id,
            decision="CANDIDATE_X",
            third_reading=None,
            visual_evidence="left",
            evidence_ref=reference,
            evidence_assessment="SUPPORTS_DECISION",
        ),
        ChallengeDecision(
            dispute_id=dispute.dispute_id,
            decision="CANDIDATE_Y",
            third_reading=None,
            visual_evidence="right",
            evidence_ref=reference,
            evidence_assessment="SUPPORTS_DECISION",
        ),
        scope,
    )
    assert result.result_class == "UNRESOLVED"
    assert result.selected_reading is None
    assert result.partial_agreements
    readings = complete_alternative_readings(dispute, result)
    assert readings["gpt_text"] == "ci-jointes dans un Canard enchaîné"
    assert readings["grok_text"] == "ci-joints dans un canard enchaîné"
    assert readings["candidate_x_text"] == readings["gpt_text"]
    assert readings["candidate_y_text"] == readings["grok_text"]
    _line(dispute.gpt_text, dispute.grok_text, [dispute])
    assert dispute.gpt_text == "ci-jointes dans un Canard enchaîné"
    assert result.candidate_x_text == dispute.gpt_text
