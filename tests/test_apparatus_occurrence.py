"""Apparatus notes follow recorded occurrence evidence.

A diplomatic mark identifies where the provider recorded the note. It does
not show that the handwriting was read correctly. A repeated token is not
an occurrence. An unresolved note stays in the comparison and is not
attached to a span.
"""

from __future__ import annotations

from transcription_review_agent.review.compare import compare_transcriptions
from transcription_review_agent.review.models import (
    ApparatusNote,
    AttentionItem,
    CoverageReport,
    DisputeCategory,
    FirstPassOutput,
    LineReading,
    PageTranscription,
    TextRegion,
)
from transcription_review_agent.review.spans import link_alignment

SHA = "ab" * 32


def _region(region_id: str, order: int, lines: list[str]) -> TextRegion:
    return TextRegion(
        region_id=region_id,
        order=order,
        lines=[
            LineReading(line_id=f"{region_id}-l{index}", text=line)
            for index, line in enumerate(lines, start=1)
        ],
    )


def _page(
    regions: list[TextRegion],
    *,
    insertions: list[ApparatusNote] | None = None,
    cancellations: list[ApparatusNote] | None = None,
    attention: list[AttentionItem] | None = None,
) -> PageTranscription:
    text = "\n".join(line.text for region in regions for line in region.lines)
    return PageTranscription(
        page_id="page_001",
        reading_order=1,
        diplomatic_transcription=text,
        regions=regions,
        unreadable_spans=[],
        alternative_readings=[],
        attention_items=[] if attention is None else attention,
        coverage=CoverageReport(
            coverage_complete=True,
            unresolved_text_present=False,
            examined_region_ids=[region.region_id for region in regions],
        ),
        cancellations=[] if cancellations is None else cancellations,
        insertions=[] if insertions is None else insertions,
        marginal_notes=[],
        inaccessible_or_ambiguous=[],
    )


def _output(page: PageTranscription, provider: str) -> FirstPassOutput:
    interface = "GPT_WORK" if provider == "gpt" else "GROK"
    return FirstPassOutput(
        provider=provider,  # type: ignore[arg-type]
        provider_interface=interface,  # type: ignore[arg-type]
        task_id=f"task-{provider}",
        job_id=f"job-{provider}",
        batch_id="batch-000001",
        document_id=101,
        attempt=1,
        source_bundle_sha256=SHA,
        pages=[page],
    )


def _compare(left: PageTranscription, right: PageTranscription):
    return compare_transcriptions(
        _output(left, "gpt"),
        _output(right, "grok"),
        gpt_sha256=SHA,
        grok_sha256=SHA,
    )


def _insertions(comparison):
    return [
        item
        for item in comparison.disputes
        if item.category is DisputeCategory.CANCELLATION_OR_INSERTION
    ]


def test_identical_region_ids_stay_with_their_provider() -> None:
    letter = "J'attends toujours ta réponse à ma lettre."
    plain = "Salutations à tout le monde"
    marked = "Salutations ^à^ tout le monde"
    comparison = _compare(
        _page(
            [
                _region("page_001-r04", 1, [letter]),
                _region("page_001-r06", 2, [plain]),
            ]
        ),
        _page(
            [
                _region("page_001-r02", 1, [letter]),
                _region("page_001-r04", 2, [marked]),
            ],
            insertions=[ApparatusNote(region_id="page_001-r04", text="à")],
        ),
    )
    insertions = _insertions(comparison)
    assert [(item.gpt_text, item.grok_text) for item in insertions] == [("", "à")]
    assert insertions[0].gpt_region_ids == ["page_001-r06"]
    assert insertions[0].grok_region_ids == ["page_001-r04"]


def test_marked_later_insertion_is_not_consumed_by_an_earlier_name() -> None:
    """The caret selects the recorded occurrence. It does not prove the ink."""

    charles = 'Dans ce courrier il y a une lettre à "Charley"'
    charles_grok = 'Dans ce courrier il y a une lettre à "Charles"'
    plain = "Salutations à tout le monde"
    marked = "Salutations ^à^ tout le monde"
    comparison = _compare(
        _page(
            [
                _region("r-charles", 1, [charles]),
                _region("r-salut", 2, [plain]),
            ],
            attention=[
                AttentionItem(kind="name", text="Charley", region_id="r-charles")
            ],
        ),
        _page(
            [_region("r-grok", 1, [charles_grok, marked])],
            insertions=[ApparatusNote(region_id="r-grok", text="à")],
            attention=[AttentionItem(kind="name", text="Charles", region_id="r-grok")],
        ),
    )
    names = [
        item
        for item in comparison.disputes
        if item.category is DisputeCategory.NAME_OR_ENTITY
    ]
    insertions = _insertions(comparison)
    assert len(names) == 1
    assert "Charley" in names[0].gpt_text
    assert names[0].gpt_region_ids == ["r-charles"]
    assert [(item.gpt_text, item.grok_text) for item in insertions] == [("", "à")]
    assert insertions[0].gpt_region_ids == ["r-salut"]
    assert insertions[0].grok_region_ids == ["r-grok"]
    assert "r-charles" not in insertions[0].gpt_region_ids
    linked = link_alignment(insertions[0], comparison.alignments)
    assert linked is not None
    assert linked.gpt_text == plain
    assert "^à^" in linked.grok_text


def test_repeated_token_without_a_mark_is_not_given_to_the_first_span() -> None:
    early = "lettre à Charles"
    later = "Salutations à tout le monde"
    comparison = _compare(
        _page(
            [
                _region("r-early", 1, [early]),
                _region("r-later", 2, [later]),
            ]
        ),
        _page(
            [_region("r-grok", 1, [early, later])],
            insertions=[ApparatusNote(region_id="r-grok", text="à")],
        ),
    )
    insertions = _insertions(comparison)
    assert len(insertions) == 1
    assert insertions[0].gpt_text == ""
    assert insertions[0].grok_text == "à"
    assert insertions[0].gpt_region_ids == []
    assert insertions[0].grok_region_ids == ["r-grok"]
    assert link_alignment(insertions[0], comparison.alignments) is None


def test_a_real_one_occurrence_apparatus_disagreement_is_kept() -> None:
    comparison = _compare(
        _page(
            [_region("r1", 1, ["youth and the middle"])],
            cancellations=[ApparatusNote(region_id="r1", text="and")],
        ),
        _page([_region("r1", 1, ["youth and the middle"])]),
    )
    insertions = _insertions(comparison)
    assert [(item.gpt_text, item.grok_text) for item in insertions] == [("and", "")]
    assert insertions[0].gpt_region_ids == ["r1"]
    assert insertions[0].grok_region_ids == ["r1"]
    assert insertions[0].substantive is True


def test_duplicate_marked_cancellation_is_not_emitted_again() -> None:
    early = "He served in the golden period"
    gpt_late = "defeated by ⟦the⟧ Israel"
    grok_late = "defeated by [deleted: the] Israel"
    comparison = _compare(
        _page(
            [_region("main", 1, [early, gpt_late])],
            cancellations=[ApparatusNote(region_id="main", text="the")],
        ),
        _page(
            [_region("main", 1, [early, grok_late])],
            cancellations=[ApparatusNote(region_id="main", text="the")],
        ),
    )
    assert _insertions(comparison) == []
    wording = [
        item for item in comparison.disputes if item.category is DisputeCategory.WORDING
    ]
    assert len(wording) == 1
    assert "⟦the⟧" in wording[0].gpt_text
    assert "[deleted: the]" in wording[0].grok_text


def test_several_marks_leave_the_note_unlinked() -> None:
    comparison = _compare(
        _page(
            [
                _region("r-early", 1, ["Salutations à tout le monde"]),
                _region("r-later", 2, ["hommages à Méira"]),
            ]
        ),
        _page(
            [
                _region(
                    "r-grok",
                    1,
                    ["Salutations ^à^ tout le monde", "hommages ^à^ Méira"],
                )
            ],
            insertions=[ApparatusNote(region_id="r-grok", text="à")],
        ),
    )
    insertions = _insertions(comparison)
    assert len(insertions) == 1
    assert insertions[0].grok_text == "à"
    assert insertions[0].gpt_region_ids == []
    assert insertions[0].grok_region_ids == ["r-grok"]
    assert link_alignment(insertions[0], comparison.alignments) is None


def test_conflicting_mark_and_textual_gap_are_not_guessed() -> None:
    comparison = _compare(
        _page(
            [
                _region(
                    "r-gpt",
                    1,
                    ["lettre à Charles", "Salutations ^à^ tout"],
                )
            ],
            insertions=[ApparatusNote(region_id="r-gpt", text="à")],
        ),
        _page(
            [
                _region("r-early", 1, ["lettre Charles"]),
                _region("r-later", 2, ["Salutations à tout"]),
            ]
        ),
    )
    insertions = _insertions(comparison)
    assert len(insertions) == 1
    assert insertions[0].gpt_text == "à"
    assert insertions[0].grok_text == ""
    assert insertions[0].gpt_region_ids == ["r-gpt"]
    assert insertions[0].grok_region_ids == []
    assert link_alignment(insertions[0], comparison.alignments) is None
    assert all(item.gpt_region_ids != ["r-early"] for item in insertions)


def test_a_note_already_on_its_only_span_stays_there() -> None:
    comparison = _compare(
        _page(
            [
                _region("r-other", 1, ["une autre ligne"]),
                _region("r-note", 2, ["Salutations à tout le monde"]),
            ]
        ),
        _page(
            [
                _region("r-other", 1, ["une autre ligne"]),
                _region("r-note", 2, ["Salutations ^à^ tout le monde"]),
            ],
            insertions=[ApparatusNote(region_id="r-note", text="à")],
        ),
    )
    insertions = _insertions(comparison)
    assert [(item.gpt_text, item.grok_text) for item in insertions] == [("", "à")]
    assert insertions[0].gpt_region_ids == ["r-note"]
    assert insertions[0].grok_region_ids == ["r-note"]
