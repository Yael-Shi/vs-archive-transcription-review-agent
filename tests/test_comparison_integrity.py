"""CR1 regression: representation, occurrence identity, order, and omission."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest
from pydantic import ValidationError
from transcription_review_agent.review.assemble import (
    classify_quality,
    render_transcription,
)
from transcription_review_agent.review.compare import compare_transcriptions
from transcription_review_agent.review.decision_integration import _integrated_page
from transcription_review_agent.review.desktop_result_intake import _assess
from transcription_review_agent.review.errors import ReviewOutputRejected
from transcription_review_agent.review.formatting import (
    decision_selects_dispute,
    render_aligned_span,
)
from transcription_review_agent.review.models import (
    FORBIDDEN_INPUTS,
    ApparatusNote,
    ComparisonFile,
    CoverageReport,
    Dispute,
    DisputeCategory,
    FirstPassOutput,
    LineReading,
    PageTranscription,
    ReconciledDecision,
    RegionAlignment,
    TextRegion,
    WorkRequest,
)
from transcription_review_agent.review.representation import (
    RepresentationConsistencyError,
    content_words,
    representation_problems,
    require_consistent_representation,
)
from transcription_review_agent.review.spans import link_alignment

SHA = "ab" * 32


def _coverage(region_ids: list[str]) -> CoverageReport:
    return CoverageReport(
        coverage_complete=True,
        unresolved_text_present=False,
        examined_region_ids=region_ids,
    )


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
    diplomatic: str | None = None,
    page_id: str = "page_001",
    reading_order: int = 1,
    insertions: list[ApparatusNote] | None = None,
) -> PageTranscription:
    if diplomatic is None:
        diplomatic = "\n".join(line.text for region in regions for line in region.lines)
    return PageTranscription(
        page_id=page_id,
        reading_order=reading_order,
        diplomatic_transcription=diplomatic,
        regions=regions,
        unreadable_spans=[],
        alternative_readings=[],
        attention_items=[],
        coverage=_coverage([region.region_id for region in regions]),
        cancellations=[],
        insertions=[] if insertions is None else insertions,
        marginal_notes=[],
        inaccessible_or_ambiguous=[],
    )


def _output(pages: list[PageTranscription], provider: str) -> FirstPassOutput:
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
        pages=pages,
    )


def _compare(
    left: PageTranscription | list[PageTranscription],
    right: PageTranscription | list[PageTranscription],
) -> ComparisonFile:
    gpt_pages = left if isinstance(left, list) else [left]
    grok_pages = right if isinstance(right, list) else [right]
    return compare_transcriptions(
        _output(gpt_pages, "gpt"),
        _output(grok_pages, "grok"),
        gpt_sha256=SHA,
        grok_sha256=SHA,
    )


def _request() -> WorkRequest:
    return WorkRequest(
        provider="gpt",
        provider_interface="GPT_WORK",
        task_id="task-gpt",
        job_id="job-gpt",
        batch_id="batch-000001",
        document_id=101,
        stage="first_pass",
        attempt=1,
        source_bundle_sha256=SHA,
        output_relative_path="first_pass/output/transcription_gpt.json",
        page_ids=["page_001"],
        forbidden_inputs=list(FORBIDDEN_INPUTS),
    )


def test_diplomatic_words_missing_from_lines_are_rejected() -> None:
    page = _page(
        [_region("r1", 1, ["Bonjour"])],
        diplomatic="Bonjour\nImportant missing line",
    )
    problems = representation_problems(page)
    assert any("Important missing line" in item for item in problems)
    output = _output([page], "gpt")
    before = output.model_dump()
    with pytest.raises(RepresentationConsistencyError, match="Important missing line"):
        require_consistent_representation(output)
    assert output.model_dump() == before
    grok = _page([_region("r1", 1, ["Bonjour"])])
    with pytest.raises(RepresentationConsistencyError):
        _compare(page, grok)


def test_structured_words_missing_from_diplomatic_are_rejected() -> None:
    page = _page(
        [_region("r1", 1, ["Bonjour", "Important missing line"])],
        diplomatic="Bonjour",
    )
    problems = representation_problems(page)
    assert any("Important missing line" in item for item in problems)
    schema_valid, identity_matches, failure = _assess(
        json.dumps(_output([page], "gpt").model_dump(mode="json")).encode("utf-8"),
        _request(),
    )
    assert schema_valid is False
    assert identity_matches is True
    assert failure is not None
    assert "Important missing line" in failure


def test_equivalent_representations_keep_case_and_markers() -> None:
    segmented = _page(
        [_region("r1", 1, ["Bonjour", "monde"])],
        diplomatic="Bonjour monde",
    )
    quoted = _page(
        [_region("r1", 1, ["“Bonjour” — monde"])],
        diplomatic='"Bonjour" - monde',
    )
    for page in (segmented, quoted):
        assert representation_problems(page) == []
        require_consistent_representation(_output([page], "gpt"))
    assert content_words(quoted.diplomatic_transcription) == ["bonjour", "monde"]
    rejected = (
        ("100%", "100"),
        ("1/2/52", "1 2 52"),
        ("Bonjour [illegible]", "Bonjour"),
        ("Le mot [deleted: secret]", "Le mot secret"),
        ("Polish", "polish"),
        ("Jean [sic]", "Jean"),
        ("Bonjour [illisible] (?)", "Bonjour"),
        ("Bonjour [biffé : mot]", "Bonjour mot"),
    )
    for diplomatic, structured in rejected:
        page = _page([_region("r1", 1, [structured])], diplomatic=diplomatic)
        problems = representation_problems(page)
        assert problems, diplomatic
        with pytest.raises(RepresentationConsistencyError):
            require_consistent_representation(_output([page], "gpt"))


def test_duplicate_line_identity_is_rejected() -> None:
    page = _page([_region("r1", 1, ["Bonjour", "monde"])])
    page.regions[0].lines[1].line_id = page.regions[0].lines[0].line_id
    problems = representation_problems(page)
    assert any("duplicate line_id" in item for item in problems)
    duplicate_region = _page(
        [
            _region("r1", 1, ["Bonjour"]),
            _region("r1", 2, ["monde"]),
        ]
    )
    assert any(
        "duplicate region_id" in item
        for item in representation_problems(duplicate_region)
    )


def test_repeated_disagreements_keep_distinct_deterministic_links() -> None:
    gpt = _page([_region("r1", 1, ["Bonjour", "Bonjour"])])
    grok = _page([_region("r1", 1, ["Bonsoir", "Bonsoir"])])
    first = _compare(gpt, grok)
    second = _compare(gpt, grok)
    disputes = [item for item in first.disputes if item.gpt_text == "Bonjour"]
    assert len(disputes) == 2
    assert len({item.dispute_id for item in disputes}) == 2
    assert len({item.alignment_id for item in disputes}) == 2
    assert [item.dispute_id for item in first.disputes] == [
        item.dispute_id for item in second.disputes
    ]
    assert [item.alignment_id for item in first.alignments] == [
        item.alignment_id for item in second.alignments
    ]
    for dispute in disputes:
        assert dispute.alignment_binding == "linked"
        linked = link_alignment(dispute, first.alignments)
        assert linked is not None
        assert linked.alignment_id == dispute.alignment_id
        assert linked.gpt_line_indexes != []
    assert disputes[0].alignment_id != disputes[1].alignment_id
    assert first.alignments[0].gpt_line_indexes == [0]
    assert first.alignments[1].gpt_line_indexes == [1]
    assert first.alignments[0].sequence == 0
    assert first.alignments[1].sequence == 1


def test_same_text_on_another_page_is_a_different_occurrence() -> None:
    left = [
        _page([_region("r1", 1, ["Bonjour"])], page_id="page_001", reading_order=1),
        _page([_region("r1", 1, ["Bonjour"])], page_id="page_002", reading_order=2),
    ]
    right = [
        _page([_region("r1", 1, ["Bonsoir"])], page_id="page_001", reading_order=1),
        _page([_region("r1", 1, ["Bonsoir"])], page_id="page_002", reading_order=2),
    ]
    comparison = _compare(left, right)
    disputes = [item for item in comparison.disputes if item.gpt_text == "Bonjour"]
    assert {item.page_id for item in disputes} == {"page_001", "page_002"}
    assert len({item.dispute_id for item in disputes}) == 2
    assert len({item.alignment_id for item in disputes}) == 2


def test_identical_region_id_strings_stay_provider_specific() -> None:
    comparison = _compare(
        _page([_region("r1", 1, ["Bonjour", "Bonjour"])]),
        _page([_region("r1", 1, ["Bonsoir", "Bonsoir"])]),
    )
    assert [item.gpt_region_ids for item in comparison.alignments] == [["r1"], ["r1"]]
    assert [item.grok_region_ids for item in comparison.alignments] == [["r1"], ["r1"]]
    assert len({item.alignment_id for item in comparison.alignments}) == 2
    assert [item.gpt_line_ids for item in comparison.alignments] == [
        ["r1-l1"],
        ["r1-l2"],
    ]
    assert [item.grok_line_ids for item in comparison.alignments] == [
        ["r1-l1"],
        ["r1-l2"],
    ]
    assert [item.gpt_text for item in comparison.alignments] == ["Bonjour", "Bonjour"]
    assert [item.grok_text for item in comparison.alignments] == ["Bonsoir", "Bonsoir"]


def test_ambiguous_note_stays_unlinked() -> None:
    comparison = _compare(
        _page([_region("r-early", 1, ["lettre à Charles", "Salutations à tout"])]),
        _page(
            [_region("r-grok", 1, ["lettre à Charles", "Salutations à tout"])],
            insertions=[ApparatusNote(region_id="r-grok", text="à")],
        ),
    )
    notes = [
        item
        for item in comparison.disputes
        if item.category is DisputeCategory.CANCELLATION_OR_INSERTION
    ]
    assert len(notes) == 1
    assert notes[0].alignment_binding == "unlinked"
    assert notes[0].alignment_id is None
    assert link_alignment(notes[0], comparison.alignments) is None


def test_grok_only_lines_keep_alignment_order_in_both_renders() -> None:
    left = _page(
        [
            _region("a", 1, ["First anchor"]),
            _region("b", 2, ["Second anchor"]),
            _region("c", 3, ["Third anchor"]),
        ]
    )
    right = _page(
        [
            _region("a", 1, ["First anchor"]),
            _region("x", 2, ["UNRELATED XXX"]),
            _region("y", 3, ["UNRELATED YYY"]),
            _region("b", 4, ["Second anchor"]),
            _region("c", 5, ["Third anchor"]),
        ]
    )
    comparison = _compare(left, right)
    assert [item.sequence for item in comparison.alignments] == [0, 1, 2, 3, 4]
    assert [item.gpt_text or item.grok_text for item in comparison.alignments] == [
        "First anchor",
        "UNRELATED XXX",
        "UNRELATED YYY",
        "Second anchor",
        "Third anchor",
    ]
    standard = render_transcription(
        page_ids=["page_001"],
        gpt=_output([left], "gpt"),
        grok=_output([right], "grok"),
        comparison=comparison,
        decisions=[],
    )
    integrated = _integrated_page(
        left,
        right,
        comparison.disputes,
        comparison.alignments,
        {},
        {},
    )
    for rendered in (standard, integrated):
        assert rendered.index("First anchor") < rendered.index("UNRELATED XXX")
        assert rendered.index("UNRELATED XXX") < rendered.index("UNRELATED YYY")
        assert rendered.index("UNRELATED YYY") < rendered.index("Second anchor")
        assert rendered.index("Second anchor") < rendered.index("Third anchor")


def test_gpt_only_lines_keep_alignment_order() -> None:
    left = _page(
        [
            _region("a", 1, ["First anchor"]),
            _region("x", 2, ["GPT ONLY ONE"]),
            _region("y", 3, ["GPT ONLY TWO"]),
            _region("b", 4, ["Second anchor"]),
        ]
    )
    right = _page(
        [_region("a", 1, ["First anchor"]), _region("b", 2, ["Second anchor"])]
    )
    comparison = _compare(left, right)
    assert [item.sequence for item in comparison.alignments] == [0, 1, 2, 3]
    rendered = render_transcription(
        page_ids=["page_001"],
        gpt=_output([left], "gpt"),
        grok=_output([right], "grok"),
        comparison=comparison,
        decisions=[],
    )
    assert rendered.index("GPT ONLY ONE") < rendered.index("GPT ONLY TWO")
    assert rendered.index("GPT ONLY TWO") < rendered.index("Second anchor")


def test_split_and_merged_spans_follow_emission_order() -> None:
    split = _compare(
        _page([_region("whole", 1, ["alpha beta"])]),
        _page([_region("p1", 1, ["alpha"]), _region("p2", 2, ["beta"])]),
    )
    assert [item.kind for item in split.alignments] == ["split"]
    assert [item.sequence for item in split.alignments] == [0]
    left = _page(
        [
            _region("gap", 1, ["ZZZZZZZZ"]),
            _region("body", 2, ["alpha beta"]),
        ]
    )
    right = _page(
        [
            _region("gap", 1, ["QQQQQQQQ"]),
            _region("p1", 2, ["alpha"]),
            _region("p2", 3, ["beta"]),
        ]
    )
    ordered = _compare(left, right)
    assert [item.kind for item in ordered.alignments] == ["missing", "missing", "split"]
    assert [item.sequence for item in ordered.alignments] == [0, 1, 2]
    rendered = render_transcription(
        page_ids=["page_001"],
        gpt=_output([left], "gpt"),
        grok=_output([right], "grok"),
        comparison=ordered,
        decisions=[],
    )
    assert rendered.index("ZZZZZZZZ") < rendered.index("QQQQQQQQ")
    assert rendered.index("QQQQQQQQ") < rendered.index("alpha")
    merged = _compare(
        _page([_region("p1", 1, ["alpha"]), _region("p2", 2, ["beta"])]),
        _page([_region("whole", 1, ["alpha beta"])]),
    )
    assert [item.kind for item in merged.alignments] == ["merged"]
    assert [item.sequence for item in merged.alignments] == [0]


def test_reading_order_disagreement_is_not_resolved_by_sequence() -> None:
    left = _page(
        [_region("a", 1, ["alpha"]), _region("b", 2, ["beta"])],
        diplomatic="alpha beta",
    )
    right = _page(
        [_region("b", 1, ["beta"]), _region("a", 2, ["alpha"])],
        diplomatic="beta alpha",
    )
    comparison = _compare(left, right)
    assert [item.sequence for item in comparison.alignments] == [0, 1]
    order = [
        item
        for item in comparison.disputes
        if item.category is DisputeCategory.READING_ORDER
    ]
    assert len(order) == 1
    assert order[0].alignment_binding == "unlinked"
    rendered = render_transcription(
        page_ids=["page_001"],
        gpt=_output([left], "gpt"),
        grok=_output([right], "grok"),
        comparison=comparison,
        decisions=[],
    )
    integrated = _integrated_page(
        left, right, comparison.disputes, comparison.alignments, {}, {}
    )
    for body in (rendered, integrated):
        assert "alpha beta" in body
        assert "beta alpha" in body


def test_one_sided_gap_is_a_structural_omission() -> None:
    comparison = _compare(
        _page([_region("a", 1, ["First anchor"]), _region("b", 2, ["secret token"])]),
        _page([_region("a", 1, ["First anchor"])]),
    )
    missing = [
        item
        for item in comparison.disputes
        if item.category is DisputeCategory.MISSING_CONTENT
    ]
    assert len(missing) == 1
    assert missing[0].gpt_text == "secret token"
    assert missing[0].grok_text == ""
    rendered = render_transcription(
        page_ids=["page_001"],
        gpt=_output(
            [
                _page(
                    [
                        _region("a", 1, ["First anchor"]),
                        _region("b", 2, ["secret token"]),
                    ]
                )
            ],
            "gpt",
        ),
        grok=_output([_page([_region("a", 1, ["First anchor"])])], "grok"),
        comparison=comparison,
        decisions=[],
    )
    assert "[secret token / ∅]" in rendered
    assert "secret token" in rendered


def test_unmatched_pair_is_not_a_confirmed_omission_or_a_forced_match() -> None:
    left_text = "The vineyard failed completely"
    right_text = "XXXXX QQQQQ ZZZZZ"
    comparison = _compare(
        _page([_region("a", 1, [left_text])]),
        _page([_region("b", 1, [right_text])]),
    )
    assert comparison.disputes
    assert all(
        item.category is not DisputeCategory.MISSING_CONTENT
        for item in comparison.disputes
    )
    assert all(
        item.category is DisputeCategory.UNALIGNED_TEXT for item in comparison.disputes
    )
    assert all(
        item.gpt_text == "" or item.grok_text == "" for item in comparison.disputes
    )
    rendered = render_transcription(
        page_ids=["page_001"],
        gpt=_output([_page([_region("a", 1, [left_text])])], "gpt"),
        grok=_output([_page([_region("b", 1, [right_text])])], "grok"),
        comparison=comparison,
        decisions=[],
    )
    assert left_text in rendered
    assert right_text in rendered
    assert "∅" not in rendered


def test_repeated_words_elsewhere_are_an_ambiguous_association() -> None:
    comparison = _compare(
        _page([_region("a", 1, ["shared alpha", "alpha"])]),
        _page([_region("b", 1, ["shared alpha"])]),
    )
    ambiguous = [
        item
        for item in comparison.disputes
        if item.category is DisputeCategory.AMBIGUOUS_ASSOCIATION
    ]
    assert len(ambiguous) == 1
    assert ambiguous[0].gpt_text == "alpha"
    assert ambiguous[0].alignment_binding == "linked"
    rendered = render_transcription(
        page_ids=["page_001"],
        gpt=_output([_page([_region("a", 1, ["shared alpha", "alpha"])])], "gpt"),
        grok=_output([_page([_region("b", 1, ["shared alpha"])])], "grok"),
        comparison=comparison,
        decisions=[],
    )
    assert "shared alpha" in rendered
    assert "[unassociated gpt: alpha]" in rendered
    assert "∅" not in rendered


def test_historical_comparison_keeps_legacy_ids_and_linking() -> None:
    payload = {
        "schema_version": "review-comparison-v1",
        "batch_id": "batch-000001",
        "document_id": 101,
        "source_bundle_sha256": SHA,
        "gpt_output_sha256": SHA,
        "grok_output_sha256": SHA,
        "page_originals": [
            {
                "page_id": "page_001",
                "gpt_diplomatic_transcription": "Bonjour",
                "grok_diplomatic_transcription": "Bonsoir",
            }
        ],
        "alignments": [
            {
                "alignment_id": "aln_legacy",
                "page_id": "page_001",
                "kind": "matched",
                "gpt_region_ids": ["r1"],
                "grok_region_ids": ["g1"],
                "gpt_text": "Bonjour",
                "grok_text": "Bonsoir",
                "sequence": 4,
            }
        ],
        "disputes": [
            {
                "dispute_id": "dsp_legacy",
                "category": "WORDING",
                "page_id": "page_001",
                "region_id": "r1",
                "gpt_region_ids": ["r1"],
                "grok_region_ids": ["g1"],
                "gpt_text": "Bonjour",
                "grok_text": "Bonsoir",
                "substantive": True,
            }
        ],
        "unresolved_text_page_ids": [],
    }
    loaded = ComparisonFile.model_validate(payload)
    assert loaded.schema_version == "review-comparison-v1"
    assert loaded.disputes[0].dispute_id == "dsp_legacy"
    assert loaded.disputes[0].alignment_binding is None
    assert loaded.disputes[0].alignment_id is None
    assert loaded.alignments[0].sequence == 4
    assert loaded.alignments[0].gpt_line_ids == []
    linked = link_alignment(loaded.disputes[0], loaded.alignments)
    assert linked is not None
    assert linked.alignment_id == "aln_legacy"
    explicit = loaded.disputes[0].model_copy(
        update={"alignment_binding": "unlinked", "alignment_id": None}
    )
    assert link_alignment(explicit, loaded.alignments) is None


def test_codex_intake_rejects_the_same_inconsistency() -> None:
    from transcription_review_agent.review.codex_image_transcription import (
        validate_first_pass_output,
    )

    page = _page(
        [_region("r1", 1, ["Bonjour"])],
        diplomatic="Bonjour\nImportant missing line",
    )
    raw = json.dumps(_output([page], "gpt").model_dump(mode="json")).encode("utf-8")
    with pytest.raises(ReviewOutputRejected, match="Important missing line") as caught:
        validate_first_pass_output(raw, _request())
    assert caught.value.reason == "schema"


def test_paris_marseille_split_is_not_a_confirmed_omission() -> None:
    comparison = _compare(
        _page([_region("gpt", 1, ["The letter was sent to Paris"])]),
        _page(
            [
                _region("grok-a", 1, ["The letter was sent"]),
                _region("grok-b", 2, ["to Marseille"]),
            ]
        ),
    )
    texts = {(item.gpt_text, item.grok_text) for item in comparison.disputes}
    assert ("The letter was sent to Paris", "The letter was sent") in texts
    assert ("", "to Marseille") in texts
    marseille = next(
        item for item in comparison.disputes if "Marseille" in item.grok_text
    )
    assert marseille.category is DisputeCategory.UNALIGNED_TEXT
    assert all(
        item.category is not DisputeCategory.MISSING_CONTENT
        for item in comparison.disputes
    )
    rendered = render_transcription(
        page_ids=["page_001"],
        gpt=_output(
            [_page([_region("gpt", 1, ["The letter was sent to Paris"])])], "gpt"
        ),
        grok=_output(
            [
                _page(
                    [
                        _region("grok-a", 1, ["The letter was sent"]),
                        _region("grok-b", 2, ["to Marseille"]),
                    ]
                )
            ],
            "grok",
        ),
        comparison=comparison,
        decisions=[],
    )
    assert "Paris" in rendered
    assert "Marseille" in rendered
    assert "to Marseille / ∅" not in rendered
    assert "[unaligned grok: to Marseille]" in rendered


def test_multiline_unmatched_run_shares_boundary_uncertainty() -> None:
    grok_only = _compare(
        _page([_region("gpt", 1, ["The letter was sent to Paris yesterday"])]),
        _page(
            [
                _region("a", 1, ["The letter was sent"]),
                _region("b", 2, ["to Marseille"]),
                _region("c", 3, ["last week"]),
            ]
        ),
    )
    gpt_only = _compare(
        _page(
            [
                _region("a", 1, ["The letter was sent"]),
                _region("b", 2, ["to Paris"]),
                _region("c", 3, ["yesterday"]),
            ]
        ),
        _page([_region("grok", 1, ["The letter was sent to Marseille last week"])]),
    )
    anchored = _compare(
        _page(
            [
                _region("open", 1, ["Shared opening"]),
                _region("body", 2, ["The letter was sent to Paris yesterday"]),
                _region("close", 3, ["Shared closing"]),
            ]
        ),
        _page(
            [
                _region("open", 1, ["Shared opening"]),
                _region("a", 2, ["The letter was sent"]),
                _region("b", 3, ["to Marseille"]),
                _region("c", 4, ["last week"]),
                _region("close", 5, ["Shared closing"]),
            ]
        ),
    )
    for comparison, leftovers in (
        (grok_only, ("to Marseille", "last week")),
        (gpt_only, ("to Paris", "yesterday")),
        (anchored, ("to Marseille", "last week")),
    ):
        for text in leftovers:
            dispute = next(
                item
                for item in comparison.disputes
                if text in {item.gpt_text, item.grok_text}
            )
            assert dispute.category is DisputeCategory.UNALIGNED_TEXT
        assert all(
            item.category is not DisputeCategory.MISSING_CONTENT
            for item in comparison.disputes
        )
    between_anchors = _compare(
        _page(
            [
                _region("a", 1, ["First anchor"]),
                _region("b", 2, ["Second anchor"]),
            ]
        ),
        _page(
            [
                _region("a", 1, ["First anchor"]),
                _region("x", 2, ["UNRELATED XXX"]),
                _region("y", 3, ["UNRELATED YYY"]),
                _region("b", 4, ["Second anchor"]),
            ]
        ),
    )
    omissions = [
        item.grok_text
        for item in between_anchors.disputes
        if item.category is DisputeCategory.MISSING_CONTENT
    ]
    assert omissions == ["UNRELATED XXX", "UNRELATED YYY"]
    mixed = _compare(
        _page(
            [
                _region("a", 1, ["The letter was sent to Paris yesterday"]),
                _region("b", 2, ["last week remains noted"]),
            ]
        ),
        _page(
            [
                _region("a", 1, ["The letter was sent"]),
                _region("b", 2, ["to Marseille"]),
                _region("c", 3, ["last week"]),
                _region("d", 4, ["last week remains noted"]),
            ]
        ),
    )
    by_text = {
        item.grok_text: item.category
        for item in mixed.disputes
        if item.grok_text in {"to Marseille", "last week"}
    }
    assert by_text == {
        "to Marseille": DisputeCategory.UNALIGNED_TEXT,
        "last week": DisputeCategory.AMBIGUOUS_ASSOCIATION,
    }


def test_supported_uncertain_decision_selects_its_reading() -> None:
    for category, marker in (
        (DisputeCategory.UNALIGNED_TEXT, "unaligned"),
        (DisputeCategory.AMBIGUOUS_ASSOCIATION, "unassociated"),
    ):
        dispute = _span_dispute(category)
        decision = _supported_decision(dispute, "CANDIDATE_X", dispute.gpt_text)
        assert decision_selects_dispute(decision, dispute) is True
        rendered = render_aligned_span(
            dispute.gpt_text,
            dispute.grok_text,
            [dispute],
            {dispute.dispute_id: decision},
        )
        assert rendered == dispute.gpt_text
        assert marker not in rendered
        quality = classify_quality(
            single_provider=False,
            gpt=None,
            grok=None,
            comparison=_v2_comparison(dispute),
            decisions=[decision],
        )
        assert quality.value == "RESOLVED_WITH_WARNINGS"


def test_unresolved_uncertain_decision_keeps_the_marker() -> None:
    dispute = _span_dispute(DisputeCategory.UNALIGNED_TEXT)
    unresolved = ReconciledDecision(
        dispute_id=dispute.dispute_id,
        decision="UNRESOLVED",
        agreed=False,
        result_class="UNRESOLVED",
        basis="INSUFFICIENT_EVIDENCE",
        selected_reading=None,
    )
    unsupported = _supported_decision(dispute, "CANDIDATE_X", "a different reading")
    for decision in (None, unresolved, unsupported):
        assert decision_selects_dispute(decision, dispute) is False
        decisions = {} if decision is None else {dispute.dispute_id: decision}
        rendered = render_aligned_span(
            dispute.gpt_text, dispute.grok_text, [dispute], decisions
        )
        assert rendered == "[unaligned gpt: The vineyard failed completely]"
        assert "∅" not in rendered
    quality = classify_quality(
        single_provider=False,
        gpt=None,
        grok=None,
        comparison=_v2_comparison(dispute),
        decisions=[unresolved],
    )
    assert quality.value == "UNRESOLVED_CONTENT"
    other = _span_dispute(DisputeCategory.AMBIGUOUS_ASSOCIATION, dispute_id="dsp_other")
    conflict = render_aligned_span(
        dispute.gpt_text,
        dispute.grok_text,
        [dispute, other],
        {
            dispute.dispute_id: _supported_decision(
                dispute, "CANDIDATE_X", dispute.gpt_text
            ),
            other.dispute_id: _supported_decision(
                other, "CANDIDATE_Y", other.grok_text
            ),
        },
    )
    assert "unaligned" in conflict or "unassociated" in conflict


def test_v2_contract_rejects_malformed_links_and_keeps_a_valid_record() -> None:
    valid = _v2_payload()
    loaded = ComparisonFile.model_validate(valid)
    assert loaded.schema_version == "review-comparison-v2"
    assert loaded.disputes[0].alignment_binding == "linked"
    unbound = deepcopy(valid)
    unbound["disputes"][0].pop("alignment_binding")
    unbound["disputes"][0].pop("alignment_id")
    dangling = deepcopy(valid)
    dangling["disputes"][0]["alignment_id"] = "aln_missing"
    wrong_page = deepcopy(valid)
    wrong_page["disputes"][0]["page_id"] = "page_002"
    duplicate_dispute = deepcopy(valid)
    duplicate_dispute["disputes"].append(deepcopy(valid["disputes"][0]))
    duplicate_alignment = deepcopy(valid)
    duplicate_alignment["alignments"].append(deepcopy(valid["alignments"][0]))
    broken_sequence = deepcopy(valid)
    broken_sequence["alignments"][0]["sequence"] = 2
    missing_occurrence = deepcopy(valid)
    missing_occurrence["alignments"][0]["gpt_line_ids"] = []
    missing_occurrence["alignments"][0]["gpt_line_indexes"] = []
    repeated_line = deepcopy(valid)
    extra = deepcopy(valid["alignments"][0])
    extra["alignment_id"] = "aln_two"
    extra["sequence"] = 1
    extra["gpt_text"] = "encore"
    extra["grok_text"] = "encore"
    extra["gpt_line_ids"] = ["gpt-l1"]
    extra["gpt_line_indexes"] = [1]
    extra["grok_line_ids"] = ["grok-l2"]
    extra["grok_line_indexes"] = [1]
    repeated_line["alignments"].append(extra)
    repeated_line["disputes"] = [
        {
            **valid["disputes"][0],
            "alignment_binding": "unlinked",
            "alignment_id": None,
        }
    ]
    cases = (
        unbound,
        dangling,
        wrong_page,
        duplicate_dispute,
        duplicate_alignment,
        broken_sequence,
        missing_occurrence,
        repeated_line,
    )
    for payload in cases:
        with pytest.raises(ValidationError):
            ComparisonFile.model_validate(payload)


def _span_dispute(
    category: DisputeCategory, *, dispute_id: str = "dsp_span"
) -> Dispute:
    return Dispute(
        dispute_id=dispute_id,
        category=category,
        page_id="page_001",
        gpt_text="The vineyard failed completely",
        grok_text="",
        substantive=True,
        alignment_id="aln_span",
        alignment_binding="linked",
    )


def _supported_decision(
    dispute: Dispute, code: str, selected: str
) -> ReconciledDecision:
    return ReconciledDecision(
        dispute_id=dispute.dispute_id,
        decision=code,  # type: ignore[arg-type]
        agreed=True,
        gpt_decision=code,  # type: ignore[arg-type]
        grok_decision=code,  # type: ignore[arg-type]
        remaining_uncertainty=True,
        result_class="AUTOMATICALLY_SUPPORTED",
        basis="DUAL_MODEL_VISUAL_SUPPORT",
        selected_reading=selected,
        candidate_x_text=dispute.gpt_text,
        candidate_y_text=dispute.grok_text,
    )


def _v2_comparison(dispute: Dispute) -> ComparisonFile:
    return ComparisonFile(
        batch_id="batch-000001",
        document_id=101,
        source_bundle_sha256=SHA,
        gpt_output_sha256=SHA,
        grok_output_sha256=SHA,
        page_originals=[],
        alignments=[
            RegionAlignment(
                alignment_id="aln_span",
                page_id="page_001",
                kind="missing",
                gpt_region_ids=["r1"],
                grok_region_ids=[],
                gpt_text=dispute.gpt_text,
                grok_text=dispute.grok_text,
                sequence=0,
                gpt_line_ids=["r1-l1"],
                gpt_line_indexes=[0],
            )
        ],
        disputes=[dispute],
        unresolved_text_page_ids=[],
    )


def _v2_payload() -> dict:
    return {
        "schema_version": "review-comparison-v2",
        "batch_id": "batch-000001",
        "document_id": 101,
        "source_bundle_sha256": SHA,
        "gpt_output_sha256": SHA,
        "grok_output_sha256": SHA,
        "page_originals": [],
        "alignments": [
            {
                "alignment_id": "aln_one",
                "page_id": "page_001",
                "kind": "matched",
                "gpt_region_ids": ["r1"],
                "grok_region_ids": ["g1"],
                "gpt_text": "Bonjour",
                "grok_text": "Bonsoir",
                "sequence": 0,
                "gpt_line_ids": ["gpt-l1"],
                "grok_line_ids": ["grok-l1"],
                "gpt_line_indexes": [0],
                "grok_line_indexes": [0],
            }
        ],
        "disputes": [
            {
                "dispute_id": "dsp_one",
                "category": "WORDING",
                "page_id": "page_001",
                "gpt_text": "Bonjour",
                "grok_text": "Bonsoir",
                "substantive": True,
                "alignment_id": "aln_one",
                "alignment_binding": "linked",
            }
        ],
        "unresolved_text_page_ids": [],
    }
