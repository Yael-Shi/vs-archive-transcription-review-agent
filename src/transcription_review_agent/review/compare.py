"""Deterministic region alignment and dispute detection.

Line wrapping is not a disagreement. Confidence is not read and cannot
select a reading.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Literal

from transcription_review_agent.bundling.hashing import sha256_text
from transcription_review_agent.review.align import align_page_regions
from transcription_review_agent.review.models import (
    CHALLENGEABLE_CATEGORIES,
    DISPUTE_PRIORITY,
    ApparatusNote,
    ComparisonFile,
    Dispute,
    DisputeCategory,
    FirstPassOutput,
    LineReading,
    PageOriginals,
    PageTranscription,
    RegionAlignment,
)

from transcription_review_agent.review.representation import (
    phrase_occurs,
    require_consistent_representation,
)
from transcription_review_agent.review.typography import canonicalize_typography

_WORD = re.compile(r"\w+", flags=re.UNICODE)
_SPACE = re.compile(r"\s+")
# Marks that touch the recorded note text. They identify an occurrence.
# They do not show that the reading of the handwriting is correct.
_DIPLOMATIC_MARKS = set("^⟦⟧[]⟨⟩")
_UNBOUND = object()
_Binding = Literal["linked", "unlinked"]
_MONTHS = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "janvier",
    "février",
    "fevrier",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "aout",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
    "decembre",
}


def compare_transcriptions(
    gpt: FirstPassOutput,
    grok: FirstPassOutput,
    *,
    gpt_sha256: str,
    grok_sha256: str,
) -> ComparisonFile:
    """Align pages and regions, then classify disagreements."""

    if gpt.batch_id != grok.batch_id or gpt.document_id != grok.document_id:
        raise ValueError("provider files are not from the same document")
    if gpt.source_bundle_sha256 != grok.source_bundle_sha256:
        raise ValueError("provider files do not share a source bundle hash")
    require_consistent_representation(gpt)
    require_consistent_representation(grok)

    gpt_pages = {page.page_id: page for page in gpt.pages}
    grok_pages = {page.page_id: page for page in grok.pages}
    page_ids = list(
        dict.fromkeys(
            [page.page_id for page in gpt.pages] + [page.page_id for page in grok.pages]
        )
    )
    disputes: list[Dispute] = []
    alignments: list[RegionAlignment] = []
    originals: list[PageOriginals] = []
    unresolved_pages: list[str] = []
    for page_id in page_ids:
        left = gpt_pages.get(page_id)
        right = grok_pages.get(page_id)
        originals.append(
            PageOriginals(
                page_id=page_id,
                gpt_diplomatic_transcription=""
                if left is None
                else left.diplomatic_transcription,
                grok_diplomatic_transcription=""
                if right is None
                else right.diplomatic_transcription,
            )
        )
        if left is None or right is None:
            disputes.append(
                _dispute(
                    DisputeCategory.MISSING_CONTENT,
                    page_id,
                    None,
                    "" if left is None else left.diplomatic_transcription,
                    "" if right is None else right.diplomatic_transcription,
                )
            )
            continue
        if (
            left.coverage.unresolved_text_present
            or right.coverage.unresolved_text_present
        ):
            unresolved_pages.append(page_id)
        page_alignments = align_page_regions(left, right)
        alignments.extend(page_alignments)
        disputes.extend(_compare_page(left, right, page_alignments))

    _finalize_dispute_ids(disputes)
    disputes.sort(
        key=lambda item: (
            DISPUTE_PRIORITY[item.category],
            item.page_id,
            item.region_id or "",
            item.dispute_id,
        )
    )
    return ComparisonFile(
        batch_id=gpt.batch_id,
        document_id=gpt.document_id,
        source_bundle_sha256=gpt.source_bundle_sha256,
        gpt_output_sha256=gpt_sha256,
        grok_output_sha256=grok_sha256,
        page_originals=originals,
        alignments=alignments,
        disputes=disputes,
        unresolved_text_page_ids=unresolved_pages,
    )


def challengeable_disputes(comparison: ComparisonFile) -> list[Dispute]:
    """Punctuation and coverage stay in the report and are not challenged."""

    return [
        item
        for item in comparison.disputes
        if item.category in CHALLENGEABLE_CATEGORIES
    ]


def _compare_page(
    left: PageTranscription,
    right: PageTranscription,
    alignments: list[RegionAlignment],
) -> list[Dispute]:
    found: list[Dispute] = []
    if not left.coverage.coverage_complete or not right.coverage.coverage_complete:
        found.append(
            _dispute(
                DisputeCategory.COVERAGE_UNCERTAINTY,
                left.page_id,
                None,
                _coverage_text(left),
                _coverage_text(right),
            )
        )
    elif (
        left.coverage.inaccessible_or_ambiguous
        or right.coverage.inaccessible_or_ambiguous
    ):
        if (
            left.coverage.inaccessible_or_ambiguous
            != right.coverage.inaccessible_or_ambiguous
        ):
            found.append(
                _dispute(
                    DisputeCategory.COVERAGE_UNCERTAINTY,
                    left.page_id,
                    None,
                    _coverage_text(left),
                    _coverage_text(right),
                )
            )
    if any(item.kind == "reordered" for item in alignments):
        found.append(
            _dispute(
                DisputeCategory.READING_ORDER,
                left.page_id,
                None,
                ",".join(_region_sequence(left)),
                ",".join(_region_sequence(right)),
                gpt_region_ids=_region_sequence(left),
                grok_region_ids=_region_sequence(right),
            )
        )
    seen_notes: set[tuple[str, str, str]] = set()
    bindings = _note_occurrence_bindings(left, right, alignments)
    for alignment in alignments:
        if alignment.kind == "missing":
            found.append(
                _dispute(
                    _unmatched_category(alignment, alignments, left, right),
                    left.page_id,
                    alignment.gpt_region_ids[0]
                    if alignment.gpt_region_ids
                    else (
                        alignment.grok_region_ids[0]
                        if alignment.grok_region_ids
                        else None
                    ),
                    alignment.gpt_text,
                    alignment.grok_text,
                    gpt_region_ids=list(alignment.gpt_region_ids),
                    grok_region_ids=list(alignment.grok_region_ids),
                    alignment_id=alignment.alignment_id,
                    binding="linked",
                )
            )
            continue
        found.extend(_compare_span(left, right, alignment, seen_notes, bindings))
    found.extend(_unresolved_note_disputes(left, right, bindings))
    return _collapse_complementary_page_numerals(found)


def _compare_span(
    left_page: PageTranscription,
    right_page: PageTranscription,
    alignment: RegionAlignment,
    seen_notes: set[tuple[str, str, str]],
    bindings: dict[tuple[str, str, str], str | None],
) -> list[Dispute]:
    """Compare the lines in one alignment span, not the rest of their regions."""

    found: list[Dispute] = []
    left_text = alignment.gpt_text
    right_text = alignment.grok_text
    # Equivalence uses the canonical punctuation copy. The dispute stores
    # the raw provider strings, so evidence and dispute ids stay on the
    # original readings.
    left_cmp = canonicalize_typography(left_text)
    right_cmp = canonicalize_typography(right_text)
    left_words = _words(left_cmp)
    right_words = _words(right_cmp)
    region_ids = set(alignment.gpt_region_ids) | set(alignment.grok_region_ids)
    region_id = (
        alignment.gpt_region_ids[0]
        if alignment.gpt_region_ids
        else (alignment.grok_region_ids[0] if alignment.grok_region_ids else None)
    )
    surface_only = _same_diplomatic_surface(left_cmp, right_cmp)
    substantive_span = False
    if (
        left_cmp != right_cmp
        and surface_only
        and (left_words != right_words or _skeleton(left_cmp) != _skeleton(right_cmp))
    ):
        # Case, spacing, and punctuation that the canonical mapping does not
        # unify. Letters, digits, and accents still differ in
        # _diplomatic_surface, so they are not folded here.
        found.append(
            _span_dispute(
                DisputeCategory.PUNCTUATION,
                left_page,
                region_id,
                alignment,
                left_text,
                right_text,
            )
        )
    elif left_cmp != right_cmp and not surface_only and left_words != right_words:
        category = _classify_word_diff(
            left_page,
            right_page,
            _span_lines(left_cmp),
            _span_lines(right_cmp),
            left_words,
            right_words,
            region_ids,
        )
        found.append(
            _span_dispute(
                category, left_page, region_id, alignment, left_text, right_text
            )
        )
        substantive_span = category in CHALLENGEABLE_CATEGORIES
    elif (
        left_cmp != right_cmp
        and not surface_only
        and _skeleton(left_cmp) != _skeleton(right_cmp)
    ):
        found.append(
            _span_dispute(
                DisputeCategory.PUNCTUATION,
                left_page,
                region_id,
                alignment,
                left_text,
                right_text,
            )
        )
    found.extend(
        _apparatus_disputes(
            left_page,
            right_page,
            region_id,
            left_text,
            right_text,
            seen_notes,
            list(alignment.gpt_region_ids),
            list(alignment.grok_region_ids),
            alignment.alignment_id,
            bindings,
            record_cancellation=not substantive_span,
        )
    )
    return found


def _span_dispute(
    category: DisputeCategory,
    page: PageTranscription,
    region_id: str | None,
    alignment: RegionAlignment,
    left_text: str,
    right_text: str,
) -> Dispute:
    return _dispute(
        category,
        page.page_id,
        region_id,
        left_text,
        right_text,
        gpt_region_ids=list(alignment.gpt_region_ids),
        grok_region_ids=list(alignment.grok_region_ids),
        alignment_id=alignment.alignment_id,
        binding="linked",
    )


def _span_lines(text: str) -> list[LineReading]:
    if text == "":
        return []
    return [
        LineReading(line_id=f"span-{index}", text=line)
        for index, line in enumerate(text.split("\n"))
    ]


def _classify_word_diff(
    left_page: PageTranscription,
    right_page: PageTranscription,
    left_lines: list,
    right_lines: list,
    left_words: list[str],
    right_words: list[str],
    region_ids: set[str],
) -> DisputeCategory:
    if _whole_lines_missing(left_lines, right_lines):
        return DisputeCategory.MISSING_CONTENT
    differing = set(left_words).symmetric_difference(right_words)
    names = _attention_words(
        left_page,
        right_page,
        region_ids,
        {"name", "place", "organization", "event", "term"},
    )
    if differing & names:
        return DisputeCategory.NAME_OR_ENTITY
    if (
        _attention_words(left_page, right_page, region_ids, {"date", "number"})
        & differing
    ):
        return DisputeCategory.DATE_OR_NUMBER
    if any(_is_date_or_number_token(token) for token in differing):
        return DisputeCategory.DATE_OR_NUMBER
    return DisputeCategory.WORDING


def _apparatus_disputes(
    left_page: PageTranscription,
    right_page: PageTranscription,
    region_id: str | None,
    left_span: str,
    right_span: str,
    seen_notes: set[tuple[str, str, str]],
    gpt_region_ids: list[str],
    grok_region_ids: list[str],
    alignment_id: str,
    bindings: dict[tuple[str, str, str], str | None],
    *,
    record_cancellation: bool,
) -> list[Dispute]:
    pairs = (
        (left_page.cancellations, right_page.cancellations, True),
        (left_page.insertions, right_page.insertions, True),
        (left_page.marginal_notes, right_page.marginal_notes, False),
    )
    found: list[Dispute] = []
    for left_notes, right_notes, cancellation in pairs:
        # Region ids are provider-local. The same string in both files is
        # not one region, so each note is matched only to its owner's ids.
        left_text = _notes_for_span(
            left_notes,
            set(gpt_region_ids),
            left_span,
            seen_notes,
            "gpt",
            alignment_id,
            bindings,
        )
        right_text = _notes_for_span(
            right_notes,
            set(grok_region_ids),
            right_span,
            seen_notes,
            "grok",
            alignment_id,
            bindings,
        )
        if left_text == right_text:
            continue
        if canonicalize_typography(left_text) == canonicalize_typography(right_text):
            continue
        if (
            cancellation
            and not record_cancellation
            and _notes_already_in_span(left_text, right_text, left_span, right_span)
        ):
            continue
        found.append(
            _dispute(
                DisputeCategory.CANCELLATION_OR_INSERTION,
                left_page.page_id,
                region_id,
                left_text,
                right_text,
                gpt_region_ids=gpt_region_ids,
                grok_region_ids=grok_region_ids,
                alignment_id=alignment_id,
                binding="linked",
            )
        )
    return found


def _notes_already_in_span(
    left_note: str, right_note: str, left_span: str, right_span: str
) -> bool:
    """True when each recorded note is already present in that side's span text."""

    return _note_text_in_span(left_note, left_span) and _note_text_in_span(
        right_note, right_span
    )


def _note_text_in_span(note: str, span: str) -> bool:
    if not note.strip():
        return True
    return all(_note_words_in(span, line) for line in note.split("\n") if line.strip())


def _whole_lines_missing(left_lines: list, right_lines: list) -> bool:
    left = Counter(tuple(_words(line.text)) for line in left_lines)
    right = Counter(tuple(_words(line.text)) for line in right_lines)
    if left == right:
        return False
    return _counter_subset(left, right) or _counter_subset(right, left)


def _counter_subset(
    small: Counter[tuple[str, ...]], large: Counter[tuple[str, ...]]
) -> bool:
    if not small or not large:
        return bool(small) != bool(large) and (bool(small) or bool(large))
    return all(large[key] >= count for key, count in small.items()) and small != large


def _attention_words(
    left_page: PageTranscription,
    right_page: PageTranscription,
    region_ids: set[str],
    kinds: set[str],
) -> set[str]:
    words: set[str] = set()
    for page in (left_page, right_page):
        for item in page.attention_items:
            if item.region_id in region_ids and item.kind in kinds:
                words.update(_words(item.text))
    return words


def _is_date_or_number_token(token: str) -> bool:
    lowered = token.casefold()
    return token.isdigit() or lowered in _MONTHS


def _region_sequence(page: PageTranscription) -> list[str]:
    return [
        region.region_id for region in sorted(page.regions, key=lambda item: item.order)
    ]


def _diplomatic_surface(text: str) -> str:
    """Letters and digits only, casefolded. Accents and different letters remain."""

    return "".join(character for character in text.casefold() if character.isalnum())


def _same_diplomatic_surface(left: str, right: str) -> bool:
    return _diplomatic_surface(left) == _diplomatic_surface(right)


def _collapse_complementary_page_numerals(found: list[Dispute]) -> list[Dispute]:
    """One dispute when two one-sided spans are the same page numeral.

    The original strings are kept. A missing sentence, a year, or two different
    numerals are left unchanged.
    """

    groups: dict[str, list[Dispute]] = {}
    kept: list[Dispute] = []
    for item in found:
        key = _page_numeral_key(item)
        if key is None:
            kept.append(item)
            continue
        groups.setdefault(key, []).append(item)
    for items in groups.values():
        if len(items) == 2 and _complementary_sides(items[0], items[1]):
            kept.append(_merge_page_numeral(items[0], items[1]))
        else:
            kept.extend(items)
    return kept


def _page_numeral_key(item: Dispute) -> str | None:
    # A one-sided numeral can be an omission, an unmatched neighbor, or an
    # ambiguous recurrence. The complementary-numeral merge only needs the
    # one-sided digit text; it does not treat that text as a confirmed omission.
    if item.category not in {
        DisputeCategory.MISSING_CONTENT,
        DisputeCategory.UNALIGNED_TEXT,
        DisputeCategory.AMBIGUOUS_ASSOCIATION,
    }:
        return None
    left = item.gpt_text.strip()
    right = item.grok_text.strip()
    if bool(left) == bool(right):
        return None
    text = left or right
    digits: list[str] = []
    for character in text:
        if character.isalpha():
            return None
        if character.isdigit():
            digits.append(character)
    if not digits or len(digits) > 3:
        return None
    return "".join(digits)


def _complementary_sides(first: Dispute, second: Dispute) -> bool:
    def gpt_only(item: Dispute) -> bool:
        return bool(item.gpt_text.strip()) and not item.grok_text.strip()

    def grok_only(item: Dispute) -> bool:
        return bool(item.grok_text.strip()) and not item.gpt_text.strip()

    return (gpt_only(first) and grok_only(second)) or (
        grok_only(first) and gpt_only(second)
    )


def _merge_page_numeral(first: Dispute, second: Dispute) -> Dispute:
    gpt = first if first.gpt_text.strip() else second
    grok = second if gpt is first else first
    if not grok.grok_text.strip():
        gpt, grok = grok, gpt
    return _dispute(
        DisputeCategory.PUNCTUATION,
        gpt.page_id,
        gpt.region_id or grok.region_id,
        gpt.gpt_text,
        grok.grok_text,
        gpt_region_ids=list(dict.fromkeys([*gpt.gpt_region_ids, *grok.gpt_region_ids])),
        grok_region_ids=list(
            dict.fromkeys([*gpt.grok_region_ids, *grok.grok_region_ids])
        ),
    )


def _words(text: str) -> list[str]:
    return _WORD.findall(text)


def _skeleton(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


def _notes_for_span(
    notes: list[ApparatusNote],
    region_ids: set[str],
    span: str,
    seen_notes: set[tuple[str, str, str]],
    side: str,
    alignment_id: str,
    bindings: dict[tuple[str, str, str], str | None],
) -> str:
    """Keep one owner's note on the occurrence the evidence identifies.

    ``region_ids`` are that provider's ids for this span. A raw id that also
    occurs in the other provider's transcription does not qualify the note.
    A repeated token is not enough. The note is selected only on the span
    ``bindings`` names. ``seen_notes`` keeps that note off later spans.
    """

    chosen: list[str] = []
    for note in notes:
        if note.region_id not in region_ids:
            continue
        key = (side, note.region_id, note.text)
        if key in seen_notes:
            continue
        if not note.text.strip():
            seen_notes.add(key)
            chosen.append(note.text)
            continue
        target = bindings.get(key, _UNBOUND)
        if target is _UNBOUND or target != alignment_id:
            continue
        if not _note_words_in(span, note.text):
            continue
        seen_notes.add(key)
        chosen.append(note.text)
    return "\n".join(chosen)


def _note_occurrence_bindings(
    left: PageTranscription,
    right: PageTranscription,
    alignments: list[RegionAlignment],
) -> dict[tuple[str, str, str], str | None]:
    """Map each note to one alignment id, or None when no occurrence is safe.

    One diplomatic mark adjacent to the note selects that span even when the
    same token also occurs unmarked. Several marks, a mark that disagrees
    with another span where only this provider has the note words, or several
    unmarked occurrences select nothing. A missing mark is not replaced by
    the first token.
    """

    bindings: dict[tuple[str, str, str], str | None] = {}
    sides = (
        ("gpt", left, "gpt_region_ids", "gpt_text"),
        ("grok", right, "grok_region_ids", "grok_text"),
    )
    for side, page, id_name, text_name in sides:
        notes = [*page.cancellations, *page.insertions, *page.marginal_notes]
        for note in notes:
            if not note.text.strip():
                continue
            candidates: list[str] = []
            marked: list[str] = []
            # The other side lacks the note words. That is textual evidence,
            # and it conflicts with a mark on a different span.
            textual: list[str] = []
            other_name = "grok_text" if side == "gpt" else "gpt_text"
            for alignment in alignments:
                if note.region_id not in getattr(alignment, id_name):
                    continue
                span = getattr(alignment, text_name)
                if not _note_words_in(span, note.text):
                    continue
                candidates.append(alignment.alignment_id)
                if _marked_occurrence(span, note.text):
                    marked.append(alignment.alignment_id)
                if not _note_words_in(getattr(alignment, other_name), note.text):
                    textual.append(alignment.alignment_id)
            key = (side, note.region_id, note.text)
            mark_conflicts = len(marked) == 1 and any(
                item != marked[0] for item in textual
            )
            if mark_conflicts or len(marked) > 1:
                # Several marks, or a mark that disagrees with another span
                # where only this provider has the note words.
                bindings[key] = None
            elif len(marked) == 1:
                bindings[key] = marked[0]
            elif len(candidates) > 1:
                bindings[key] = None
            elif len(candidates) == 1:
                bindings[key] = candidates[0]
    return bindings


def _marked_occurrence(span: str, note: str) -> bool:
    """True when a diplomatic mark is immediately beside the note text."""

    raw = note.strip()
    if not raw or not _note_words_in(span, note):
        return False
    start = 0
    while True:
        index = span.find(raw, start)
        if index < 0:
            return False
        before = span[index - 1] if index else ""
        after_index = index + len(raw)
        after = span[after_index] if after_index < len(span) else ""
        if before in _DIPLOMATIC_MARKS or after in _DIPLOMATIC_MARKS:
            return True
        start = after_index


def _unresolved_note_disputes(
    left: PageTranscription,
    right: PageTranscription,
    bindings: dict[tuple[str, str, str], str | None],
) -> list[Dispute]:
    """Keep a note whose occurrence cannot be chosen, without choosing one.

    The dispute names the note's own region only. It does not borrow an
    aligned span. Equal note text on both sides is still not a disagreement.
    """

    found: list[Dispute] = []
    groups = (
        (left.cancellations, right.cancellations),
        (left.insertions, right.insertions),
        (left.marginal_notes, right.marginal_notes),
    )
    for left_notes, right_notes in groups:
        left_open = _ambiguous_notes(left_notes, "gpt", bindings)
        right_open = _ambiguous_notes(right_notes, "grok", bindings)
        used: set[int] = set()
        for note in left_open:
            match = _matching_note(note, right_open, used)
            if match is not None:
                used.add(match)
                continue
            found.append(
                _dispute(
                    DisputeCategory.CANCELLATION_OR_INSERTION,
                    left.page_id,
                    note.region_id,
                    note.text,
                    "",
                    gpt_region_ids=[note.region_id],
                    grok_region_ids=[],
                )
            )
        for index, note in enumerate(right_open):
            if index in used:
                continue
            found.append(
                _dispute(
                    DisputeCategory.CANCELLATION_OR_INSERTION,
                    left.page_id,
                    note.region_id,
                    "",
                    note.text,
                    gpt_region_ids=[],
                    grok_region_ids=[note.region_id],
                )
            )
    return found


def _ambiguous_notes(
    notes: list[ApparatusNote],
    side: str,
    bindings: dict[tuple[str, str, str], str | None],
) -> list[ApparatusNote]:
    chosen: list[ApparatusNote] = []
    seen: set[tuple[str, str, str]] = set()
    for note in notes:
        key = (side, note.region_id, note.text)
        if key in seen or bindings.get(key, _UNBOUND) is not None:
            continue
        seen.add(key)
        chosen.append(note)
    return chosen


def _matching_note(
    note: ApparatusNote, others: list[ApparatusNote], used: set[int]
) -> int | None:
    for index, other in enumerate(others):
        if index in used:
            continue
        if other.text == note.text or canonicalize_typography(
            other.text
        ) == canonicalize_typography(note.text):
            return index
    return None


def _note_words_in(span: str, note: str) -> bool:
    words = _words(span)
    note_words = _words(note)
    if not note_words:
        return False
    width = len(note_words)
    return any(
        words[index : index + width] == note_words
        for index in range(0, len(words) - width + 1)
    )


def _coverage_text(page: PageTranscription) -> str:
    inaccessible = ",".join(page.coverage.inaccessible_or_ambiguous)
    return f"coverage_complete={page.coverage.coverage_complete}; inaccessible={inaccessible}"


def dispute_identity_text(
    *,
    category: str,
    page_id: str,
    region_id: str | None,
    alignment_id: str | None,
    gpt_region_ids: list[str],
    grok_region_ids: list[str],
    gpt_text: str,
    grok_text: str,
    occurrence: int,
) -> str:
    """Extended id material used when the legacy key occurs more than once.

    A dispute whose legacy key is unique keeps the historical hash and does
    not use this string. A later reader must not recompute a stored id.
    """

    return "|".join(
        (
            category,
            page_id,
            region_id or "",
            alignment_id or "",
            ",".join(gpt_region_ids),
            ",".join(grok_region_ids),
            gpt_text,
            grok_text,
            str(occurrence),
        )
    )


def _unmatched_category(
    alignment: RegionAlignment,
    alignments: list[RegionAlignment],
    left: PageTranscription,
    right: PageTranscription,
) -> DisputeCategory:
    """Classify one unmatched span without calling it an omission by default.

    A gap that contains text from both providers is unaligned: the algorithm
    refused to pair those readings. A one-sided gap whose words also occur in
    the other transcription is an ambiguous association; that decision stays
    with the individual span. A one-sided run whose boundary neighbor already
    disagrees in its words is unaligned for every remaining member: an
    interior line is part of the same uncertain gap. Only a one-sided run
    with neither of those uncertainties is the structurally supported
    omission case. That case is still not a claim about the physical page.
    """

    index = alignments.index(alignment)
    start = index
    while start > 0 and alignments[start - 1].kind == "missing":
        start -= 1
    end = index
    while end + 1 < len(alignments) and alignments[end + 1].kind == "missing":
        end += 1
    run = alignments[start : end + 1]
    gpt_present = any(item.gpt_text.strip() for item in run)
    grok_present = any(item.grok_text.strip() for item in run)
    if gpt_present and grok_present:
        return DisputeCategory.UNALIGNED_TEXT
    text = alignment.gpt_text if alignment.gpt_text.strip() else alignment.grok_text
    other = right if alignment.gpt_text.strip() else left
    if phrase_occurs(text, other):
        return DisputeCategory.AMBIGUOUS_ASSOCIATION
    if _run_boundary_word_difference(alignments, start, end):
        return DisputeCategory.UNALIGNED_TEXT
    return DisputeCategory.MISSING_CONTENT


def _run_boundary_word_difference(
    alignments: list[RegionAlignment], start: int, end: int
) -> bool:
    """Whether either aligned span touching this unmatched run disagrees."""

    for neighbor_index in (start - 1, end + 1):
        if neighbor_index < 0 or neighbor_index >= len(alignments):
            continue
        neighbor = alignments[neighbor_index]
        left_words = _words(canonicalize_typography(neighbor.gpt_text))
        right_words = _words(canonicalize_typography(neighbor.grok_text))
        if left_words != right_words:
            return True
    return False


def legacy_dispute_key(
    *,
    category: str,
    page_id: str,
    region_id: str | None,
    gpt_text: str,
    grok_text: str,
) -> str:
    """The historical dispute-id material. Unique rows still hash this string."""

    return f"{category}|{page_id}|{region_id or ''}|{gpt_text}|{grok_text}"


def _finalize_dispute_ids(disputes: list[Dispute]) -> None:
    """Keep a unique legacy id, and distinguish only repeated occurrences.

    Historical comparisons stored the legacy hash. Recomputing a comparison
    whose rows were already unique must keep those ids so existing Challenge
    decisions still name them. A repeated legacy key cannot keep that hash:
    every occurrence, including the first, uses the extended material.
    """

    counts = Counter(
        legacy_dispute_key(
            category=item.category.value,
            page_id=item.page_id,
            region_id=item.region_id,
            gpt_text=item.gpt_text,
            grok_text=item.grok_text,
        )
        for item in disputes
    )
    seen: dict[str, int] = {}
    for dispute in disputes:
        key = legacy_dispute_key(
            category=dispute.category.value,
            page_id=dispute.page_id,
            region_id=dispute.region_id,
            gpt_text=dispute.gpt_text,
            grok_text=dispute.grok_text,
        )
        occurrence = seen.get(key, 0)
        seen[key] = occurrence + 1
        if counts[key] == 1:
            raw = key
            stored = 0
        else:
            stored = occurrence
            raw = dispute_identity_text(
                category=dispute.category.value,
                page_id=dispute.page_id,
                region_id=dispute.region_id,
                alignment_id=dispute.alignment_id,
                gpt_region_ids=list(dispute.gpt_region_ids),
                grok_region_ids=list(dispute.grok_region_ids),
                gpt_text=dispute.gpt_text,
                grok_text=dispute.grok_text,
                occurrence=stored,
            )
        dispute.occurrence = stored
        dispute.dispute_id = "dsp_" + sha256_text(raw)[:16]


def _dispute(
    category: DisputeCategory,
    page_id: str,
    region_id: str | None,
    gpt_text: str,
    grok_text: str,
    *,
    gpt_region_ids: list[str] | None = None,
    grok_region_ids: list[str] | None = None,
    alignment_id: str | None = None,
    binding: _Binding = "unlinked",
) -> Dispute:
    gpt_ids = [] if gpt_region_ids is None else list(gpt_region_ids)
    grok_ids = [] if grok_region_ids is None else list(grok_region_ids)
    stored_alignment = alignment_id if binding == "linked" else None
    if binding == "linked" and not stored_alignment:
        raise RuntimeError("a linked dispute requires the alignment that produced it")
    return Dispute(
        dispute_id="dsp_pending",
        category=category,
        page_id=page_id,
        region_id=region_id,
        gpt_region_ids=gpt_ids,
        grok_region_ids=grok_ids,
        gpt_text=gpt_text,
        grok_text=grok_text,
        substantive=category in CHALLENGEABLE_CATEGORIES,
        alignment_id=stored_alignment,
        alignment_binding=binding,
    )
