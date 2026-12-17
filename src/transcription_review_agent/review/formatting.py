"""Display-only formatting for a local merged transcription (slice A5).

The functions here are pure. They do not read files, state, a ledger, a
network, a database, a provider, or an archive, and they do not mutate
their inputs.

Structured comparison rows, decisions, and closure records stay
authoritative. The strings returned here are a view. They are not parsed
back into readings.

Conventions, applied only while rendering a new proposal:

- A single-line disagreement keeps text that is the same on both sides
  once, and wraps only the spans that differ: ``and [cannot / canot]
  accept presents.`` Side A is the GPT reading and side B the Grok reading.
  Nothing in that view selects a winner.
- Shared tokens are whitespace runs and balanced ``[...]`` annotations.
  An annotation stays one token, including a nested annotation inside it,
  so a minimizer cannot split ``[deleted: ...]`` or ``[biffé : ...]``.
- A differing span that contains ``/`` , or the same words moved, keeps
  the whole line as ``[reading A / reading B]``. A differing span that
  contains brackets stays local and labeled, so the brackets are not the
  alternative syntax: ``étaient [A: personnellement / B: [biffé : personnellement]] entièrement``.
  Text that is the same on both sides stays outside that span.
- A missing side (the empty string) is the display token ``∅``:
  ``[reading / ∅]`` or ``[∅ / reading]``. ``∅`` is not an archival character.
- A reading that contains a line break uses one labeled block. Line breaks
  inside each side are kept. The block is not flattened and is not a parser::

      [A:
      <exact side A, or ∅>
      /
      B:
      <exact side B, or ∅>]

- Cancellation and insertion text is copied as the provider wrote it.
- ``[illegible]`` is substituted only when ``unreadable_spans`` explicitly
  marks that whole side. Generic uncertainty is not illegible.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher

from transcription_review_agent.review.models import (
    ChallengeClosureRecord,
    ComparisonFile,
    Dispute,
    DisputeCategory,
    FirstPassOutput,
    PageTranscription,
    ReconciledDecision,
    RecordedAlternativeReading,
)
from transcription_review_agent.review.spans import words
from transcription_review_agent.review.typography import (
    canonicalize_typography,
    typographic_equivalence,
)

MISSING_SIDE = "∅"
ILLEGIBLE_DISPLAY = "[illegible]"
_ILLEGIBLE_MARKERS = frozenset({"illegible", "[illegible]"})
_UNSAFE_ALTERNATIVE_CHARS = frozenset("[]/")


def format_unresolved_alternatives(
    left: str,
    right: str,
    *,
    left_illegible: bool = False,
    right_illegible: bool = False,
) -> str:
    """Format two exact readings. ``left`` is GPT and ``right`` is Grok.

    ``left_illegible`` / ``right_illegible`` must already have been decided
    from structured unreadable spans. This function does not inspect the
    words for uncertainty.
    """

    left = canonicalize_typography(left)
    right = canonicalize_typography(right)
    left_view = _display_side(left, left_illegible)
    right_view = _display_side(right, right_illegible)
    if "\n" in left or "\n" in right:
        return f"[A:\n{left_view}\n/\nB:\n{right_view}]"
    minimized = _minimize_line_alternatives(left_view, right_view)
    if minimized is None:
        return f"[{left_view} / {right_view}]"
    return minimized


def explicit_illegible_side(
    page: PageTranscription | None,
    region_ids: Sequence[str],
    text: str,
) -> bool:
    """Whether this whole side is explicitly marked illegible.

    The mark is an ``unreadable_spans`` ``text_marker`` of ``illegible`` or
    ``[illegible]`` on one of ``region_ids``. The side text must be empty or
    exactly that marker. A longer diplomatic string is never rewritten, and
    ``coverage.unresolved_text_present`` is not illegibility.
    """

    if page is None or not region_ids or text not in {"", *_ILLEGIBLE_MARKERS}:
        return False
    ids = set(region_ids)
    return any(
        span.region_id in ids and span.text_marker in _ILLEGIBLE_MARKERS
        for span in page.unreadable_spans
    )


def decision_selects_dispute(
    decision: ReconciledDecision | None,
    dispute: Dispute,
) -> bool:
    """Whether ``decision`` may replace this dispute with one exact reading.

    ``AUTOMATICALLY_SUPPORTED`` may select only the reading A3 recorded:
    the GPT side, the Grok side, or the exact third-reading string.
    ``UNRESOLVED``, a missing decision, and a supported record whose
    ``selected_reading`` is not that string do not select. A legacy record
    (``result_class is None``) still selects from its historical label.
    """

    if decision is None or decision.decision == "UNRESOLVED":
        return False
    if decision.result_class == "UNRESOLVED":
        return False
    if decision.result_class == "AUTOMATICALLY_SUPPORTED":
        selected = decision.selected_reading
        if decision.decision == "CANDIDATE_X":
            return selected == dispute.gpt_text
        if decision.decision == "CANDIDATE_Y":
            return selected == dispute.grok_text
        if decision.decision == "THIRD_READING":
            return selected is not None and selected == decision.third_reading
        return False
    if decision.result_class is not None:
        return False
    if decision.decision == "THIRD_READING":
        return decision.third_reading is not None
    return decision.decision in {"CANDIDATE_X", "CANDIDATE_Y"}


def selected_span_text(
    decision: ReconciledDecision | None,
    dispute: Dispute,
    left: str,
    right: str,
) -> str | None:
    """The span text a selecting decision may emit, or ``None``.

    A supported X, Y, or third reading replaces the aligned line only when
    the dispute text is that entire line on both sides. A fragment such as
    ``school`` does not stand in for the rest of the line. A full-line third
    reading emits that exact string. No other string is invented. ``None``
    means both line readings stay visible.
    """

    if not decision_selects_dispute(decision, dispute):
        return None
    assert decision is not None
    covers_line = dispute.gpt_text == left and dispute.grok_text == right
    if not covers_line:
        return None
    if decision.decision == "THIRD_READING":
        if decision.result_class == "AUTOMATICALLY_SUPPORTED":
            return decision.selected_reading
        return decision.third_reading
    if decision.decision == "CANDIDATE_X":
        return left
    if decision.decision == "CANDIDATE_Y":
        return right
    return None


def _partial_agreement_text(
    decision: ReconciledDecision | None,
    dispute: Dispute,
    left: str,
    right: str,
) -> str | None:
    """Render stored partial spans when this dispute is the whole line.

    The spans are the supported readings, which may differ from the first-pass
    pair. A dispute that covers only part of the line does not lend its spans
    to the rest. A span that cannot be shown safely yields ``None``, and the
    caller keeps both original sides.
    """

    if decision is None or not decision.partial_agreements:
        return None
    if dispute.gpt_text != left or dispute.grok_text != right:
        return None
    parts: list[str] = []
    for span in decision.partial_agreements:
        if span.role == "ADOPTED":
            parts.append(canonicalize_typography(span.gpt_text))
            continue
        alternative = _format_change(span.gpt_text, span.grok_text)
        if alternative is None:
            return None
        parts.append(alternative)
    return "".join(parts)


def render_aligned_span(
    left: str,
    right: str,
    disputes: Sequence[Dispute],
    decisions: Mapping[str, ReconciledDecision],
    *,
    left_illegible: bool = False,
    right_illegible: bool = False,
) -> str:
    """One aligned span: shared text once, or both sides, never a guessed winner.

    Several disputes on the same span contribute one view. Unresolved,
    unselected, failed, and conflicting decisions leave both source sides
    visible. Agreed selections collapse to the one exact selected span.
    A stored partial agreement shows the shared supported text once and
    keeps every remaining difference.
    """

    disputes = [
        dispute
        for dispute in disputes
        if typographic_equivalence(dispute.gpt_text, dispute.grok_text) is None
    ]
    if not disputes:
        equivalent = typographic_equivalence(left, right)
        if equivalent is not None:
            return equivalent.canonical_reading
        if words(left) == words(right):
            return canonicalize_typography(left)
        return format_unresolved_alternatives(
            left,
            right,
            left_illegible=left_illegible,
            right_illegible=right_illegible,
        )
    # Illegible display keeps its existing precedence over a selected reading.
    # An uncertain category does not: a supported decision uses the same
    # selection contract as every other dispute.
    if not left_illegible and not right_illegible:
        selected = _agreed_selected_text(left, right, disputes, decisions)
        if selected is not None:
            return canonicalize_typography(selected)
    uncertain = _uncertain_alignment_text(left, right, disputes)
    if uncertain is not None:
        return uncertain
    return _unresolved_span(
        left,
        right,
        disputes,
        decisions,
        left_illegible=left_illegible,
        right_illegible=right_illegible,
    )


def _agreed_selected_text(
    left: str,
    right: str,
    disputes: Sequence[Dispute],
    decisions: Mapping[str, ReconciledDecision],
) -> str | None:
    """The one reading every dispute on this span selects, or ``None``.

    ``None`` means at least one dispute has no applicable selection, or the
    selections disagree. The caller then keeps the unresolved display.
    """

    chosen: list[str] = []
    for dispute in disputes:
        decision = decisions.get(dispute.dispute_id)
        selected = selected_span_text(decision, dispute, left, right)
        if selected is None:
            selected = _partial_agreement_text(decision, dispute, left, right)
        if selected is None:
            return None
        chosen.append(selected)
    if len(set(chosen)) != 1:
        return None
    return chosen[0]


def content_is_unresolved(
    comparison: ComparisonFile | None,
    decisions: Sequence[ReconciledDecision] | None,
    challenge_closure: ChallengeClosureRecord | None = None,
) -> bool:
    """Structured unresolved content. Display markers are not consulted."""

    if challenge_closure is not None and challenge_closure.unresolved:
        return True
    if comparison is None:
        return False
    if comparison.unresolved_text_page_ids:
        return True
    by_id = {item.dispute_id: item for item in (decisions or [])}
    return any(
        dispute.substantive
        and not decision_selects_dispute(by_id.get(dispute.dispute_id), dispute)
        for dispute in comparison.disputes
    )


def recorded_alternative_readings(
    gpt: FirstPassOutput | None,
    grok: FirstPassOutput | None,
) -> list[RecordedAlternativeReading]:
    """Copy first-pass alternatives in provider and page order.

    The copy does not sort, drop, or choose a reading. Diplomatic text is
    left to the formatter, which does not read this list.
    """

    found: list[RecordedAlternativeReading] = []
    for provider, output in (("gpt", gpt), ("grok", grok)):
        if output is None:
            continue
        for page in output.pages:
            for item in page.alternative_readings:
                found.append(
                    RecordedAlternativeReading(
                        provider=provider,  # type: ignore[arg-type]
                        page_id=page.page_id,
                        region_id=item.region_id,
                        readings=list(item.readings),
                    )
                )
    return found


_UNCERTAIN_ALIGNMENT = frozenset(
    {
        DisputeCategory.UNALIGNED_TEXT,
        DisputeCategory.AMBIGUOUS_ASSOCIATION,
    }
)


def _uncertain_alignment_text(
    left: str, right: str, disputes: Sequence[Dispute]
) -> str | None:
    """Show an unmatched reading without claiming the other side omitted it.

    ``None`` means this span is not an uncertain association. A confirmed
    omission still uses the empty-side marker.
    """

    if not disputes or any(
        item.category not in _UNCERTAIN_ALIGNMENT for item in disputes
    ):
        return None
    label = (
        "unaligned"
        if any(item.category is DisputeCategory.UNALIGNED_TEXT for item in disputes)
        else "unassociated"
    )
    parts: list[str] = []
    if left.strip():
        parts.append(f"{label} gpt: {canonicalize_typography(left)}")
    if right.strip():
        parts.append(f"{label} grok: {canonicalize_typography(right)}")
    if not parts:
        parts.append(label)
    body = " | ".join(parts)
    if len(disputes) > 1:
        identities = ",".join(item.dispute_id for item in disputes)
        return f"[{identities}: {body}]"
    return f"[{body}]"


def _display_side(text: str, illegible: bool) -> str:
    if illegible:
        return ILLEGIBLE_DISPLAY
    if text == "":
        return MISSING_SIDE
    return text


def shared_supported_partitions(
    left: str, right: str
) -> list[tuple[str, str, str]] | None:
    """Safely aligned slices of two supported readings, or ``None``.

    ``None`` means the readings are not a single-line partition with a real
    shared word: a line break, a reordered word, an unclosed annotation, or
    only punctuation in common. The caller then keeps the whole dispute
    unresolved. An equal slice is the same text on both sides. A change
    keeps both exact hunks. Nothing here prefers a reading or invents text.
    """

    if "\n" in left or "\n" in right or left == "" or right == "":
        return None
    if left == right:
        return [("equal", left, left)] if _has_word(left) else None
    return _partition_line(left, right)


def _partition_line(left: str, right: str) -> list[tuple[str, str, str]] | None:
    """Equal and changed hunks that rebuild both strings, or ``None``."""

    if left == right or "\n" in left or "\n" in right:
        return None
    left_tokens = _tokenize_line(left)
    right_tokens = _tokenize_line(right)
    if left_tokens is None or right_tokens is None:
        return None
    spans = _changed_spans(left_tokens, right_tokens)
    if not any(kind == "equal" for kind, _, _ in spans):
        return None
    if not any(kind == "change" for kind, _, _ in spans):
        return None
    if _change_is_a_move(spans):
        return None
    spans = _coalesce_unanchored(spans)
    if not any(kind == "equal" and _has_word(text) for kind, text, _ in spans):
        return None
    rebuilt_left: list[str] = []
    rebuilt_right: list[str] = []
    for kind, left_hunk, right_hunk in spans:
        if kind == "change" and _format_change(left_hunk, right_hunk) is None:
            return None
        rebuilt_left.append(left_hunk)
        rebuilt_right.append(left_hunk if kind == "equal" else right_hunk)
    if "".join(rebuilt_left) != left or "".join(rebuilt_right) != right:
        return None
    return spans


def _minimize_line_alternatives(left: str, right: str) -> str | None:
    """Shared tokens once, or ``None`` when the full-line form is safer.

    ``None`` keeps the caller on ``[left / right]``. A minimized string
    still contains both readings and does not prefer either one.
    """

    spans = _partition_line(left, right)
    if spans is None:
        return None
    parts: list[str] = []
    for kind, left_hunk, right_hunk in spans:
        if kind == "equal":
            parts.append(left_hunk)
            continue
        alternative = _format_change(left_hunk, right_hunk)
        if alternative is None:
            return None
        parts.append(alternative)
    return "".join(parts)


def _tokenize_line(text: str) -> list[str] | None:
    """Whitespace runs, annotation atoms, and the remaining exact runs.

    ``None`` means an annotation marker was opened and never closed.
    """

    tokens: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        if _starts_annotation(text, index):
            end = _annotation_end(text, index)
            if end is None:
                return None
            tokens.append(text[index:end])
            index = end
            continue
        if text[index].isspace():
            next_index = index + 1
            while next_index < length and text[next_index].isspace():
                next_index += 1
            tokens.append(text[index:next_index])
            index = next_index
            continue
        next_index = index + 1
        while next_index < length and not text[next_index].isspace():
            if _starts_annotation(text, next_index):
                break
            next_index += 1
        tokens.append(text[index:next_index])
        index = next_index
    return tokens


def _starts_annotation(text: str, index: int) -> bool:
    """Any balanced ``[...]`` is one token, not only the English markers.

    French diplomatic marks such as ``[biffé : ...]`` and ``[illisible]``
    contain spaces. Treating only ``[deleted:`` and its siblings as atoms
    let those spaces split the mark and then forced the whole line into
    one alternative.
    """

    return index < len(text) and text[index] == "["


def _annotation_end(text: str, start: int) -> int | None:
    """Index after a balanced annotation, or ``None`` when it does not close."""

    depth = 0
    for index in range(start, len(text)):
        if text[index] == "[":
            depth += 1
        elif text[index] == "]":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def _changed_spans(
    left_tokens: list[str], right_tokens: list[str]
) -> list[tuple[str, str, str]]:
    """Equal runs and contiguous changes. A change stores both exact hunks."""

    matcher = SequenceMatcher(None, left_tokens, right_tokens, autojunk=False)
    spans: list[tuple[str, str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            text = "".join(left_tokens[i1:i2])
            spans.append(("equal", text, text))
            continue
        left_hunk = "".join(left_tokens[i1:i2])
        right_hunk = "".join(right_tokens[j1:j2])
        if spans and spans[-1][0] == "change":
            _, previous_left, previous_right = spans[-1]
            spans[-1] = (
                "change",
                previous_left + left_hunk,
                previous_right + right_hunk,
            )
        else:
            spans.append(("change", left_hunk, right_hunk))
    return spans


def _has_word(text: str) -> bool:
    return any(character.isalnum() for character in text)


def _local_substitution(left: str, right: str) -> bool:
    """A one-word edit or an insertion, not two unrelated names.

    ``cuisine`` and ``cinéma`` stay separate spans. ``Bey`` and ``-`` do
    not: a comma between them is not evidence they are the same word.
    """

    if left.strip() == "" or right.strip() == "":
        return True
    return (
        SequenceMatcher(None, left.casefold(), right.casefold(), autojunk=False).ratio()
        >= 0.45
    )


def _coalesce_unanchored(
    spans: list[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    """Join dissimilar substitutions that share only spaces or punctuation.

    The names in one line stay one alternative. A similar substitution on
    either side of a real word stays its own span.
    """

    merged: list[tuple[str, str, str]] = []
    index = 0
    while index < len(spans):
        kind, left, right = spans[index]
        bridge = (
            kind == "equal"
            and not _has_word(left)
            and left != ""
            and bool(merged)
            and merged[-1][0] == "change"
            and index + 1 < len(spans)
            and spans[index + 1][0] == "change"
        )
        if bridge and not _local_substitution(merged[-1][1], merged[-1][2]):
            _, next_left, next_right = spans[index + 1]
            if not _local_substitution(next_left, next_right):
                _, previous_left, previous_right = merged[-1]
                merged[-1] = (
                    "change",
                    previous_left + left + next_left,
                    previous_right + left + next_right,
                )
                index += 2
                continue
        merged.append((kind, left, right))
        index += 1
    return merged


def _alternative_hunk_unsafe(left: str, right: str) -> bool:
    """Brackets or a slash inside a span would make ``[A / B]`` ambiguous."""

    return any(char in _UNSAFE_ALTERNATIVE_CHARS for char in left + right)


def _format_change(left_hunk: str, right_hunk: str) -> str | None:
    """One differing span, or ``None`` when the whole line is safer.

    A slash inside either side would be another alternative boundary, so
    the caller keeps ``[line A / line B]``. Brackets are a diplomatic mark.
    Labeling the sides keeps that mark intact without using the brackets as
    the alternative syntax, and leaves the rest of the line outside.
    """

    left_hunk = canonicalize_typography(left_hunk)
    right_hunk = canonicalize_typography(right_hunk)
    left_view = _display_side(left_hunk, False)
    right_view = _display_side(right_hunk, False)
    if not _alternative_hunk_unsafe(left_hunk, right_hunk):
        return f"[{left_view} / {right_view}]"
    if "/" in left_hunk or "/" in right_hunk:
        return None
    if "\n" in left_hunk or "\n" in right_hunk:
        return None
    if "[A:" in left_hunk + right_hunk or " / B:" in left_hunk + right_hunk:
        return None
    return f"[A: {left_view} / B: {right_view}]"


def _change_is_a_move(spans: Sequence[tuple[str, str, str]]) -> bool:
    """An insertion and a deletion of the same words is not a local edit.

    Showing the shared word once would hide that the providers ordered it
    differently. The full line stays visible instead.
    """

    inserted = [
        right
        for kind, left, right in spans
        if kind == "change" and left == "" and right != ""
    ]
    deleted = [
        left
        for kind, left, right in spans
        if kind == "change" and right == "" and left != ""
    ]
    if not inserted or not deleted:
        return False
    if set(words(" ".join(inserted))) & set(words(" ".join(deleted))):
        return True
    inserted_text = "".join(inserted).strip()
    deleted_text = "".join(deleted).strip()
    return inserted_text != "" and inserted_text == deleted_text


def _unresolved_span(
    left: str,
    right: str,
    disputes: Sequence[Dispute],
    decisions: Mapping[str, ReconciledDecision],
    *,
    left_illegible: bool,
    right_illegible: bool,
) -> str:
    """Show the aligned source once, then disputes it does not already show.

    A dispute is already represented only when its exact readings are the
    aligned pair, a minimized change hunk of that pair, or one whole side
    of the aligned pair. The first such dispute is the represented
    occurrence. Another dispute with the same text is a separate occurrence
    and stays visible. A token merely occurring in the line is not enough.
    """

    alignment = (left, right)
    represented = _represented_pairs(left, right)
    claimed: set[tuple[str, str]] = set()
    extras: list[Dispute] = []
    show_alignment = left != right
    for dispute in disputes:
        pair = (dispute.gpt_text, dispute.grok_text)
        if pair == alignment or pair in _whole_side_pairs(left, right):
            show_alignment = show_alignment or pair == alignment
            continue
        if decision_selects_dispute(decisions.get(dispute.dispute_id), dispute):
            continue
        if pair in represented and pair not in claimed:
            claimed.add(pair)
            continue
        extras.append(dispute)
    parts: list[str] = []
    if left == right and left != "":
        parts.append(canonicalize_typography(left))
        show_alignment = False
    show_empty_alignment = not (left == "" and right == "" and extras)
    if (show_alignment or not parts) and show_empty_alignment:
        parts.append(
            format_unresolved_alternatives(
                left,
                right,
                left_illegible=left_illegible,
                right_illegible=right_illegible,
            )
        )
    parts.extend(_format_preserved_disputes(extras))
    return "\n".join(parts)


def _whole_side_pairs(left: str, right: str) -> set[tuple[str, str]]:
    """One-sided copies of an entire side already shown in the alternatives.

    An agreed line does not show an omission, so a note of that whole line
    is not included.
    """

    if left == right:
        return set()
    pairs: set[tuple[str, str]] = set()
    if left != "":
        pairs.add((left, ""))
    if right != "":
        pairs.add(("", right))
    return pairs


def _represented_pairs(left: str, right: str) -> set[tuple[str, str]]:
    """Exact reading pairs the aligned rendering already shows once.

    A one-sided copy of an entire side is included only when the two sides
    differ, because that side is already inside the line's alternatives.
    A token inside an agreed line is not such a pair. A change hunk is
    claimed by the first dispute only; a later dispute with the same hunk
    is a separate occurrence.
    """

    pairs = {(left, right)}
    pairs.update(_whole_side_pairs(left, right))
    partitions = _partition_line(left, right)
    if partitions is None:
        return pairs
    for kind, left_hunk, right_hunk in partitions:
        if kind == "change":
            pairs.add((left_hunk, right_hunk))
    return pairs


def _format_preserved_disputes(disputes: Sequence[Dispute]) -> list[str]:
    """Render disputes the line did not already represent.

    Identical canonical bodies keep their dispute ids. A single body uses
    the existing alternative syntax.
    """

    bodies = [
        format_unresolved_alternatives(dispute.gpt_text, dispute.grok_text)
        for dispute in disputes
    ]
    counts: dict[str, int] = {}
    for body in bodies:
        counts[body] = counts.get(body, 0) + 1
    rendered: list[str] = []
    for dispute, body in zip(disputes, bodies, strict=True):
        if counts[body] == 1:
            rendered.append(body)
            continue
        rendered.append(f"[{dispute.dispute_id}: {body}]")
    return rendered


def complete_alternative_readings(
    dispute: Dispute,
    decision: ReconciledDecision | None = None,
) -> dict[str, str | None]:
    """Every reading a later human review must be able to inspect.

    A partial-agreement preview is not this set. The dispute stores the
    original provider readings. A reconciliation record stores the
    candidates and any third readings beside that preview.
    """

    return {
        "gpt_text": dispute.gpt_text,
        "grok_text": dispute.grok_text,
        "candidate_x_text": None if decision is None else decision.candidate_x_text,
        "candidate_y_text": None if decision is None else decision.candidate_y_text,
        "gpt_third_reading": None if decision is None else decision.gpt_third_reading,
        "grok_third_reading": None if decision is None else decision.grok_third_reading,
        "selected_reading": None if decision is None else decision.selected_reading,
    }


def format_unlocated_unresolved(dispute: Dispute) -> str:
    """One unresolved dispute whose aligned line is not known.

    The marker is display-only. It does not choose a reading and it does
    not insert the text into a line. The dispute id keeps two disputes
    with the same token distinguishable. Renderer markup is added after
    the readings are canonicalized.
    """

    body = format_unresolved_alternatives(dispute.gpt_text, dispute.grok_text)
    return f"[unlocated {dispute.dispute_id}: {body}]"
