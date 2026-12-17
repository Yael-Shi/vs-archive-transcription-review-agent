"""Consistency between a diplomatic transcription and its structured lines.

Comparison and assembly read the structured lines. The diplomatic string is
the other copy of the same transcription. This module is the only check
that those two copies agree. Desktop intake, controller acceptance, Codex
image intake, and comparison all call it.

The consistency check is exact after approved typographic canonicalization
and whitespace normalization. It keeps case, digits, meaningful punctuation,
and editorial markers. It does not reconstruct a missing line or choose
which copy to trust. A duplicate region id, region order, or line id is
invalid because later occurrence identity depends on those labels.

``content_words`` is a separate search key for uncertain association. It is
not the consistency check.
"""

from __future__ import annotations

import re

from transcription_review_agent.review.errors import ReviewError
from transcription_review_agent.review.models import FirstPassOutput, PageTranscription
from transcription_review_agent.review.typography import canonicalize_typography

_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"\w+", flags=re.UNICODE)


class RepresentationConsistencyError(ReviewError):
    """The diplomatic transcription and the structured lines disagree."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def require_consistent_representation(output: FirstPassOutput) -> None:
    """Reject a provider file whose pages break the representation contract.

    The model is not modified. Historical files can still be parsed; callers
    that accept or compare a file use this function before treating it as
    complete.
    """

    problems: list[str] = []
    for page in output.pages:
        problems.extend(representation_problems(page))
    if problems:
        raise RepresentationConsistencyError(problems)


def representation_problems(page: PageTranscription) -> list[str]:
    """Human-readable contract failures for one page. Empty means consistent."""

    problems = _identity_problems(page)
    diplomatic = normalized_representation(page.diplomatic_transcription)
    structured = normalized_representation(structured_transcription(page))
    if diplomatic == structured:
        return problems
    problems.append(
        f"{page.page_id} diplomatic transcription and structured lines differ "
        f"after typographic canonicalization: {diplomatic!r} versus {structured!r}"
    )
    return problems


def normalized_representation(text: str) -> str:
    """Canonical punctuation with whitespace collapsed to single spaces.

    Line breaks and repeated spaces are segmentation. Case and every other
    character remain. The result is a comparison key, not a stored reading.
    """

    return _WHITESPACE.sub(" ", canonicalize_typography(text)).strip()


def structured_transcription(page: PageTranscription) -> str:
    """Line text in region order. Empty regions contribute no line."""

    ordered = sorted(page.regions, key=lambda region: (region.order, region.region_id))
    return "\n".join(line.text for region in ordered for line in region.lines)


def content_words(text: str) -> list[str]:
    """Casefolded word tokens for association search.

    This drops punctuation so a later occurrence of the same words can be
    noticed. It is not evidence that two representations are the same text.
    """

    canonical = canonicalize_typography(text)
    return [token.casefold() for token in _WORD.findall(canonical)]


def phrase_occurs(phrase: str, page: PageTranscription) -> bool:
    """Whether ``phrase``'s words occur contiguously in either representation.

    An empty phrase does not occur. This is not a fuzzy match and it is not
    a representation-consistency result.
    """

    needles = content_words(phrase)
    if not needles:
        return False
    haystacks = (
        content_words(page.diplomatic_transcription),
        content_words(structured_transcription(page)),
    )
    width = len(needles)
    for hay in haystacks:
        if any(
            hay[index : index + width] == needles
            for index in range(len(hay) - width + 1)
        ):
            return True
    return False


def _identity_problems(page: PageTranscription) -> list[str]:
    problems: list[str] = []
    region_ids = [region.region_id for region in page.regions]
    duplicate_regions = _duplicates(region_ids)
    if duplicate_regions:
        problems.append(
            f"{page.page_id} has duplicate region_id values: "
            + ", ".join(duplicate_regions)
        )
    orders = [str(region.order) for region in page.regions]
    duplicate_orders = _duplicates(orders)
    if duplicate_orders:
        problems.append(
            f"{page.page_id} has duplicate region order values: "
            + ", ".join(duplicate_orders)
        )
    line_ids = [line.line_id for region in page.regions for line in region.lines]
    duplicate_lines = _duplicates(line_ids)
    if duplicate_lines:
        problems.append(
            f"{page.page_id} has duplicate line_id values: "
            + ", ".join(duplicate_lines)
        )
    return problems


def _duplicates(values: list[str]) -> list[str]:
    return sorted({item for item in values if values.count(item) > 1})
