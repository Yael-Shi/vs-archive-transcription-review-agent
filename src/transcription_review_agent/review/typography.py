"""Deterministic typographic punctuation normalization.

One explicit mapping. It is the only punctuation equivalence used by
comparison and by proposed-transcription rendering.

The mapping substitutes characters. It does not rewrite stored provider
files, comparison records, reconciliation records, or hashes. Callers
keep the raw reading and use the returned string as a comparison or
display copy.

Offsets elsewhere in this project are Python code-point indexes (``len``
and slicing), including partial-agreement bounds. They are not UTF-8 byte
offsets. Every mapped character becomes exactly one canonical character,
so a code-point index identifies the same position before and after
substitution. Dispute and alignment identifiers hash the raw UTF-8 text
and are not derived from the canonical copy.

Later human-review and closure phases should call
``typographic_equivalence`` before treating a stored ``UNRESOLVED``
dispute as required human work. A returned value means the readings are
the same canonical string. The stored reconciliation class stays as it
was. ``describe_unresolved`` and challenge closure are intentionally
unchanged here: they still report the historical classification.
"""

from __future__ import annotations

from dataclasses import dataclass

CANONICAL_DOUBLE_QUOTE = "\u0022"
CANONICAL_APOSTROPHE = "\u0027"
CANONICAL_HYPHEN = "\u002d"

# Explicitly approved double-quotation variants. Guillemets, primes, and
# ornamental quotation marks are not included.
_DOUBLE_QUOTES: dict[str, str] = {
    "\u0022": CANONICAL_DOUBLE_QUOTE,  # QUOTATION MARK
    "\u05f4": CANONICAL_DOUBLE_QUOTE,  # HEBREW PUNCTUATION GERSHAYIM
    "\u201c": CANONICAL_DOUBLE_QUOTE,  # LEFT DOUBLE QUOTATION MARK
    "\u201d": CANONICAL_DOUBLE_QUOTE,  # RIGHT DOUBLE QUOTATION MARK
    "\u201e": CANONICAL_DOUBLE_QUOTE,  # DOUBLE LOW-9 QUOTATION MARK
    "\u201f": CANONICAL_DOUBLE_QUOTE,  # DOUBLE HIGH-REVERSED-9 QUOTATION MARK
    "\uff02": CANONICAL_DOUBLE_QUOTE,  # FULLWIDTH QUOTATION MARK
}

# Explicitly approved apostrophe and single-quotation variants.
# U+02BC MODIFIER LETTER APOSTROPHE is a letter-like symbol and is excluded.
_APOSTROPHES: dict[str, str] = {
    "\u0027": CANONICAL_APOSTROPHE,  # APOSTROPHE
    "\u05f3": CANONICAL_APOSTROPHE,  # HEBREW PUNCTUATION GERESH
    "\u2018": CANONICAL_APOSTROPHE,  # LEFT SINGLE QUOTATION MARK
    "\u2019": CANONICAL_APOSTROPHE,  # RIGHT SINGLE QUOTATION MARK
    "\u201a": CANONICAL_APOSTROPHE,  # SINGLE LOW-9 QUOTATION MARK
    "\u201b": CANONICAL_APOSTROPHE,  # SINGLE HIGH-REVERSED-9 QUOTATION MARK
    "\uff07": CANONICAL_APOSTROPHE,  # FULLWIDTH APOSTROPHE
}

# Approved hyphen and dash separators, plus other Unicode hyphen/dash
# characters that are the same class of horizontal punctuation. Each source
# character becomes one U+002D, including dashes whose glyph is longer.
# Excluded on purpose: soft hyphens (U+00AD, U+1806), hyphen with diaeresis
# (U+2E1A), wave and wavy dashes (U+301C, U+3030), hyphen bullet (U+2043),
# underscores, overlines, box drawings, and strike-through marks.
_HYPHENS: dict[str, str] = {
    "\u002d": CANONICAL_HYPHEN,  # HYPHEN-MINUS
    "\u05be": CANONICAL_HYPHEN,  # HEBREW PUNCTUATION MAQAF
    "\u2010": CANONICAL_HYPHEN,  # HYPHEN
    "\u2011": CANONICAL_HYPHEN,  # NON-BREAKING HYPHEN
    "\u2012": CANONICAL_HYPHEN,  # FIGURE DASH
    "\u2013": CANONICAL_HYPHEN,  # EN DASH
    "\u2014": CANONICAL_HYPHEN,  # EM DASH
    "\u2015": CANONICAL_HYPHEN,  # HORIZONTAL BAR
    "\u2212": CANONICAL_HYPHEN,  # MINUS SIGN
    "\u2e3a": CANONICAL_HYPHEN,  # TWO-EM DASH
    "\u2e3b": CANONICAL_HYPHEN,  # THREE-EM DASH
    "\ufe58": CANONICAL_HYPHEN,  # SMALL EM DASH
    "\ufe63": CANONICAL_HYPHEN,  # SMALL HYPHEN-MINUS
    "\uff0d": CANONICAL_HYPHEN,  # FULLWIDTH HYPHEN-MINUS
    # Extensions of the same hyphen/dash class. Documented in the report.
    "\u058a": CANONICAL_HYPHEN,  # ARMENIAN HYPHEN
    "\u1400": CANONICAL_HYPHEN,  # CANADIAN SYLLABICS HYPHEN
    "\u2e17": CANONICAL_HYPHEN,  # DOUBLE OBLIQUE HYPHEN
    "\u2e40": CANONICAL_HYPHEN,  # DOUBLE HYPHEN
    "\u2e5d": CANONICAL_HYPHEN,  # OBLIQUE HYPHEN
    "\u30a0": CANONICAL_HYPHEN,  # KATAKANA-HIRAGANA DOUBLE HYPHEN
    "\ufe31": CANONICAL_HYPHEN,  # PRESENTATION FORM FOR VERTICAL EM DASH
    "\ufe32": CANONICAL_HYPHEN,  # PRESENTATION FORM FOR VERTICAL EN DASH
    "\U00010ead": CANONICAL_HYPHEN,  # YEZIDI HYPHENATION MARK
}

CANONICAL_PUNCTUATION: dict[str, str] = {
    **_DOUBLE_QUOTES,
    **_APOSTROPHES,
    **_HYPHENS,
}

TECHNICAL_EQUIVALENCE = "TECHNICAL_EQUIVALENCE"
DISTINCT_READINGS = "DISTINCT_READINGS"


@dataclass(frozen=True, slots=True)
class TypographicEquivalence:
    """Derived view of two readings. Not a stored reconciliation class.

    ``canonical_reading`` is the approved display form. ``gpt_reading`` and
    ``grok_reading`` are the original strings, unchanged.
    """

    canonical_reading: str
    gpt_reading: str
    grok_reading: str


def canonicalize_typography(text: str) -> str:
    """Replace approved punctuation variants. The input object is not mutated.

    The result has the same length as ``text``. Whitespace, line breaks,
    case, accents, and unmapped characters are copied unchanged. Applying
    the function again returns the same string.
    """

    if not text:
        return text
    return "".join(
        CANONICAL_PUNCTUATION.get(character, character) for character in text
    )


def typographic_equivalence(left: str, right: str) -> TypographicEquivalence | None:
    """The canonical reading when ``left`` and ``right`` differ only by mapping.

    ``left`` is the GPT reading and ``right`` the Grok reading when the
    strings come from a dispute. ``None`` means at least one character
    difference is outside the mapping, including a missing mark, a repeated
    mark, or a different word. Callers must not replace dispute identity
    with the canonical string.
    """

    canonical_left = canonicalize_typography(left)
    canonical_right = canonicalize_typography(right)
    if canonical_left != canonical_right:
        return None
    return TypographicEquivalence(
        canonical_reading=canonical_left,
        gpt_reading=left,
        grok_reading=right,
    )


def effective_reading_treatment(left: str, right: str) -> str:
    """``TECHNICAL_EQUIVALENCE`` or ``DISTINCT_READINGS``.

    This does not read or write a reconciliation record. A historical
    ``UNRESOLVED`` decision can still have treatment
    ``TECHNICAL_EQUIVALENCE``.
    """

    if typographic_equivalence(left, right) is None:
        return DISTINCT_READINGS
    return TECHNICAL_EQUIVALENCE
