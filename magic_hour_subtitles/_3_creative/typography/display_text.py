"""Display-only cleanup for word-token spacing.

The formatter deliberately returns one display token per input token so word
timings and caption coverage remain untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


_NO_SPACE_BEFORE = re.compile(r"^(?:[,.;:!?%\]\)}]|['’](?:s|re|ve|ll|d|m|t)\b)", re.IGNORECASE)
_OPENING_END = re.compile(r"[(\[{]$")


@dataclass(frozen=True)
class DisplayToken:
    text: str
    space_before: bool


def format_display_tokens(
    tokens: list[str],
    *,
    uppercase: bool = False,
) -> list[DisplayToken]:
    """Normalize token whitespace while preserving the token count."""
    formatted: list[DisplayToken] = []
    previous_text = ""
    for index, raw in enumerate(tokens):
        text = _clean_token_text(raw)
        if uppercase:
            text = text.upper()
        space_before = index > 0
        if _NO_SPACE_BEFORE.search(text) and formatted:
            previous_index = _last_nonempty_index(formatted)
            previous = formatted[previous_index]
            formatted[previous_index] = DisplayToken(
                text=previous.text + text,
                space_before=previous.space_before,
            )
            formatted.append(DisplayToken(text="", space_before=False))
        elif _OPENING_END.search(previous_text) and formatted:
            previous = formatted[-1]
            formatted[-1] = DisplayToken(text="", space_before=previous.space_before)
            formatted.append(DisplayToken(
                text=previous.text + text,
                space_before=previous.space_before,
            ))
        elif (
            previous_text == ","
            and text[:1].isdigit()
            and _last_nonempty_text(formatted).rstrip(",").isdigit()
        ):
            previous_index = _last_nonempty_index(formatted)
            previous = formatted[previous_index]
            formatted[previous_index] = DisplayToken(
                text=previous.text + text,
                space_before=previous.space_before,
            )
            formatted.append(DisplayToken(text="", space_before=False))
        else:
            formatted.append(DisplayToken(text=text, space_before=space_before))
        previous_text = text
    return formatted


def smart_punctuation(text: str) -> str:
    """Typographic punctuation for display: ... -> ellipsis, -- -> em dash,
    ' -> right single quote (apostrophe), " -> curly double quotes."""
    text = text.replace("...", "…").replace("--", "—")
    result = []
    for index, char in enumerate(text):
        if char == '"':
            following = text[index + 1:index + 2]
            result.append("“" if following.isalnum() else "”")
        else:
            result.append("’" if char == "'" else char)
    return "".join(result)


def lowercase_display_text(text: str) -> str:
    """Lowercase display support while retaining the pronoun I and contractions."""
    text = text.lower()
    return re.sub(r"^i(?=$|[.,;:!?…]|['’](?:m|ve|ll|d)\b)", "I", text)


def keeps_proper_case(text: str, sentence_start: bool) -> bool:
    """Whether a word keeps its spelling inside lowercase display support.

    Brands, acronyms and product codes ("ASUS", "RTX", "386H", "iPhone") always
    do; a capitalized word does mid-sentence ("Intel", "Zephyrus"), where the
    transcript's capital marks a proper noun rather than a sentence start.
    """
    letters = [c for c in text if c.isalpha()]
    if not any(c.isupper() for c in letters):
        return False
    if any(c.isupper() for c in letters[1:]) or any(c.isdigit() for c in text):
        return True
    return not sentence_start


_SENTENCE_END = re.compile(r"[.!?…][\"”’')\]]*$")


def sentence_start_flags(texts: list[str]) -> list[bool]:
    """Per word of a transcript in order: does it open a sentence?"""
    return [i == 0 or bool(_SENTENCE_END.search(texts[i - 1])) for i in range(len(texts))]


_TRAILING_PUNCTUATION = re.compile(r"(?:\.\.\.|[.,;:…])+(?=[\"“”'‘’]*$)")


def remove_trailing_punctuation(text: str) -> str:
    """Drop trailing ``. , ; : …`` (tscaps remove_punctuation), reaching past
    closing quotes; inner symbols (``15:30``, ``google.com``), ``!``/``?`` and
    contraction apostrophes stay."""
    return _TRAILING_PUNCTUATION.sub("", text, count=1)


def title_case_display_text(text: str) -> str:
    """Capitalize the first letter and keep the rest; a word with an inner
    capital ("iPhone", "ASUS") stays as spoken."""
    letters = [c for c in text if c.isalpha()]
    if any(c.isupper() for c in letters[1:]):
        return text
    for i, char in enumerate(text):
        if char.isalpha():
            return text[:i] + char.upper() + text[i + 1:]
    return text


def _clean_token_text(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"\s+([,.;:!?%])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    return text


def _last_nonempty_index(tokens: list[DisplayToken]) -> int:
    for index in range(len(tokens) - 1, -1, -1):
        if tokens[index].text:
            return index
    return max(0, len(tokens) - 1)


def _last_nonempty_text(tokens: list[DisplayToken]) -> str:
    return tokens[_last_nonempty_index(tokens)].text if tokens else ""


def format_display_text(tokens: list[str], *, uppercase: bool = False) -> str:
    """Return cleaned display text without changing the source tokens."""
    parts: list[str] = []
    for token in format_display_tokens(tokens, uppercase=uppercase):
        if token.space_before and parts:
            parts.append(" ")
        parts.append(token.text)
    return "".join(parts)
