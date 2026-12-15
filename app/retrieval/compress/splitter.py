"""Split chunk text into sentence-sized pieces that can be scored one by one."""
import re   # regular expressions to find sentence boundaries

# A sentence ends at '.', '!' or '?' followed by whitespace. The lookbehind keeps the
# punctuation with its sentence. "2.5" is not split because no whitespace follows the dot.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# Leading markdown and list markers removed from each line: headings '#', bullets '-', '*', '•'.
_LEADING_MARKERS = "#-*• \t"


def split_sentences(text: str) -> list[str]:
    """Return the non-empty sentences of `text`, in their original order.

    Line breaks count as boundaries, so each bullet or heading becomes its own piece
    even when it doesn't end with punctuation.
    """
    sentences: list[str] = []
    for line in text.splitlines():                            # every line is a boundary
        cleaned = line.strip().lstrip(_LEADING_MARKERS).strip()   # remove markers and spaces
        if not cleaned:                                       # skip blank and marker-only lines
            continue
        for piece in _SENTENCE_END.split(cleaned):            # split inside the line at sentence ends
            piece = piece.strip()
            if piece:
                sentences.append(piece)
    return sentences