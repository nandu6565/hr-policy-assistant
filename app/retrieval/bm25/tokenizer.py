"""Turn text into search tokens for BM25 (lowercase words/numbers, no stopwords)."""
import re   # regular expressions: extract runs of letters and digits

# One token = a run of lowercase letters or digits.
# "AC 2-tier"            -> ["ac", "2", "tier"]
# "security@nimbus.com"  -> ["security", "nimbus", "com"]
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

# Very common English words that carry no search meaning.
# Removing them stops "how do I ..." from matching every chunk.
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "has", "have", "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or",
    "our", "so", "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "to", "was", "we", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "you", "your",
})


def tokenize(text: str) -> list[str]:
    """Lowercase, split into letter/digit runs, drop stopwords and 1-letter tokens.

    Single digits are kept ("2" in "AC 2-tier" matters); single letters are dropped
    (fragments like the "t" in "couldn't").
    """
    tokens = _TOKEN_PATTERN.findall(text.lower())
    return [
        token for token in tokens
        if token not in STOPWORDS and (len(token) > 1 or token.isdigit())
    ]