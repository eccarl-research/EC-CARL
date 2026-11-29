import re
import unicodedata


_WHITESPACE_RE = re.compile(r"\s+")


def normalize_wikipedia_title(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Wikipedia title must be a string")
    normalized = unicodedata.normalize("NFKC", value).replace("_", " ")
    return _WHITESPACE_RE.sub(" ", normalized).strip().casefold()
