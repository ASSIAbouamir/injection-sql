"""Payload normalisation, shared by training and inference.

The vectorizer calls :func:`normalize_payload` itself, so a saved pipeline applies
exactly the same cleaning to raw user input as it did to the training data.
"""

import re
from urllib.parse import unquote

_NON_PRINTABLE = re.compile(r"[^\x20-\x7E]")
_SPACES = re.compile(r"\s+")


def normalize_payload(text: object) -> str:
    """Decode URL escapes, drop non-printable characters, collapse spaces, lowercase.

    Quotes, comment markers (``--``, ``#``, ``/* */``) and repeated punctuation are
    kept on purpose: they are among the strongest signs of an injection.
    """
    if not isinstance(text, str):
        return ""
    decoded = unquote(text, errors="ignore")
    printable = _NON_PRINTABLE.sub(" ", decoded)
    return _SPACES.sub(" ", printable).strip().lower()
