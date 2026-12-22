"""The document-length cap the judge and the classifier share, and how a cut is reported.

A document longer than the cap is cut before it is sent. That is never silent: each result
carries ``truncated``, and every batch driver emits one :class:`DocumentTruncated` warning
naming how many documents were cut and by how much. Raise the cap (``doc_char_cap=``) or
filter with ``warnings.simplefilter("error", DocumentTruncated)`` to refuse cuts outright.
"""

from __future__ import annotations

import warnings

DOC_CHAR_CAP = 16000  # the default: about 2,500 English words


class DocumentTruncated(UserWarning):
    """A document was longer than the cap and only its start was sent."""


def clip(text: str, cap: int = DOC_CHAR_CAP) -> tuple[str, bool]:
    """``text[:cap]`` and whether anything was cut."""
    return text[:cap], len(text) > cap


def shown_key(text: str, cap: int) -> str:
    """Cache-key suffix for a cap other than the default: ``""`` whenever the text shown is
    the same as under the default cap, so documents that fit keep their cache entries."""
    shown, default = min(len(text), cap), min(len(text), DOC_CHAR_CAP)
    return "" if shown == default else f"|shown={shown}"


def warn_truncated(lengths: list[int], cap: int, where: str) -> None:
    """One warning for a batch: how many documents were over ``cap``, and the longest."""
    over = [n for n in lengths if n > cap]
    if over:
        warnings.warn(
            f"{where}: {len(over)} of {len(lengths)} documents are longer than doc_char_cap="
            f"{cap} characters and were cut (longest {max(over)}); pass a larger doc_char_cap "
            "to send them whole.", DocumentTruncated, stacklevel=3)
