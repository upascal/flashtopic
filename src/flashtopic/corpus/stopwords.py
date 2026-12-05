"""Structural English stopwords shared by term scoring and lexical distinctiveness.

Domain words come from the caller (``Workspace.domain_stopwords``), not from here.
"""

from __future__ import annotations

STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for", "with",
    "as", "by", "at", "from", "that", "this", "these", "those", "it", "its",
    "was", "were", "is", "are", "be", "been", "being", "had", "has", "have",
    "their", "they", "them", "his", "her", "he", "she", "which", "who", "whom",
    "also", "would", "could", "should", "while", "during", "such", "into",
    "not", "no", "than", "then", "there", "here", "more", "most", "some", "other",
})
