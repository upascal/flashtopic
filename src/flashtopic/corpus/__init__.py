"""Corpus preparation: documents → sentence records + per-sentence signals.

* :mod:`~flashtopic.corpus.ingest` — JSONL loading into ``Doc`` records.
* :mod:`~flashtopic.corpus.chunking` — Markdown-aware section/sentence splitting.
* :mod:`~flashtopic.corpus.sentences` — the sentence corpus and its unique index.
* :mod:`~flashtopic.corpus.ner`, :mod:`~flashtopic.corpus.aliases`,
  :mod:`~flashtopic.corpus.distinct` — optional per-sentence signals, computed once.
* :mod:`~flashtopic.corpus.stopwords` — structural English stopwords.

The optional-signal modules are not imported here, so spaCy stays lazy.
"""

from __future__ import annotations

from flashtopic.corpus.ingest import load_docs, stream_jsonl, to_docs
from flashtopic.corpus.sentences import (
    SentenceRecord,
    UniqueIndex,
    build_sentence_corpus,
    build_unique_index,
    classify_sentence,
    is_table_row,
    strip_markup,
    table_row_text,
)

__all__ = [
    "load_docs",
    "stream_jsonl",
    "to_docs",
    "SentenceRecord",
    "UniqueIndex",
    "build_sentence_corpus",
    "build_unique_index",
    "classify_sentence",
    "is_table_row",
    "strip_markup",
    "table_row_text",
]
