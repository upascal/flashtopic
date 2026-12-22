"""flashtopic — fast GPU topic modeling + debiased prevalence scoring.

Pipeline: ingest → sentence parse → NER → flash k-means sweep → distinctive-term
labels → contrastive LLM labeling → debiased prevalence estimation.

Layout: one subpackage per multi-module stage — ``corpus`` (ingest, sentences, NER,
aliases, distinctiveness), ``cluster`` (k-means backends, sweep, levels, exemplars,
merge), ``label`` (terms, LLM labels, hierarchy), ``store``, ``prevalence``. Shared
pieces (``config``, ``schema``, ``protocols``, ``llm``, ``embed``) and the entry points
(``pipeline``, ``cli``) stay at the top.

Public API is re-exported here as the stages land; ``Workspace`` is the config object
every stage takes.
"""

from __future__ import annotations

__version__ = "0.10.0"

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flashtopic.config import Workspace
    from flashtopic.schema import Doc
    from flashtopic.corpus import (
        load_docs,
        to_docs,
        SentenceRecord,
        UniqueIndex,
        build_sentence_corpus,
        build_unique_index,
    )
    from flashtopic.label import distinctive_terms, label_levels
    from flashtopic.embed import get_encoder, embed_corpus, embed_texts, sniff_backend
    from flashtopic.cluster import spherical_kmeans, sweep_k, detect_backend, available_backends
    from flashtopic.cluster import coverage_exemplars
    from flashtopic.cluster import cluster_levels, LevelsResult, LevelsConfig
    from flashtopic.cluster import level_stability, StabilityReport, prune_small_clusters
    from flashtopic.pipeline import cluster_corpus, ClusterResult, run_pipeline, PipelineResult
    from flashtopic.protocols import Clusterer, Embedder, Encoder, Labeler, SphericalKMeans, TermScorer
    from flashtopic.store import Chunk, FileStore, Row, VectorStore
    from flashtopic.llm import configure_llm

# Public names load on first use (PEP 562), so `import flashtopic` and the CLI stay fast:
# numpy, pandas and the LLM client load only when something needs them.
_LAZY = {
    'Workspace': 'flashtopic.config',
    'Doc': 'flashtopic.schema',
    'load_docs': 'flashtopic.corpus',
    'to_docs': 'flashtopic.corpus',
    'SentenceRecord': 'flashtopic.corpus',
    'UniqueIndex': 'flashtopic.corpus',
    'build_sentence_corpus': 'flashtopic.corpus',
    'build_unique_index': 'flashtopic.corpus',
    'distinctive_terms': 'flashtopic.label',
    'label_levels': 'flashtopic.label',
    'get_encoder': 'flashtopic.embed',
    'embed_corpus': 'flashtopic.embed',
    'embed_texts': 'flashtopic.embed',
    'sniff_backend': 'flashtopic.embed',
    'spherical_kmeans': 'flashtopic.cluster',
    'sweep_k': 'flashtopic.cluster',
    'detect_backend': 'flashtopic.cluster',
    'available_backends': 'flashtopic.cluster',
    'coverage_exemplars': 'flashtopic.cluster',
    'cluster_levels': 'flashtopic.cluster',
    'LevelsResult': 'flashtopic.cluster',
    'LevelsConfig': 'flashtopic.cluster',
    'level_stability': 'flashtopic.cluster',
    'StabilityReport': 'flashtopic.cluster',
    'prune_small_clusters': 'flashtopic.cluster',
    'cluster_corpus': 'flashtopic.pipeline',
    'ClusterResult': 'flashtopic.pipeline',
    'run_pipeline': 'flashtopic.pipeline',
    'PipelineResult': 'flashtopic.pipeline',
    'Clusterer': 'flashtopic.protocols',
    'Embedder': 'flashtopic.protocols',
    'Encoder': 'flashtopic.protocols',
    'Labeler': 'flashtopic.protocols',
    'SphericalKMeans': 'flashtopic.protocols',
    'TermScorer': 'flashtopic.protocols',
    'Chunk': 'flashtopic.store',
    'FileStore': 'flashtopic.store',
    'Row': 'flashtopic.store',
    'VectorStore': 'flashtopic.store',
    'configure_llm': 'flashtopic.llm',
    'DuckDBStore': 'flashtopic.store',
}

__all__ = [
    "Workspace",
    "Doc",
    "load_docs",
    "to_docs",
    "SentenceRecord",
    "UniqueIndex",
    "build_sentence_corpus",
    "build_unique_index",
    "distinctive_terms",
    "coverage_exemplars",
    "get_encoder",
    "sniff_backend",
    "embed_corpus",
    "embed_texts",
    "spherical_kmeans",
    "sweep_k",
    "detect_backend",
    "available_backends",
    "cluster_levels",
    "LevelsResult",
    "LevelsConfig",
    "level_stability",
    "StabilityReport",
    "prune_small_clusters",
    "cluster_corpus",
    "ClusterResult",
    "run_pipeline",
    "PipelineResult",
    "label_levels",
    "Clusterer",
    "Embedder",
    "Encoder",
    "Labeler",
    "SphericalKMeans",
    "TermScorer",
    "VectorStore",
    "Chunk",
    "Row",
    "FileStore",
    "DuckDBStore",
    "configure_llm",
    "__version__",
]


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module, _, attr = target.partition(":")
    value = getattr(importlib.import_module(module), attr or name)
    globals()[name] = value  # later lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
