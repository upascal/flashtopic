"""Cluster labeling: model-free distinctive terms, then LLM atom + contrastive labels.

* :mod:`~flashtopic.label.terms` — distinctive-term scoring (no model).
* :mod:`~flashtopic.label.llm_labels` — per-cluster (atom) and contrastive LLM labeling.
* :mod:`~flashtopic.label.hierarchy` — drives contrastive labeling up a cluster ladder.
"""

from __future__ import annotations

from flashtopic.label.terms import TermScorer, distinctive_terms
from flashtopic.label.llm_labels import (
    ATOM_PROMPT_VERSION,
    CONTRASTIVE_PROMPT_VERSION,
    AtomEvidence,
    AtomLabel,
    ChildEvidence,
    ContrastiveChild,
    ContrastiveGroup,
    batch_by_similarity,
    evidence_hash,
    label_atom,
    label_atoms_all,
    label_group,
    label_level_all,
)
from flashtopic.label.hierarchy import label_levels

__all__ = [
    "TermScorer",
    "distinctive_terms",
    "ATOM_PROMPT_VERSION",
    "CONTRASTIVE_PROMPT_VERSION",
    "AtomEvidence",
    "AtomLabel",
    "ChildEvidence",
    "ContrastiveChild",
    "ContrastiveGroup",
    "batch_by_similarity",
    "evidence_hash",
    "label_atom",
    "label_atoms_all",
    "label_group",
    "label_level_all",
    "label_levels",
]
