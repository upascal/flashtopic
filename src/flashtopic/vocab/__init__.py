"""Keyword vocabularies: from an LLM entity sweep to regex tables, shares and debiased prevalence.

Pipeline (each step a pure function over ``{doc_id: text}`` and ``{doc_id: group}``):

1. :func:`run_sweep` / :func:`sweep_docs` — LLM lists every surface spelling of names, groups
   and key terms per document (categories from ``Workspace.entity_categories``), cached by
   prompt hash → :func:`compile_mentions` / :func:`compile_vocab`.
2. :func:`ngram_table` (+ :func:`sweep_match`, :func:`distinctive_by_group`) — frequent and
   distinctive n-grams, with their spread across a grouping column; :func:`run_tag` has an
   LLM mark which are worth a keyword.
3. :func:`merge_spellings` → :func:`draft_vocabulary` — merged names and a drafted regex per
   name; :func:`draft_phrase_labels` adds figures, framing moves and terms from the tagged
   n-grams; saved with :func:`save_vocabulary` as YAML.
3a. :mod:`flashtopic.vocab.plan` — which tables to make: :func:`name_variation` /
   :func:`phrase_variation` measure how unevenly models (and bundled prompts) use each name
   and phrase; :func:`propose_plan` has an LLM propose the axes of variation once, as an editable
   :class:`Plan` (YAML); :func:`vocab_from_plan` builds the vocabulary from it, and
   :func:`tighten` / :func:`sweep_agreement` check names labels against the sweep.
3b. :func:`review_vocabulary` — an LLM revises the draft against the research question with
   :data:`REVIEW_RULES` (merge, generalise, write claim labels); :mod:`flashtopic.vocab.checks`
   (:func:`lint_vocabulary`, :func:`label_examples`, :func:`context_words`, :func:`misses`)
   shows what to read before trusting a label.
4. :func:`match_matrix` → :func:`shares` and :func:`coverage` — per-doc 0/1 matrix, shares by
   group, and the sweep spellings no regex catches.
5. :mod:`flashtopic.vocab.prevalence` — keyword hits as a surrogate for debiased shares with CIs.
6. :mod:`flashtopic.vocab.report` — group ordering, pooled shares with bootstrap CIs, heatmaps
   (plotly, or :func:`heatmap_svg` with no extra dependency).
7. :mod:`flashtopic.vocab.pipeline` — :func:`run_plan` chains steps 1–4 for one prompt or a bundle;
   :mod:`flashtopic.vocab.dataset` — :func:`curate` balances an answer set by rule;
   :mod:`flashtopic.vocab.site` — a self-contained page of the tables.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flashtopic.vocab.checks import (
        context_words,
        label_examples,
        assert_examples,
        check_examples,
        lint_vocabulary,
        misses,
        name_docs,
        sweep_agreement,
        tighten,
    )
    from flashtopic.vocab.draft import (
        draft_phrase_labels,
        draft_regex,
        draft_vocabulary,
        merge_spellings,
        name_table,
        figure_key,
        figure_name,
        figure_regex,
        phrase_regex,
    )
    from flashtopic.vocab.match import coverage, first_sentence, match_matrix, share_grid, shares
    from flashtopic.vocab.ngrams import distinctive_by_group, ngram_table, spread, sweep_match
    from flashtopic.vocab.sweep import (
        SweepResult,
        compile_mentions,
        compile_vocab,
        fold,
        load_cache,
        run_sweep,
        sweep_docs,
        sweep_system_prompt,
    )
    from flashtopic.vocab.plan import (
        Axis,
        Plan,
        PlanError,
        bundle,
        drop_unmatched,
        merge_same,
        propose_same,
        run_propose_same,
        same_key,
        union_vocabularies,
        apply_concepts,
        consistency_report,
        load_concepts,
        load_plan,
        name_variation,
        phrase_variation,
        propose_plan,
        run_propose_plan,
        save_plan,
        vocab_from_plan,
    )
    from flashtopic.vocab.dataset import Curated, curate
    from flashtopic.vocab.pipeline import OfflineError, PlanRun, PromptData, per_model_sample, run_plan, sweep_and_tag
    from flashtopic.vocab.precision import (judge_precision, precision_sample, precision_summary,
                                            run_judge_precision)
    from flashtopic.vocab.report import heatmap_svg, order_groups
    from flashtopic.vocab.review import REVIEW_RULES, ReviewResult, review_prompt, review_vocabulary, run_review
    from flashtopic.vocab.tag import run_tag, tag_ngrams
    from flashtopic.vocab.vocabulary import Label, Table, Vocabulary, load_vocabulary, save_vocabulary

# Public names load on first use (PEP 562), so `import flashtopic` and the CLI stay fast:
# numpy, pandas and the LLM client load only when something needs them.
_LAZY = {
    'context_words': 'flashtopic.vocab.checks',
    'label_examples': 'flashtopic.vocab.checks',
    'assert_examples': 'flashtopic.vocab.checks',
    'check_examples': 'flashtopic.vocab.checks',
    'lint_vocabulary': 'flashtopic.vocab.checks',
    'misses': 'flashtopic.vocab.checks',
    'name_docs': 'flashtopic.vocab.checks',
    'sweep_agreement': 'flashtopic.vocab.checks',
    'tighten': 'flashtopic.vocab.checks',
    'draft_phrase_labels': 'flashtopic.vocab.draft',
    'draft_regex': 'flashtopic.vocab.draft',
    'draft_vocabulary': 'flashtopic.vocab.draft',
    'merge_spellings': 'flashtopic.vocab.draft',
    'name_table': 'flashtopic.vocab.draft',
    'figure_key': 'flashtopic.vocab.draft',
    'figure_name': 'flashtopic.vocab.draft',
    'figure_regex': 'flashtopic.vocab.draft',
    'phrase_regex': 'flashtopic.vocab.draft',
    'coverage': 'flashtopic.vocab.match',
    'first_sentence': 'flashtopic.vocab.match',
    'match_matrix': 'flashtopic.vocab.match',
    'share_grid': 'flashtopic.vocab.match',
    'shares': 'flashtopic.vocab.match',
    'distinctive_by_group': 'flashtopic.vocab.ngrams',
    'ngram_table': 'flashtopic.vocab.ngrams',
    'spread': 'flashtopic.vocab.ngrams',
    'sweep_match': 'flashtopic.vocab.ngrams',
    'SweepResult': 'flashtopic.vocab.sweep',
    'compile_mentions': 'flashtopic.vocab.sweep',
    'compile_vocab': 'flashtopic.vocab.sweep',
    'fold': 'flashtopic.vocab.sweep',
    'load_cache': 'flashtopic.vocab.sweep',
    'run_sweep': 'flashtopic.vocab.sweep',
    'sweep_docs': 'flashtopic.vocab.sweep',
    'sweep_system_prompt': 'flashtopic.vocab.sweep',
    'Axis': 'flashtopic.vocab.plan',
    'Plan': 'flashtopic.vocab.plan',
    'PlanError': 'flashtopic.vocab.plan',
    'bundle': 'flashtopic.vocab.plan',
    'drop_unmatched': 'flashtopic.vocab.plan',
    'merge_same': 'flashtopic.vocab.plan',
    'propose_same': 'flashtopic.vocab.plan',
    'run_propose_same': 'flashtopic.vocab.plan',
    'same_key': 'flashtopic.vocab.plan',
    'union_vocabularies': 'flashtopic.vocab.plan',
    'apply_concepts': 'flashtopic.vocab.plan',
    'consistency_report': 'flashtopic.vocab.plan',
    'fill_concepts': 'flashtopic.vocab.plan',
    'load_concepts': 'flashtopic.vocab.plan',
    'load_plan': 'flashtopic.vocab.plan',
    'name_variation': 'flashtopic.vocab.plan',
    'phrase_variation': 'flashtopic.vocab.plan',
    'propose_plan': 'flashtopic.vocab.plan',
    'run_propose_plan': 'flashtopic.vocab.plan',
    'save_plan': 'flashtopic.vocab.plan',
    'vocab_from_plan': 'flashtopic.vocab.plan',
    'Curated': 'flashtopic.vocab.dataset',
    'curate': 'flashtopic.vocab.dataset',
    'OfflineError': 'flashtopic.vocab.pipeline',
    'PlanRun': 'flashtopic.vocab.pipeline',
    'PromptData': 'flashtopic.vocab.pipeline',
    'per_model_sample': 'flashtopic.vocab.pipeline',
    'count_vocabulary': 'flashtopic.vocab.pipeline',
    'run_plan': 'flashtopic.vocab.pipeline',
    'sweep_and_tag': 'flashtopic.vocab.pipeline',
    'judge_precision': 'flashtopic.vocab.precision',
    'precision_sample': 'flashtopic.vocab.precision',
    'precision_summary': 'flashtopic.vocab.precision',
    'run_judge_precision': 'flashtopic.vocab.precision',
    'heatmap_svg': 'flashtopic.vocab.report',
    'order_groups': 'flashtopic.vocab.report',
    'REVIEW_RULES': 'flashtopic.vocab.review',
    'ReviewResult': 'flashtopic.vocab.review',
    'review_prompt': 'flashtopic.vocab.review',
    'review_vocabulary': 'flashtopic.vocab.review',
    'run_review': 'flashtopic.vocab.review',
    'run_tag': 'flashtopic.vocab.tag',
    'tag_ngrams': 'flashtopic.vocab.tag',
    'Label': 'flashtopic.vocab.vocabulary',
    'Table': 'flashtopic.vocab.vocabulary',
    'Vocabulary': 'flashtopic.vocab.vocabulary',
    'load_vocabulary': 'flashtopic.vocab.vocabulary',
    'save_vocabulary': 'flashtopic.vocab.vocabulary',
    'merge_in_file': 'flashtopic.vocab.edit',
    'Release': 'flashtopic.vocab.release',
    'ReleaseError': 'flashtopic.vocab.release',
    'answers_hash': 'flashtopic.vocab.release',
    'content_hash': 'flashtopic.vocab.release',
    'git_source': 'flashtopic.vocab.release',
    'list_releases': 'flashtopic.vocab.release',
    'load_release': 'flashtopic.vocab.release',
    'write_release': 'flashtopic.vocab.release',
}

__all__ = [
    "Axis", "Plan", "PlanError", "bundle", "load_plan", "name_docs", "name_variation", "phrase_variation",
    "propose_plan", "run_propose_plan", "save_plan", "sweep_agreement", "tighten", "vocab_from_plan", "drop_unmatched",
    "merge_same", "propose_same", "run_propose_same", "same_key",
    "apply_concepts", "consistency_report", "load_concepts",
    "judge_precision", "precision_sample", "precision_summary", "run_judge_precision",
    "REVIEW_RULES", "context_words", "draft_phrase_labels", "label_examples", "lint_vocabulary", "check_examples", "assert_examples", "misses",
    "figure_key", "figure_name", "figure_regex", "phrase_regex", "ReviewResult", "review_prompt", "review_vocabulary", "run_review",
    "Label", "SweepResult", "Table", "Vocabulary", "compile_mentions", "compile_vocab", "coverage",
    "distinctive_by_group", "draft_regex", "draft_vocabulary", "first_sentence", "fold", "load_cache",
    "load_vocabulary", "match_matrix", "merge_spellings", "name_table", "ngram_table", "run_sweep", "run_tag",
    "save_vocabulary", "share_grid", "shares", "spread", "sweep_docs", "sweep_match", "sweep_system_prompt",
    "tag_ngrams", "Curated", "curate", "OfflineError", "PlanRun", "PromptData", "per_model_sample", "run_plan", "sweep_and_tag",
    "heatmap_svg", "order_groups", "union_vocabularies",
    "count_vocabulary", "fill_concepts", "merge_in_file", "Release", "ReleaseError", "answers_hash", "content_hash",
    "git_source", "list_releases", "load_release", "write_release",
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
