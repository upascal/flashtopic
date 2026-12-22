# flashtopic

Fast GPU topic modeling + debiased prevalence scoring for large text corpora.

> **Status: early research code.** It works and is tested, but the APIs are still moving
> and may change without notice. Not on PyPI yet. Issues and questions welcome.

Two pillars:

1. **Flash topic modeling** — embed (potion by default), sweep k with GPU flash-kmeans,
   label clusters with distinctive terms + contrastive LLM prompts. The flash-kmeans
   backend makes sweeping k over large corpora actually feasible.
2. **Prevalence scoring** — estimate how prevalent each topic is across *documents*,
   debiasing the cheap topic assignment against a small probability-sampled gold set
   (PPI/ACC) for an unbiased estimate with a valid confidence interval.

Works on **any** text corpus — news, papers, scraped web, books, survey/LLM responses.
It assumes no generating function: a corpus needn't have a single driving topic. When it
*does* have one, an optional `corpus_topic` hint sharpens the labels. Everything
corpus-specific (the optional topic, domain stopwords, embedding instruction, backends)
lives in one `Workspace` config object.

## Install

Not on PyPI yet, so install straight from GitHub, picking the extra for your hardware:

```bash
pip install "flashtopic[mlx] @ git+https://github.com/upascal/flashtopic"    # Apple Silicon: flash-kmeans-mlx (cosine) + Qwen embeddings
pip install "flashtopic[cuda] @ git+https://github.com/upascal/flashtopic"   # NVIDIA: flash-kmeans (Triton)
pip install "flashtopic[cpu] @ git+https://github.com/upascal/flashtopic"    # portable torch fallback (fastkmeans)
python -m spacy download en_core_web_sm   # required for sentence parsing + NER

pip install "flashtopic[trf] @ git+https://github.com/upascal/flashtopic"    # optional: transformer-accuracy spaCy NER
python -m spacy download en_core_web_trf  # optional: higher-accuracy NER / lemmas
```

To pin a release, which a project depending on flashtopic should do, add the tag:
`flashtopic @ git+https://github.com/upascal/flashtopic@v0.10.0`. If you only need the LLM
gateway or the prevalence estimators, the core install without an extra is enough.

Set `Workspace(spacy_model="en_core_web_trf")` to run the NER + distinctiveness stages
on the transformer model; sentence segmentation stays on `en_core_web_sm`.

Install at least one clustering backend (`[mlx]`, `[cuda]`, or `[cpu]`); `backend="auto"`
**capability-probes** (import + tiny op) and picks whichever runs — it never trusts
`platform.machine()`, which lies under Rosetta and on ARM Linux. The clustering core
needs **no API key**; only the LLM-labeling and prevalence-judge stages do — copy
`.env.example` to `.env` and set `OPENROUTER_API_KEY`, or set it in the environment.

## Quickstart (Python)

```python
from flashtopic import Workspace
from flashtopic.corpus import load_docs
from flashtopic.pipeline import run_pipeline

ws = Workspace(base_dir="runs")              # no corpus_topic: a general, mixed corpus
docs = load_docs("corpus.jsonl.gz")          # defaults to the `text` field

res = run_pipeline(docs, ws, run_id="v1", k_range=(20, 200), strategy="elbow")
print(res.k, "topics")                       # swept k via GPU flash-kmeans
for t in sorted(res.topics, key=lambda t: -t.n_members)[:10]:
    print(t.topic_id, t.n_members, t.distinctive_terms[:5])
```

If your corpus *does* have a single overarching subject, pass it so labels land *below*
that level, and suppress corpus-ubiquitous words:

```python
ws = Workspace(base_dir="runs", corpus_topic="what happened at event X",
               domain_stopwords={"event", "x"})
docs = load_docs("corpus.jsonl.gz", text_field="completion")  # e.g. LLM-completion records
```

Add `label_model="anthropic/claude-haiku-4.5"` to LLM-label the clusters (needs a key).

## Storeless core + optional stores

`run_pipeline` is a thin wrapper over a **storeless core** you can use directly: docs (and
optionally precomputed embeddings) in, a `ClusterResult` of plain NumPy/Python objects out
— no `Workspace`, no disk, no DB. This is the part to reuse from other projects.

```python
from flashtopic import cluster_corpus

res = cluster_corpus(docs, embeddings=E, k=80)   # pass embeddings= to reuse a vector store's matrix
res.labels, res.topics, res.unique_index, res.embeddings   # everything, in memory
```

Persistence is a separate, optional layer — a `VectorStore` that keeps chunks + embeddings
+ metadata in **one keyed store**, so managing many embedding sets is a `set_id` (not a
sprawl of `.npy` files) and a `metadata AND cosine` filter is a single query:

```python
from flashtopic.store import DuckDBStore, chunks_from_result

store = DuckDBStore("runs.duckdb", metadata_columns=["persons"])   # or FileStore (no extra deps)
store.create_set("q1", dim=res.embeddings.shape[1])
store.upsert("q1", chunks_from_result(res))

# metadata + vector similarity in ONE call — no .npy ↔ sidecar join
hits = store.query("q1", vector=q, meta_predicate="persons = 'X'", min_similarity=0.7)
M, ids = store.get_matrix("q1", where="persons = 'X'")   # materialize a subset → re-cluster / score
```

`FileStore` (the current `.npy`+JSONL layout, zero extra deps) and `DuckDBStore` (the
`[duckdb]` extra; `FLOAT[]` columns + `list_cosine_similarity`, DuckDB-WASM friendly) both
satisfy the `VectorStore` protocol; sqlite-vec / pgvector are conforming alternates a host
project can add. Pass `store=` to `run_pipeline` to persist there instead of the default
`FileStore`.

## Multi-resolution levels

When no single K is obviously right, cluster at **several nested resolutions** (coarse →
fine) instead of agonizing over one. `cluster_levels` returns a ladder of clusterings,
the parent map between adjacent levels, and how cleanly each level nests:

```python
from flashtopic import cluster_levels

# guaranteed-nested: one fine clustering, cut an atom-centroid tree at several heights
res = cluster_levels(E, strategy="dendrogram", cuts=[20, 80, 260])
res.ks            # [20, 80, 260]  (coarse → fine)
res.labels        # per-level point labels; res.parents[i][fine_id] -> coarse id
res.nesting[0].purity   # ~1.0 — fine levels nest by construction

# or independent k-means at each level, with nesting *measured* not enforced
res = cluster_levels(E, strategy="flat", levels=[40, 150, 400])
```

The levels map onto the topic browser's `meta_topic_id` / `super_topic_id` hierarchy.
(Auto-selecting the best nesting-coherent k-ladder from a wide sweep is a planned
follow-up; the scoring helpers in `flashtopic.cluster.levels` are already there.)

**Before you commit to a resolution (or spend on LLM labels), gate on stability** — the
real question isn't *k*, it's whether the structure is reproducible:

```python
from flashtopic import cluster_levels, level_stability

# 1. stabilize the base: restarts kill the single-seed local minima the tree rests on
#    and min_size rolls singleton/trivia nodes into their nearest cluster
res = cluster_levels(E, strategy="dendrogram", cuts=[10, 60, 120],
                     atom_k=200, n_init=4, min_size=3)

# 2. the gate: re-cluster at a few seeds, look at per-level label agreement (ARI)
rep = level_stability(E, strategy="dendrogram", cuts=[10, 60, 120],
                      atom_k=200, n_init=4, seeds=(0, 1, 2, 3))
rep.ks, rep.mean_ari   # low fine-level ARI ⇒ don't tag yet — coarsen, prune, or raise n_init
```

`prune_small_clusters(labels, X, min_size)` is also exposed standalone for ad-hoc use.

## CLI

```bash
flashtopic backends                                  # what's installed
flashtopic cluster corpus.jsonl.gz --k-range 20 200 --strategy elbow
flashtopic cluster corpus.jsonl --k 60 --merge \
    --label-model anthropic/claude-haiku-4.5 --topic "what happened at X"  # --topic optional
```

## Prevalence

```python
from flashtopic.prevalence import (RunContext, build_surrogate, design_sample,
                                    build_codebook, run_judge, verdicts_to_y, estimate_prevalence)

ctx = RunContext.from_workspace(ws, "v1")            # loads the run's artifacts
# also: RunContext.from_result(res)  (storeless, in-memory)  ·  RunContext.from_store(store, "q1")
topic = max(res.topics, key=lambda t: t.n_members)
sur = build_surrogate(ctx, topic)                    # cheap per-doc membership + cosine score
design = design_sample(sur)                          # score-stratified gold sample
cb = build_codebook(topic, corpus_topic=ws.corpus_topic)
verdicts = run_judge(cb, design, ctx.doc_texts, model="anthropic/claude-haiku-4.5")
y = verdicts_to_y(design, verdicts)
res = estimate_prevalence(topic.topic_id, sur.f_memb.astype(int),
                          design.f_s, y, design.pi_s, design.strata)
print(res.naive, "→", res.pi_ppi, res.ci_low, res.ci_high)   # debiased prevalence + CI
```

The estimator is design-based (PPI primary, ACC cross-check) and pure-numpy: the naive
membership prevalence is what it *corrects*, using the gold set to subtract the cheap
surrogate's misclassification. Rare-topic CIs are recall-limited — the result carries a
`reliable`/`min_cell` flag.

**Set rules.** Rules that hold for every codebook in a set (the unit of analysis, whether a
passing or hedged mention counts) are one text, passed as `rules=` to `run_judge`,
`judge_design`, `judge_components` and `classify_docs`. The judge puts it in the system
prompt; the Decisions classifier puts it in `state` as a `developer` message ahead of the
document (`DecisionsClassifier(model, rules_in="instructions")` prepends it to each question instead).
It is part of every cache key, and `freeze(cb, rules)` / `check_frozen(cb, rules)` pin it
with the codebook, so changed rules break the freeze. Documents longer than `doc_char_cap`
(16,000 characters by default) are cut: each result says `truncated`, and the batch call
warns with `DocumentTruncated`.

**Codebook set releases** (`flashtopic.prevalence.codebook_release`) version a set of
codebooks with its rules, the way `flashtopic vocab release` versions keyword tables:
`<folder>/v<N>.json`, never edited. `release_status(codebooks, rules, folder)` shows
`unreleased` / `released` / `changed` and an 8-character hash; `write_release(...,
confirm=<that hash>)` writes the next version, and only with it, so a release is a person's
approval of exactly what they reviewed. `load_release` checks the file and returns
codebooks frozen under its rules (pass `rules=release.rules` to the judges, which refuse any
other rules); every verdict carries the `codebook_hash` it was judged under, and
`release.label` (`facts@v2`) is what to record next to gold labels. `diff_releases(old,
new_or_working_copy)` diffs the codebooks as the judge sees them, and the rules.
`read_codebook_folder(dir)` reads a folder of codebook markdown files plus `rules.md`, and
`git_source(*files)` records the commit they came from (and refuses uncommitted files).

```python
from pathlib import Path
from flashtopic.prevalence.codebook_release import (
    read_codebook_folder, release_status, write_release, load_release, git_source)

cbs, rules = read_codebook_folder("codebooks/facts")
release_status(cbs, rules, "codebooks/releases/facts")  # {'status': 'unreleased', 'hash8': '3fa9c2e1', ...}
# a person checks diff_releases / the files, then:
write_release(cbs, rules, "codebooks/releases/facts", id="facts", title="Fact codebooks",
              source=git_source(*Path("codebooks/facts").glob("*.md")), confirm="3fa9c2e1")
rel = load_release("codebooks/releases/facts/v1.json")
run_judge(rel.codebook("fact_a"), design, texts, model=..., rules=rel.rules)
```

### Classifier-fed surrogate (decision-model pilot)

The estimator is unbiased for *any* surrogate; the surrogate only sets the CI width, through
the gold residuals `f − Y`. So a better `f` buys a tighter interval at the same gold budget —
or the same interval with fewer gold labels, i.e. more topics per dollar. `flashtopic.prevalence`
can build that `f` from a **decision model** (any model on OpenRouter's Decisions endpoint,
such as TypeSafe's Jev, through `DecisionsClassifier(model)`, or a replica speaking the same
wire format; `JevClassifier` is the same with Jev as the default) used as a *feature extractor*: each
topic becomes a few typed questions (presence, depth-of-treatment, parent theme, sibling
choice), the answers plus the deterministic signals feed a small cross-fitted logistic
regression, and *that* is the surrogate. The generative judge stays the gold.

```python
from flashtopic.prevalence import DecisionsClassifier, MockClassifier, run_pilot_sync, write_report

# designs: {topic_id: (SampleDesign, gold_y)} from design_sample + run_judge, as above
res = run_pilot_sync(ctx, topics, designs, DecisionsClassifier("typesafe/jev-1.13"))
write_report(res)           # flashtopic_output/jev_pilot.md — SE per candidate, verdict
```

The pilot runs the classifier on the gold documents only (the SE needs nothing else), so it
costs ~gold-size input-token calls, and reports whether the classifier-fed regression beats
both today's membership surrogate and a deterministic-features-only regression. Run
`python -m flashtopic.prevalence.pilot` for a no-network self-check with `MockClassifier`.

## Keyword vocabularies

`flashtopic.vocab` turns a set of documents into controlled keyword vocabularies (table →
label → regex) and their shares by any grouping column, such as the model that wrote each answer:

```python
from flashtopic.config import Workspace
from flashtopic.vocab import (run_sweep, compile_mentions, compile_vocab, ngram_table, sweep_match,
                              merge_spellings, draft_vocabulary, save_vocabulary, load_vocabulary,
                              match_matrix, shares, coverage)

ws = Workspace("runs", corpus_topic='AI answers to "Who invented the telephone?"',
               entity_categories={"person": "a named individual (Antonio Meucci)", ...},  # your examples
               entity_roles=("victim", "perpetrator", "other"))
texts, groups = {doc_id: text, ...}, {doc_id: model, ...}

sweep = run_sweep(texts, ws=ws, cache_path="runs/entities_raw.jsonl")   # LLM, cached by prompt hash
mentions = compile_mentions(sweep.entities, texts, groups)
spellings = compile_vocab(mentions)                                    # every spelling, per group
ngrams = sweep_match(ngram_table(texts, groups), spellings)            # + spread (Cramér's V) by group
draft = draft_vocabulary(merge_spellings(spellings), tables={"Perpetrators": ["group:perpetrator"]})
save_vocabulary(draft, "vocab.yaml")                                   # edit by hand, then:
vocab = load_vocabulary("vocab.yaml")
X = match_matrix(texts, vocab)                                         # docs × "table: label", 0/1
print(shares(X, groups))                                               # hits / n / share per group
print(coverage(vocab, spellings))                                      # sweep spellings no regex catches
```

- **Sweep** (`vocab.sweep`): an LLM lists every surface spelling of people, organizations,
  events, sites, places, groups (with an optional role) and key terms, exactly as written. The
  categories, examples and corpus description come from the `Workspace`, not the prompt.
- **N-grams** (`vocab.ngrams`): frequent 1–4-grams with their spread across groups, and
  `distinctive_by_group` (the `terms.py` log-odds scorer, one-vs-rest per group). `run_tag`
  has an LLM mark which n-grams deserve a keyword.
- **Draft** (`vocab.draft`): `merge_spellings` merges spellings by fold key, the LLM's canonical
  name and `aliases.py`; `draft_regex` proposes one pattern per name (dash/space-tolerant,
  diacritic classes, `s?` plurals, case-sensitive short acronyms) for a human to edit.
- **Phrase labels** (`draft_phrase_labels`): figures, framing moves and key terms that the
  n-gram tagger marked as keywords become labels too; numbers are guarded so "1.5 million" is
  never read as "5 million" and thousands commas are optional.
- **Review** (`vocab.review`): the drafter never sees the research question, so it can't merge
  names that count as one thing or write labels for what documents *claim*. `run_review` gives
  an LLM the question, an optional table plan, the draft, the tagged n-grams, the coverage
  misses, the lint warnings and optionally an earlier vocabulary as a style reference, with
  `REVIEW_RULES`. Those rules come from building vocabularies by hand: content
  words over stock phrases, merge only what the question treats as one thing, no generic bare
  words, claims as subject + verb stem within a sentence, guarded figures, and "opens with" for
  labels every document matches. Pass `rules=` to change them. Regexes that don't compile are
  dropped and reported, and responses are cached by prompt hash.
- **Keyword-findable or not**: the method only counts what a pattern can find, so the review
  judges each claim or concept the question asks about.
  - Findable: it gets a label.
  - Partly findable (common phrasings, but not paraphrase or who holds the view): it keeps a
    label marked `findable: partial`, whose count is a lower bound.
  - Only recognisable by reading (stance, arguments across sentences, too many paraphrases):
    it gets no regex. It goes in `ReviewResult.not_findable` with the reason, for a codebook
    and an LLM judge (`flashtopic.prevalence`) to count instead.
- **Checks** (`vocab.checks`), which need no gold labels: `lint_vocabulary` flags labels with
  no hits, labels that match nearly every document, bare-word alternatives doing most of the
  matching, and duplicate labels. `label_examples` shows matches in context. `misses` shows
  documents a looser cue finds that a label doesn't, and `context_words` lists the words next
  to a pattern. Read these before trusting a label, and run the review again if they show problems.
  The lint also checks how each pattern matches: `inside_word` (it cuts into longer words:
  "convict" in "convicted", "ally" in "officially"), `open_end` (a short word with no `\b` before
  it), `wide_window` (a `[^.]{0,60}` gap that spans clauses), `range_end` ("17 million" matched
  inside "11 to 17 million") and `undercount` (missed answers with all of an alternative's words
  close together). `run_plan` writes these to `audit.csv`.
- **File format**: YAML or JSON, `tables: {Table: {covers: [...], labels: {Label: regex | {regex, scope: first_sentence}}}}`.
- **Regression examples**: a label (or a plan's hand-written `regex:` entry) may list
  `must_match` / `must_not_match` texts. `check_examples(vocab)` reports the ones that fail,
  `run_plan` puts them at the top of `audit.csv`, and `assert_examples(load_vocabulary(...))`
  is a one-line pytest check for a project's own vocabulary files.
- **Stance, not mention**: a label may have a `cue` regex that must match in the same sentence
  (or `within: clause`) as the label's own match, e.g. a country counted under "Recognized by"
  only when "recogni[sz]" is near it. The lint flags labels without a cue in stance tables
  (`stance_tables=`; `run_plan` passes the plan's claims axes) as `no_cue`.
- **Precision** (`vocab.precision`): `precision_sample(texts, vocab)` draws random matches per
  label, each in its sentence with the match in «» (`run_plan` writes `precision_sample.csv`).
  `run_judge_precision(sample, vocab, model=..., backend="api")` has an LLM say whether each
  match is what the label means (silver labels, cached; cost reported), and
  `precision_summary` gives yes / no / unsure and precision per label. `backend="claude-cli"`
  runs the same prompt through the `claude` command line in headless mode (`claude -p --model
  haiku --output-format json`) instead of an API key.
- **Shared concepts**: `load_concepts("concepts.yaml")` reads one pattern per concept (with
  aliases and examples); `apply_concepts(vocab, concepts)` or `run_plan(..., concepts=...)` gives
  every label named after a concept that pattern, so a name is counted the same way in every
  vocabulary. `consistency_report({"a": va, "b": vb}, concepts=...)` lists same-name labels whose
  patterns differ. The concept list belongs to the project, not the package.
- **Prevalence hook** (`vocab.prevalence`): a keyword column is a cheap surrogate `f`.
  `keyword_design` draws a stratified gold sample, oversampling hits and near-misses (non-hits
  that hit other labels in the table). Label it with `prevalence.run_judge` or by hand.
  `keyword_prevalence` then gives PPI-debiased shares with CIs, overall and per group.
  `keyword_features` adds keyword hits to the cross-fitted surrogate regression.
- **Reports** (`vocab.report`, `pip install flashtopic[report]`): family → number → size model
  ordering, equal-weight pooled shares with bootstrap CIs and their change between pools, and plotly
  heatmaps (`write_figure` retries kaleido and falls back to HTML).

Checked against a hand-built vocabulary on two answer sets, the per-model shares match the
hand-built tables exactly (1,155 and 1,276 cells). The script that runs that check lives with the
project that owns the data, not here.

### From a table plan (no hand loop)

The tables show how answers vary and where they agree; they are not answers to the prompt. For
many prompts at once, decide the tables first, then build the regexes by rule:

```python
from flashtopic.vocab import (bundle, name_variation, phrase_variation, run_propose_plan, save_plan,
                              load_plan, vocab_from_plan, tighten, sweep_agreement)

texts, prompt_of = bundle({"breakfast": texts_a, "lunch": texts_b})    # optional: share one plan
nv = name_variation(merged, mentions, groups, prompts=prompt_of)       # spread of each sweep name
pv = phrase_variation(texts, tags, groups, prompts=prompt_of)          # spread of each tagged phrase
plan, cost = run_propose_plan(prompts, nv, pv, cache_path="runs/plan_calls.jsonl")  # one LLM call
save_plan(plan, "plan.yaml")                     # glance, edit or overwrite; later runs reuse the file
vocab, sources = vocab_from_plan(load_plan("plan.yaml"), merged, mentions=mentions)
vocab, log = tighten(texts, vocab, sources, mentions, merged)          # drop ambiguous single words
print(sweep_agreement(texts, vocab, sources, mentions, merged))        # recall / precision per label
```

- **Variation**: for every merged sweep name and tagged phrase, the share of answers, the spread
  across models (Cramér's V) and, for a bundle, across prompts, with the highest and lowest model.
- **Plan** (`vocab.plan`): one LLM call sees the prompts, the highest-spread and near-universal
  items per category and a few answers, and proposes 4–8 axes plus a "Common ground" list. Each
  axis has a kind (names, figures, terms, framing, claims), a method (`regex`; `partial`, a lower
  bound; `judge`, for stance or endorsement that needs a codebook), one sentence on what varies and
  the figures behind it. Names axes list sweep categories (`covers`, with `category:role`) and
  optional `include` / `exclude`; phrase axes list the phrases to count. The YAML file is the
  plan: edit it and the next run uses it as it is.
- **Regexes by rule**: a names label's regex comes from all the spellings the sweep found for
  that name, so it finds every sweep spelling. `tighten` then compares each single-word
  alternative's hits with the answers where the sweep found the name: a word that mostly matches
  elsewhere (`army` in "Russian army") is dropped if recall holds, else flagged `needs_context`.
  Multi-word alternatives are only flagged (`check`), since the sweep misses some mentions.
  `sweep_agreement` reports recall and precision (a lower bound) per label.
- **Figures**: one label per number however it is written (`figure_key`): `6 million`, `six
  million` and `6,000,000` are one label, and `11 17 million`, `11–17 million` and `11 million to
  17 million` one range, named `11 to 17 million`. A point figure does not count as the end of a
  range (`17 million` does not match "11 to 17 million"), and a phrase that is a figure plus
  words (`estimated 200,000 to 500,000`) is not a label of its own.
- **Same thing, different words** (`merge_same`): labels in a table that differ only in spelling,
  accents, case or a plural `s` (`Kraków`/`Krakow`, `cell phone`/`cell phones`) are merged
  without asking. Synonyms (`Cell phone`/`Mobile phone`, `UN`/`United Nations`) are merged from the
  plan's `same` groups, which one small LLM call proposes the first time (`propose_same`, about
  $0.01; figures tables are left out) and saves to plan.yaml for editing. The merged label keeps
  the first name and matches any of the merged labels' alternatives.

### End to end: `run_plan`, `curate`, `site`

`run_plan` does all of the above for one or more prompts and writes the files to a folder:

```python
from flashtopic.vocab import PromptData, curate, per_model_sample, run_plan, site, sweep_and_tag

data = curate(df, rules=[{"reason": "trial run", "day": "2026-01-15"}], first_n=100)  # which answers count
print(data.manifest)                   # per group: kept, first/last date, dropped per reason; data.warnings
texts, groups, sample = per_model_sample(rows, per_model=100, sample_per_model=40)  # sweep a sample, count all
ents, tags, cost = sweep_and_tag(sample, groups, corpus_topic='AI answers to "{prompt}"',
                                 model="...", cache_dir="out/")      # LLM, cached by prompt hash
run = run_plan([PromptData("q1", prompt, texts, groups, ents, tags)], "out/",
               families=[("GPT", "OpenAI"), ("Claude", "Claude")], plan_model="...")
# out/: plan.yaml (edit it; the next run uses it as it stands), vocab.yaml, kw_tables.csv, label_checks.csv, ...
site.build([site.question_data("out/", "q1", answers)], "out/site", title="...", intro="...",
           families=[("GPT", "OpenAI"), ("Claude", "Claude")])  # index.html + data.json
```

- **`curate`**: rules (`before`, `after`, `day`, `model`, `rerun_since`) drop rows in order, then
  each group keeps its first `first_n`. It warns when a rule drops a whole batch from one group on
  one day, unless the rule says `expected: true`.
- **`run_plan`** proposes a plan once (one call, about $0.10 with a large model), then reuses
  `plan.yaml`; with an existing plan it costs nothing. Figures labels that match no answer are dropped.
- **`site`** and **`report.heatmap_svg`** turn the tables into a static page and SVG heatmaps.
  Group families (column order and colours) are always passed in by the caller.

`examples/vocab_offline.py` runs all of it offline on eight made-up breakfast answers, with a
hand-written sweep, tags and plan, so no LLM is called. Project code (data pulls, which questions,
model lists, filled-in prompts, runs) belongs in the project that uses flashtopic, not here.

### From the command line: `flashtopic vocab`

A project folder's `flashtopic.yaml` names the table sets (answers and output folder; the key is
`table_sets`, or `runs`) and the settings they share; `flashtopic vocab init --data docs.jsonl`
writes a starter one. The regexes are drafted once, into a file that you then edit and keep in git:

| file | what it is | in git |
|---|---|---|
| `<out>/plan.yaml` | which tables to draft; not read again after the draft | if you like |
| `vocab/q1.yaml` | **every regex; the file you edit** | yes |
| `releases/q1/v1.yaml` | a frozen, numbered copy of it | yes, never edited |
| `<out>/kw_tables.csv`, `<out>/tables.json` | the tables, and which regexes and answers made them | no: rebuild them |

```bash
flashtopic vocab status                      # stages, spend, and the next command
flashtopic vocab run q1 --yes                # curate → sweep → plan, then stop at the plan gate (exit 3)
flashtopic vocab approve plan q1 --confirm 3fa9c2e1   # after reading plan.yaml (hash from `status`)
flashtopic vocab draft q1                    # write vocab/q1.yaml, once; commit it

# the review loop: edit vocab/q1.yaml, then
flashtopic vocab count q1                    # vocabulary + answers → tables; free, no LLM
flashtopic vocab diff q1                     # what the edit changed (--release 1: since v1)
flashtopic vocab check q1                    # failing examples, lints, low precision (exit 4 on failures)
flashtopic vocab show q1 --label 'Foods named: Oatmeal'
flashtopic vocab merge q1 'Foods named: Oatmeal' Porridge

git commit -am "Merge porridge into oatmeal"
flashtopic vocab release q1 --confirm 0b7d1e44 --changes 'Porridge merged into Oatmeal'
flashtopic vocab count q1 --release 1        # rebuild v1's tables (refuses other answers without --force)
flashtopic vocab releases                    # list them, and check that none was edited
```

- **Releases.** `release` writes every regex in full (shared concepts included) with a content
  hash, the commit it came from, the flashtopic version and a hash of the answers counted, so the
  file can be used outside the repository. It refuses if the vocabulary file has uncommitted
  changes, hasn't been counted as it is, or fails `check`. The format is described in
  `flashtopic.vocab.release`; `load_release` reads and verifies a file, and
  `count_vocabulary(texts, groups, release.vocab, out)` makes its tables from Python.
- **The vocabulary file** is never overwritten. Running `draft` again only lists the labels a
  fresh draft has that yours doesn't. Writing `was: [old name]` on a label after a rename (`merge`
  does it) lets `diff` pair the rows up, and `concept: <name>` in place of `regex` takes the
  pattern from the shared `concepts` file.
- **Upgrading a project from 0.8.** Nothing changes until you set `vocab: vocab/{run}.yaml` in
  `defaults`. Then `draft --from-build` starts each file from the `vocab.yaml` of your last build.
  Without the setting, `build` drafts the regexes from the plan every time, with hand-written ones
  under each axis's `regex:`, and `approve tables` takes the place of `release`.
- **Money.** `sweep`, `plan` and `judge` (api backend) cost money: `--dry-run` shows the uncached
  work and an estimate, they need `--yes` when there is no terminal, and they refuse past the
  run's `budget` (exit 5) unless `--budget N` is passed. Every other command is free; `draft`,
  `count` and `build` never call an LLM.
- **Gates.** `approve` records the hash of the files as they are, so an edit after approval needs
  a new approval. Two decisions are a person's: the plan, before regexes are drafted from it, and
  the release, which approves the vocabulary and its tables. Agents should stop there.
- **State.** Each run's `state.json` records which stages ran with which inputs; a changed input
  marks every later stage stale, and a rerun of an up-to-date stage does nothing. `count` and `build` keep
  the previous outputs in `.history/<n>/` for `diff`.
- **Scripts and agents.** `--json` prints one JSON object on stdout; progress and errors go to
  stderr. `--agent` (or `FLASHTOPIC_AGENT=1`) means `--json --no-input`, with errors as
  `{"error": {"code", "message", "retryable", "hint"}}`. Exit codes: `flashtopic help exit-codes`
  (0 ok, 1 failure, 2 usage, 3 gate, 4 check failed, 5 budget, 75 retry, 78 bad config).
- **Settings** resolve flags, then `FLASHTOPIC_*` variables (`FLASHTOPIC_SWEEP__MODEL=...`), then
  the run's entry, then `defaults`. `key_env` names the variable that holds the API key; the key
  itself stays in `.env`.
- **Agent skills.** `flashtopic skill install` copies the skills that ship with this version
  into `.claude/skills/`: `flashtopic-vocab` (the workflow and its two stops),
  `flashtopic-vocab-fix` (fixing failed checks in the vocabulary file, with an example per fix) and
  `flashtopic-vocab-plan-review` (reviewing a proposed plan). Rerun it after upgrading; a copy
  you edited is left alone unless you pass `--force`. `flashtopic skill list` shows them.

## Project data stays out

This repository holds library code only: no corpora, model answers, labels, caches or
project-specific scripts. `scripts/check_no_project_data.py` enforces it in CI and as a pre-commit
hook (`git config core.hooksPath .githooks`, which `scripts/dev-setup.sh` sets).

## Backends

| backend | package | device | metric |
|---|---|---|---|
| `flash_mlx` | `flash-kmeans-mlx` | Apple Silicon | cosine (native) |
| `flash_cuda` | `flash-kmeans` | NVIDIA/Triton | Euclidean on unit sphere |
| `fastkmeans` | `fastkmeans` | any torch device | Euclidean on unit sphere |

All cluster L2-normalized vectors (≡ spherical k-means); centroids are renormalized.

## Term scorer

`distinctive_terms(..., method=...)`: `log_odds` (Monroe weighted log-odds-ratio with a
Dirichlet prior — default, most robust at *distinguishing*), `ctfidf` (BERTopic-style,
frequency-driven), or `tfidf` (legacy).

## Package layout

A stage with more than one module is a subpackage; shared pieces and entry points stay at the top.

```
flashtopic/
  config.py schema.py protocols.py llm.py embed.py   shared
  pipeline.py cli.py                                  entry points
  corpus/     ingest, chunking, sentences, ner, aliases, distinct, stopwords
  cluster/    backends, sweep, levels, exemplars, merge
  label/      terms, llm_labels, hierarchy
  store/      VectorStore, FileStore, DuckDBStore
  prevalence/ codebooks, judge, classifier, surrogate, estimators
```

### Upgrading from 0.6

0.7.0 moved modules with no compatibility shims. `from flashtopic import …`,
`from flashtopic.corpus import …` and `from flashtopic.label import …` still work;
these paths changed:

| 0.6 | 0.7 |
|---|---|
| `flashtopic.ingest` | `flashtopic.corpus.ingest` (or `flashtopic.corpus`) |
| `flashtopic.chunking` | `flashtopic.corpus.chunking` |
| `flashtopic.corpus` (module) | `flashtopic.corpus.sentences` (public names re-exported by `flashtopic.corpus`) |
| `flashtopic.ner` | `flashtopic.corpus.ner` |
| `flashtopic.aliases` | `flashtopic.corpus.aliases` |
| `flashtopic.distinct` | `flashtopic.corpus.distinct` |
| `flashtopic.terms` | `flashtopic.label.terms` (or `flashtopic.label`) |
| `flashtopic.label` (module) | `flashtopic.label.llm_labels` (public names re-exported by `flashtopic.label`) |
| `flashtopic.label_hierarchy` | `flashtopic.label.hierarchy` (or `flashtopic.label`) |
| `flashtopic.sampling` | `flashtopic.cluster.exemplars` (or `flashtopic.cluster`) |
| `flashtopic.merge` | `flashtopic.cluster.merge` (or `flashtopic.cluster`) |

`flashtopic.terms._STOPWORDS` is now `flashtopic.corpus.stopwords.STOPWORDS`. Private names
(leading `_`) are only importable from their concrete module, e.g. `flashtopic.label.llm_labels`.

## Dev notes

- Setup: `scripts/dev-setup.sh [mlx|cuda|cpu]` (creates the venv, editable-installs,
  downloads the spaCy model). Then `pytest`.
- **macOS + uv editable installs:** uv marks its editable `.pth` files with the macOS
  `UF_HIDDEN` flag, and CPython's `site.py` skips hidden `.pth` files — so
  `import flashtopic` silently fails after `uv pip install -e .`. The `.pth` is correct
  (it just adds `src/`); this is a uv-on-macOS quirk, **not** a problem for normal
  `pip install flashtopic` from a wheel. `dev-setup.sh` fixes it by dropping a plain
  non-hidden `.pth` we own (survives future installs). `pytest` is immune either way
  (`pythonpath = ["src"]`); for ad-hoc scripts, `PYTHONPATH=src python …` also works.
