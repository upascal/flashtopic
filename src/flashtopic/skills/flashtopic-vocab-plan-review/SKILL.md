---
name: flashtopic-vocab-plan-review
description: Review a proposed flashtopic vocab plan.yaml against the research question and the variation tables (names_variation.csv, phrases_variation.csv) before the user approves it. Use after `flashtopic vocab plan` writes a plan, when the run stops at the plan gate, or when asked to review, explain or improve a keyword-table plan.
---

# flashtopic vocab: reviewing the plan

After `flashtopic vocab plan`, the run stops at the plan gate until the user approves
`<out>/plan.yaml`. Your job is to make that review quick and well informed: say what the plan
measures, what it leaves out, and what you would change. You suggest; the user edits or
approves. Never run `approve`.

## What to read

- `<out>/plan.yaml`: the `question`, the `axes`, `agreement` (what nearly every answer says),
  and `same` (labels that are one thing in different words). The comment block at the top
  explains every field.
- `<out>/names_variation.csv`: one row per name the sweep found: `n_docs`, `share`, and
  `spread` (how much its use differs between groups, 0 to 1), with the groups that use it most
  and least (`top_group` / `top_rate`, `low_group` / `low_rate`). Sorted by spread.
- `<out>/phrases_variation.csv`: the same for tagged phrases.
- The research question: `plan.question` in `flashtopic vocab config RUN --agent`.

## What to check

1. **Does each axis serve the question?** An axis should separate groups on something the
   question is about. Flag axes that are only there because the words were frequent.
2. **What's missing?** Look for rows in the variation tables with large differences between
   groups that no axis covers (not in an axis's `covers` categories or `include` list, and not
   in `exclude` with a reason). These are the most useful thing you can report.
3. **Is the method right?** `method: regex` suits names, figures and fixed terms. A claim that
   is written in many different words (a paraphrase, an argument, an attitude) can't be
   counted reliably with keywords: it belongs to `method: judge` (needs a codebook), or
   `partial` if keywords catch the common phrasings and a lower bound is acceptable. Say which
   axes you'd move and why.
4. **Same thing, different words.** Suggest `same:` groups for labels that name one thing
   (a person under two names, an abbreviation and its expansion). Spelling, accent and plural
   variants merge already; don't list them. Don't group things that are related but distinct:
   two different legal or technical terms stay apart.
5. **Shared concepts.** If the project has several runs and a `concepts` file, note labels
   that should link to an existing concept, so every run counts it with the same pattern.
6. **Evidence.** Each axis has an `evidence` line. Flag claims it makes that the variation
   tables don't support.

## How to report

Keep it short enough to read before approving:

- one line per axis: what it counts, and keep / change / drop with the reason;
- what's missing, with the numbers from the variation tables;
- suggested `same:` groups and concept links;
- axes that should be `judge` or `partial`.

Then tell the user how to proceed: edit `plan.yaml` (or ask you to make the edits), then
check `flashtopic vocab status RUN` and approve the plan with the hash it shows.

If the user asks you to make the edits, edit `plan.yaml` as discussed and nothing else, and
tell them the plan needs approving again. Never use `plan --replan` unless they ask: it throws
away every hand edit and pays for a new proposal.
