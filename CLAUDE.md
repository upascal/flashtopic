# flashtopic

flashtopic is a generic package (like BERTopic): a public, corpus-neutral library other
projects import. Projects that use it live in their own repositories; nothing from a project
comes back here.

- Generic prompts and prompt templates belong here, with slots the caller fills (`{corpus_topic}`,
  `{question}`, categories, roles) and neutral examples.
- No corpus data, project names, project paths, model lists, platform access, topic-specific prompt
  wording or run outputs. Project code, configs, filled-in prompts and runs live in the project's
  own repository and call flashtopic as a library.
- Examples and tests use synthetic, topic-neutral text.
- `scripts/` holds dev tooling only. `tests/test_package_hygiene.py` enforces these rules.
- A project needs something new: add it here as a generic function with a synthetic test, release,
  then the project pins the release tag.

## Never commit

- Corpora, model answers or any document text from a project, including in tests: write
  short made-up texts for fixtures.
- Labels (silver or gold), sweep or LLM caches, outputs from `runs/`, or `.env` files.
- Project-specific scripts, vocabularies, prompts or paths. Generic examples in docs are fine;
  a script that reads one project's folder belongs in that project's repository.

`scripts/check_no_project_data.py` enforces this. It runs as the pre-commit hook
(`git config core.hooksPath .githooks`, set by `scripts/dev-setup.sh`) and in CI on every
pull request. If it fails, move the file out; don't widen the check to let it through.
