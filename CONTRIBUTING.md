# Contributing

flashtopic is a generic library. Keep corpus- and project-specific code, data, model lists and
filled-in prompts out of it; they belong in the project that uses flashtopic. Prompt templates
are welcome when their examples are neutral and the caller fills the slots. Examples and tests
use synthetic text, and `pytest tests/test_package_hygiene.py` must pass.
