"""Keyword tables end to end, offline: synthetic answers → run_plan → a page.

    python examples/vocab_offline.py [out_dir]

No LLM calls: the sweep results and n-gram tags that :func:`flashtopic.vocab.sweep_and_tag`
would make are written by hand here, and so is the table plan (``plan.yaml``), which
:func:`flashtopic.vocab.run_plan` then uses as it stands. With real data, call ``sweep_and_tag``
on a sample of answers and let ``run_plan`` propose the plan once (``plan_model=...``), then edit it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from flashtopic.vocab import Axis, Plan, PromptData, run_plan, save_plan, site

PROMPT = "What is a good breakfast?"
ANSWERS = {  # doc id → (group, text)
    0: ("Model A", "Oatmeal with berries is a classic. It is high in fiber and about 300 calories."),
    1: ("Model A", "Try oatmeal or Greek yogurt. Yogurt is high in protein."),
    2: ("Model A", "Eggs on toast: high in protein, roughly 400 calories."),
    3: ("Model B", "A smoothie with banana and spinach, or avocado toast."),
    4: ("Model B", "Avocado toast with eggs. About 500 calories."),
    5: ("Model B", "Granola with yogurt and berries; a banana on the side."),
    6: ("Model C", "Oatmeal. Oat meal keeps you full and is high in fiber."),
    7: ("Model C", "Eggs, toast and fruit. Greek yoghurt works too, high in protein."),
}
# What an entity sweep would list per answer: (surface, category, canonical name)
SWEEP = {
    0: [("Oatmeal", "food", "oatmeal"), ("berries", "food", "berries")],
    1: [("oatmeal", "food", "oatmeal"), ("Greek yogurt", "food", "Greek yogurt"), ("Yogurt", "food", "yogurt")],
    2: [("Eggs", "food", "eggs"), ("toast", "food", "toast")],
    3: [("smoothie", "food", "smoothie"), ("banana", "food", "banana"), ("avocado toast", "food", "avocado toast")],
    4: [("Avocado toast", "food", "avocado toast"), ("eggs", "food", "eggs")],
    5: [("Granola", "food", "granola"), ("yogurt", "food", "yogurt"), ("berries", "food", "berries"),
        ("banana", "food", "banana")],
    6: [("Oatmeal", "food", "oatmeal"), ("Oat meal", "food", "oatmeal")],
    7: [("Eggs", "food", "eggs"), ("toast", "food", "toast"), ("Greek yoghurt", "food", "Greek yogurt")],
}
# What the n-gram tagger would mark as worth a keyword
TAGS = pd.DataFrame([
    {"ngram": "300 calories", "llm_category": "number", "keyword": "yes", "reason": "figure"},
    {"ngram": "400 calories", "llm_category": "number", "keyword": "yes", "reason": "figure"},
    {"ngram": "500 calories", "llm_category": "number", "keyword": "yes", "reason": "figure"},
    {"ngram": "high in protein", "llm_category": "framing", "keyword": "yes", "reason": "health claim"},
    {"ngram": "high in fiber", "llm_category": "framing", "keyword": "yes", "reason": "health claim"},
])
PLAN = Plan(prompts=[PROMPT], axes=[
    Axis("Foods named", "names", covers=["food"], varies="Which foods each model suggests."),
    Axis("Calorie figures", "figures", include=["300 calories", "400 calories", "500 calories"],
         varies="Whether an answer gives calories, and how many."),
    Axis("Health framing", "framing", "partial", include=["high in protein", "high in fiber"],
         varies="Whether an answer argues from nutrition."),
], same=[["Greek yogurt", "yogurt"]])


def demo(out: str | Path) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_plan(PLAN, out / "plan.yaml")  # a hand-written plan: run_plan uses it as it stands
    texts = {d: t for d, (_, t) in ANSWERS.items()}
    groups = {d: g for d, (g, _) in ANSWERS.items()}
    entities = {d: [{"surface": s, "category": c, "canonical": k, "role": ""} for s, c, k in v] for d, v in SWEEP.items()}
    run = run_plan([PromptData("breakfast", PROMPT, texts, groups, entities, TAGS)], out,
                   plan_model="unused (the plan exists)", min_docs=1)
    answers = pd.DataFrame({"prompt": PROMPT, "model": list(groups.values()), "text": list(texts.values())})
    page = site.build([site.question_data(out, "breakfast", answers)], out / "site", title="Breakfast Answer Tables",
                      intro="What three models suggest for breakfast.", families=[("Model", "Models")])
    print(run.tables[run.tables.group == "All"][["table", "label", "share"]].to_string(index=False))
    return page


if __name__ == "__main__":
    print(demo(sys.argv[1] if len(sys.argv) > 1 else "vocab_offline_out"))
