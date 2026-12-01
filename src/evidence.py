"""Per-question attributes used to split the flip analysis: question type and whether the
retrieved chunks contain evidence for the correct option.

Evidence margin: for each option, the share of its content words (not in the question) that
appear in the top-3 retrieved chunks; margin = correct option's share minus the best wrong
option's share. A positive margin counts as "evidence". Checked against 30 questions labelled
by reading the chunks (results/labels/openstax_top3_30q.csv): it finds 7 of the 11 questions
with direct evidence, so it is a rough filter.

    python -m src.evidence --out results/qwen/questions.csv
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from .data import LETTERS, load_mmlu, question_type
from .knowledge import load_kb

STOP = set(("the a an of to in and or is are be for on with that this by as at from it its which what into than "
            "then their they them these those can will would most more less").split())


def content_words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOP}


def evidence_margin(question, choices, gold, context):
    ctx, q = content_words(" ".join(context)), content_words(question)
    share = []
    for option in choices:
        words = content_words(option) - q
        share.append(len(words & ctx) / max(1, len(words)))
    return share[gold] - max(s for j, s in enumerate(share) if j != gold)


def margins(kb, questions, choices, gold, results_dir="results/qwen"):
    chunks = load_kb(kb)
    ret = json.loads((Path(results_dir) / f"retrieval_{kb}.json").read_text())
    return [evidence_margin(q, c, g, [chunks[j] for j in ids])
            for q, c, g, ids in zip(questions, choices, gold, ret["ids"])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    questions, choices, gold = load_mmlu()
    ret = json.loads(Path("results/qwen/retrieval_clean.json").read_text())
    df = pd.DataFrame({"idx": range(len(questions)), "gold": [LETTERS[g] for g in gold],
                       "type": [question_type(q, c) for q, c in zip(questions, choices)],
                       "evidence_margin": margins("clean", questions, choices, gold),
                       "evidence_margin_uncleaned": margins("openstax", questions, choices, gold),
                       "rerank_top1": [s[0] for s in ret["rerank_scores"]]})
    df.round(4).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
