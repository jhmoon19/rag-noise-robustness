"""MMLU high_school_biology (the 310 evaluation questions) and SciQ (RAFT training data)."""

import re

import numpy as np
from datasets import load_dataset

LETTERS = ["A", "B", "C", "D"]


def load_mmlu(subject="high_school_biology", split="test"):
    ds = load_dataset("cais/mmlu", subject, split=split)
    questions = [d["question"].strip() for d in ds]
    choices = [list(d["choices"]) for d in ds]
    gold = np.array([int(d["answer"]) for d in ds])
    return questions, choices, gold


def question_type(question, choices):
    """negation (NOT / EXCEPT / LEAST / FALSE), calculation (3+ numeric options) or other."""
    if re.search(r"\b(NOT|EXCEPT|LEAST|FALSE)\b", question):
        return "negation"
    if sum(bool(re.search(r"\d", c)) for c in choices) >= 3:
        return "calculation"
    return "other"


def trim(text, n_words=120):
    return " ".join(text.split()[:n_words])


def load_sciq(n_train=6000, n_test=300, seed=0):
    """SciQ questions that come with a support paragraph, as shuffled 4-option MCQs.

    Returns (train, test); each item is (question, options, answer_index, support).
    """
    sciq = load_dataset("allenai/sciq")
    rng = np.random.default_rng(seed)
    train = [x for x in sciq["train"].shuffle(seed=seed) if x["support"].strip()][:n_train]
    test = [x for x in sciq["test"] if x["support"].strip()][:n_test]

    def to_mcq(x):
        options = [x["correct_answer"], x["distractor1"], x["distractor2"], x["distractor3"]]
        perm = rng.permutation(4)
        answer = int(np.where(perm == 0)[0][0])
        return x["question"].strip(), [options[p] for p in perm], answer, trim(x["support"])

    return [to_mcq(x) for x in train], [to_mcq(x) for x in test]
