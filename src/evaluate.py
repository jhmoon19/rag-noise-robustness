"""Stage 2: score a Qwen2.5 model on the 310 questions under every context condition.

- none:                no context
- retrieved:           top-3 chunks of the cleaned OpenStax text (hybrid retrieval + re-ranking)
- retrieved_uncleaned: the same retrieval over OpenStax with the review questions left in
- random_s0/1/2:       3 random chunks of the cleaned text (negative control, three seeds)
- chunk1/2/3:          each retrieved chunk on its own (inputs of the per-document ensembles)

Option probabilities are saved to <out>.npz, one array per condition, so the ensembles in
src/ensemble.py need no further inference. For a LoRA adapter the SciQ test set is scored too.

    python -m src.retrieval --kb clean --out results/qwen/retrieval_clean.json
    python -m src.retrieval --kb openstax --out results/qwen/retrieval_openstax.json
    python -m src.evaluate --model Qwen/Qwen2.5-0.5B-Instruct --out results/qwen/probs/0.5B
    python -m src.evaluate --model Qwen/Qwen2.5-1.5B-Instruct --adapter checkpoints/1.5B-raft \\
        --conditions none retrieved random_s0 chunk1 chunk2 chunk3 --out results/qwen/probs/1.5B-raft
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from .data import load_mmlu, load_sciq
from .knowledge import load_kb
from .scoring import load_tokenizer, option_probs

ALL = ["none", "retrieved", "retrieved_uncleaned", "random_s0", "random_s1", "random_s2", "chunk1", "chunk2", "chunk3"]


def mmlu_contexts(condition, n, results_dir="results/qwen"):
    if condition == "none":
        return [None] * n
    kb = "openstax" if condition == "retrieved_uncleaned" else "clean"
    chunks = load_kb(kb)
    ret = json.loads((Path(results_dir) / f"retrieval_{kb}.json").read_text())
    if condition.startswith("random_s"):
        ids = ret["random"][condition[-1]]
    elif condition.startswith("chunk"):
        ids = [[row[int(condition[-1]) - 1]] for row in ret["ids"]]
    else:
        ids = ret["ids"]
    return [[chunks[j] for j in row] for row in ids]


def load_model(name, adapter=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter")
    p.add_argument("--conditions", nargs="+", default=ALL, choices=ALL)
    p.add_argument("--sciq", action="store_true", help="also score the SciQ test set (on by default with --adapter)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    tok = load_tokenizer(args.model)
    model = load_model(args.model, args.adapter)
    questions, choices, _ = load_mmlu()
    probs = {c: option_probs(model, tok, questions, choices, mmlu_contexts(c, len(questions)))
             for c in args.conditions}

    if args.sciq or args.adapter:
        _, test = load_sciq()
        q, o, _, support = zip(*test)
        probs["sciq_none"] = option_probs(model, tok, q, o, [None] * len(q))
        probs["sciq_gold"] = option_probs(model, tok, q, o, [[s] for s in support])
        probs["sciq_answers"] = np.array([t[2] for t in test])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **probs)


if __name__ == "__main__":
    main()
