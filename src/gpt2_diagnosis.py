"""Stage 1: why the course-lab RAG pipeline makes GPT-2 worse.

Two ways of answering, crossed with the context given before the question:

- generate: GPT-2-instruct (vicgalle/gpt2-open-instruct-v1) writes the option letter
  (greedy, 5 new tokens; the first upper-case A-D in the output is the answer)
- logprob:  GPT-2 picks the option whose tokens have the highest mean log-probability
  after "Answer:" (no letter is produced, so letter preferences cannot interfere)

- none:      no context
- retrieved: top-3 chunks of the intro textbook (all-MiniLM-L6-v2, as in the lab)
- random:    3 random chunks of the same textbook (negative control; seeds 0, 1, 2)
- gold:      the text of the correct option (positive control: an answer is in the context)

    python -m src.gpt2_diagnosis --out results/gpt2/predictions.csv
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import LETTERS, load_mmlu
from .knowledge import load_kb
from .retrieval import DenseRetriever, random_contexts

READ = "Read the multiple-choice question and select the single best option."
USE = "Use the retrieved context when helpful to answer the question."
TAIL = "Return only the option letter: A, B, C, or D."


def options(choices):
    return "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, choices))


def instruct_prompt(question, choices, context=None, first_line=None):
    """Alpaca-style prompt of the course lab; context goes after the options."""
    first = first_line or (USE if context else READ)
    body = f"{first}\n\n{question}\n\n{options(choices)}\n\n"
    if context:
        body += "Retrieved context:\n" + "\n\n".join(f"Context {i + 1}: {t}" for i, t in enumerate(context)) + "\n\n"
    return ("Below is an instruction that describes a task. Write a response that appropriately "
            f"completes the request.\n\n### Instruction:\n{body}{TAIL}\n\n### Response:\n")


def answer_letter(text):
    m = re.search(r"\b([ABCD])\b", text)      # case-sensitive: the article "a" is not option A
    return LETTERS.index(m.group(1)) if m else -1


@torch.no_grad()
def generate_letter(model, tok, prompt, max_new_tokens=5):
    enc = tok(prompt, return_tensors="pt", truncation=True,
              max_length=model.config.n_positions - max_new_tokens).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    return answer_letter(tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))


def logprob_prompt(question, choices, context=None):
    body = f"{question}\n\n" + options(choices) + "\n\nAnswer:"
    return f"Context: {chr(10).join(context)}\n\n{body}" if context else body


@torch.no_grad()
def best_option(model, tok, prompt, choices):
    """Option with the highest mean token log-probability; the prompt is cut from the left if too long."""
    dev = model.device
    opts = [tok(c, add_special_tokens=False, return_tensors="pt").input_ids[0].to(dev) for c in choices]
    longest = max(len(o) for o in opts)
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids[0].to(dev)
    ids = ids[-(model.config.n_positions - longest):]
    seqs = [torch.cat([ids, o]) for o in opts]
    lens = torch.tensor([len(s) for s in seqs], device=dev)
    batch = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=tok.pad_token_id)
    mask = (torch.arange(batch.shape[1], device=dev)[None] < lens[:, None]).long()
    logp = F.log_softmax(model(input_ids=batch, attention_mask=mask).logits.float()[:, :-1], dim=-1)
    token_lp = logp.gather(-1, batch[:, 1:, None]).squeeze(-1)[:, len(ids) - 1:]
    olen = torch.tensor([len(o) for o in opts], device=dev)
    keep = (torch.arange(token_lp.shape[1], device=dev)[None] < olen[:, None]).float()
    return int(((token_lp * keep).sum(-1) / olen).argmax())


def load(name, device, half=False):
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.truncation_side = "left"
    dtype = torch.float16 if half and device == "cuda" else torch.float32
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval(), tok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--generator", default="vicgalle/gpt2-open-instruct-v1")
    p.add_argument("--scorer", default="gpt2")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    questions, choices, gold = load_mmlu()
    chunks = load_kb("intro")
    retriever = DenseRetriever(chunks, device=device)
    n = len(questions)
    contexts = {"none": [None] * n,
                "retrieved": [[chunks[j] for j in retriever.search(q)] for q in questions],
                "gold": [[c[g]] for c, g in zip(choices, gold)]}
    for s in (0, 1, 2):
        contexts[f"random_s{s}"] = [[chunks[j] for j in ids] for ids in random_contexts(len(chunks), n, s)]

    preds = {}
    model, tok = load(args.generator, device)
    gen = {"generate/none": ("none", None), "generate/none_use_line": ("none", USE),
           "generate/retrieved": ("retrieved", None), "generate/random_s0": ("random_s0", None),
           "generate/gold": ("gold", USE)}
    for name, (ctx, first) in gen.items():
        preds[name] = [generate_letter(model, tok, instruct_prompt(q, c, x, first))
                       for q, c, x in zip(questions, choices, contexts[ctx])]
    del model

    model, tok = load(args.scorer, device, half=True)
    for ctx in ["none", "retrieved", "random_s0", "random_s1", "random_s2", "gold"]:
        preds[f"logprob/{ctx}"] = [best_option(model, tok, logprob_prompt(q, c, x), c)
                                   for q, c, x in zip(questions, choices, contexts[ctx])]

    df = pd.DataFrame({"idx": range(n), "gold": [LETTERS[g] for g in gold]})
    for name, pr in preds.items():
        df[name] = [LETTERS[x] if x >= 0 else "" for x in pr]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
