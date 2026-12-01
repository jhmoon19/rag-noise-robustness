"""Permutation-averaged option probabilities for chat models (stage 2).

The prompt asks for the option letter. The next-token probabilities of "A".."D" (with and
without a leading space) are read off once per cyclic rotation of the options, mapped back
to the original options and averaged in log space. A model that prefers a position or a
letter regardless of content gets no advantage from it.
"""

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from .data import LETTERS

READ = "Read the multiple-choice question and select the single best option."
USE = "Use the retrieved context when helpful to answer the question."
TAIL = "Answer with the option letter only: A, B, C, or D."


def prompt_text(question, options, context=None):
    if context:
        head = [USE, "Context:\n" + "\n\n".join(f"[{k + 1}] {t}" for k, t in enumerate(context))]
    else:
        head = [READ]
    opts = "\n".join(f"{l}. {o}" for l, o in zip(LETTERS, options))
    return "\n\n".join(head + [question, opts, TAIL])


def render(tok, question, options, context=None):
    return tok.apply_chat_template([{"role": "user", "content": prompt_text(question, options, context)}],
                                   tokenize=False, add_generation_prompt=True)


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"
    tok.truncation_side = "left"
    return tok


def letter_token_ids(tok):
    return [sorted({tok.encode(l, add_special_tokens=False)[0], tok.encode(" " + l, add_special_tokens=False)[0]})
            for l in LETTERS]


def last_logits(model, enc):
    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    with torch.autocast("cuda", dtype=torch.float16, enabled=model.device.type == "cuda"):
        return model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], position_ids=pos).logits[:, -1, :]


@torch.no_grad()
def option_probs(model, tok, questions, choices, contexts, max_length=4000):
    """(n_questions, 4) option probabilities; contexts[i] is a list of passages or None."""
    letter_ids = letter_token_ids(tok)
    out = np.zeros((len(questions), 4), dtype=np.float32)
    for i, (q, opts) in enumerate(zip(questions, choices)):
        perms = [[(j + r) % 4 for j in range(4)] for r in range(4)]
        prompts = [render(tok, q, [opts[p] for p in perm], contexts[i]) for perm in perms]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(model.device)
        logp = F.log_softmax(last_logits(model, enc).float(), dim=-1)
        scores = torch.stack([torch.logsumexp(logp[:, ids], dim=-1) for ids in letter_ids], dim=-1)
        scores = (scores - torch.logsumexp(scores, dim=-1, keepdim=True)).cpu().numpy()
        avg = np.zeros(4)
        for r, perm in enumerate(perms):
            for j, p in enumerate(perm):
                avg[p] += scores[r, j]
        avg = np.exp(avg / 4 - (avg / 4).max())
        out[i] = avg / avg.sum()
    return out
