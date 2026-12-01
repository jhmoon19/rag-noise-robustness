"""RAFT-style LoRA fine-tuning on SciQ (Zhang et al., 2024), with two controls.

The same 6,000 SciQ questions are used for every variant; only the context differs:

- no_context: no context (control: gains from multiple-choice practice alone)
- gold:       the question's support paragraph + 2 support paragraphs of other questions
- raft:       35% gold + 2 distractors / 25% top-3 cleaned OpenStax chunks (bge) /
              20% 3 distractors only / 20% no context

LoRA r = 16 on every linear layer, one epoch, loss on the answer-letter token only.

    python -m src.raft --model Qwen/Qwen2.5-1.5B-Instruct --variant raft --out checkpoints/1.5B-raft \\
        --batch_size 2 --grad_accum 4
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from .data import LETTERS, load_sciq, trim
from .knowledge import load_kb
from .scoring import last_logits, load_tokenizer, render


def retrieved_openstax(questions, k=3):
    from sentence_transformers import SentenceTransformer
    from .retrieval import BGE_QUERY
    chunks = load_kb("clean")
    bge = SentenceTransformer("BAAI/bge-base-en-v1.5")
    encode = lambda texts: bge.encode(texts, batch_size=64, convert_to_numpy=True,
                                      normalize_embeddings=True, show_progress_bar=False)
    sims = encode([BGE_QUERY + q for q in questions]) @ encode(chunks).T
    return [[trim(chunks[j]) for j in row] for row in np.argsort(-sims, axis=1)[:, :k]]


def train_contexts(train, variant, seed=1):
    rng = np.random.default_rng(seed)
    support = [s for *_, s in train]
    openstax = retrieved_openstax([q for q, *_ in train]) if variant == "raft" else None
    out = []
    for i in range(len(train)):
        others = [support[j] for j in rng.choice(len(train), size=3, replace=False) if j != i][:3]
        if variant == "no_context":
            out.append(None)
            continue
        if variant == "gold":
            ctx = [support[i]] + others[:2]
            rng.shuffle(ctx)
            out.append(ctx)
            continue
        u = rng.random()
        if u < 0.35:
            ctx = [support[i]] + others[:2]
            rng.shuffle(ctx)
            out.append(ctx)
        elif u < 0.60:
            out.append(openstax[i])
        elif u < 0.80:
            out.append(others[:3])
        else:
            out.append(None)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--variant", choices=["no_context", "gold", "raft"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max_length", type=int, default=768)
    args = p.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train, _ = load_sciq()
    tok = load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))

    target = [tok.encode(l, add_special_tokens=False)[0] for l in LETTERS]
    data = [(render(tok, q, o, c), a) for (q, o, a, _), c in zip(train, train_contexts(train, args.variant))]
    opt = torch.optim.AdamW([w for w in model.parameters() if w.requires_grad], lr=args.lr, weight_decay=0.0)
    n_steps = math.ceil(len(data) / (args.batch_size * args.grad_accum))
    warmup = max(1, int(0.03 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, 1 - s / n_steps))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    model.train()
    losses = []
    for step, b in enumerate(range(0, len(data), args.batch_size)):
        batch = data[b:b + args.batch_size]
        enc = tok([x for x, _ in batch], return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_length).to(device)
        labels = torch.tensor([target[a] for _, a in batch], device=device)
        loss = F.cross_entropy(last_logits(model, enc).float(), labels) / args.grad_accum
        scaler.scale(loss).backward()
        losses.append(loss.item() * args.grad_accum)
        if (step + 1) % args.grad_accum == 0 or b + args.batch_size >= len(data):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()

    out = Path(args.out)
    model.save_pretrained(str(out))
    (out / "loss.json").write_text(json.dumps({"first_50": float(np.mean(losses[:50])),
                                               "last_50": float(np.mean(losses[-50:]))}))


if __name__ == "__main__":
    main()
