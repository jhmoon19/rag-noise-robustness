"""Tables in results/ from the per-question predictions.

results/qwen/predictions.csv   predicted letter per question for every model and condition, from
                               the saved option probabilities (results/qwen/probs/*.npz) and
                               the ensembles computed from them
results/gpt2/summary.csv       accuracy (Wilson 95% CI) and predicted-letter counts per condition
results/gpt2/paired_tests.csv  exact McNemar tests between conditions
results/qwen/summary.csv       accuracy, share of the most frequent predicted letter and
                               expected calibration error (10 bins)
results/qwen/sciq.csv          SciQ test accuracy (no context / own support paragraph)
results/qwen/flips.csv         every condition vs. no context of the same model: positive flips
                               (wrong -> right), negative flips (right -> wrong), negative-flip
                               rate (NFR, share of all 310 questions), the accuracy if either
                               answer counted (upper bound for any switch between the two) and
                               accuracy changes on questions with / without evidence in the
                               retrieved chunks
results/qwen/paired_tests.csv  McNemar tests with Holm correction over all 54 comparisons and a
                               paired bootstrap 95% interval of the difference

    python -m src.summarize
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .ensemble import all_ensembles

R = Path("results")
LETTERS = ["A", "B", "C", "D"]
RUNS = ["0.5B", "1.5B", "3B", "0.5B-no_context", "0.5B-gold", "0.5B-raft", "1.5B-no_context", "1.5B-raft"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ece(probs, correct, bins=10):
    conf = probs.max(1)
    err = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            err += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return err


def load_probs():
    """run/condition -> (n, 4) option probabilities, ensembles included; and SciQ results."""
    rerank = np.array(json.loads((R / "qwen/retrieval_clean.json").read_text())["rerank_scores"])
    probs, sciq = {}, {}
    for run in RUNS:
        path = R / f"qwen/probs/{run}.npz"
        if not path.exists():
            continue
        z = dict(np.load(path))
        if "sciq_answers" in z:
            sciq[run] = (z.pop("sciq_answers"), z.pop("sciq_none"), z.pop("sciq_gold"))
        z.update(all_ensembles(z, rerank) if "chunk1" in z else {})
        probs.update({f"{run}/{c}": p for c, p in z.items()})
    return probs, sciq


def mcnemar(ca, cb):
    a_only, b_only = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return a_only, b_only, p


def holm(p):
    p = np.asarray(p)
    out, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def accuracy_table(pred):
    gold = pred["gold"]
    rows = []
    for col in pred.columns[2:]:
        k, n = int((pred[col] == gold).sum()), len(gold)
        lo, hi = wilson(k, n)
        counts = pred[col].value_counts()
        row = dict(condition=col, n=n, correct=k, accuracy=round(k / n, 4), ci_low=round(lo, 4), ci_high=round(hi, 4))
        row.update({f"pred_{l}": int(counts.get(l, 0)) for l in LETTERS})
        row["pred_invalid"] = n - sum(row[f"pred_{l}"] for l in LETTERS)
        rows.append(row)
    return pd.DataFrame(rows)


def gpt2():
    pred = pd.read_csv(R / "gpt2/predictions.csv", keep_default_na=False)
    accuracy_table(pred).to_csv(R / "gpt2/summary.csv", index=False)
    pairs = [("generate/none", "generate/none_use_line"), ("generate/none", "generate/retrieved"),
             ("generate/random_s0", "generate/retrieved"), ("generate/retrieved", "generate/gold"),
             ("logprob/none", "logprob/retrieved")]
    pairs += [(f"logprob/random_s{s}", "logprob/retrieved") for s in (0, 1, 2)]
    pairs += [("logprob/retrieved", "logprob/gold")]
    correct = {c: (pred[c] == pred["gold"]).values for c in pred.columns[2:]}
    rows = [dict(a=a, b=b, **dict(zip(["a_only", "b_only", "p_value"], mcnemar(correct[a], correct[b]))))
            for a, b in pairs]
    pd.DataFrame(rows).round(4).to_csv(R / "gpt2/paired_tests.csv", index=False)


def qwen():
    questions = pd.read_csv(R / "qwen/questions.csv")
    probs, sciq = load_probs()
    pred = pd.DataFrame({"idx": questions["idx"], "gold": questions["gold"]})
    for name, p in probs.items():
        pred[name] = [LETTERS[x] for x in p.argmax(1)]
    pred.to_csv(R / "qwen/predictions.csv", index=False)
    gold = pred["gold"].values
    correct = {c: pred[c].values == gold for c in pred.columns[2:]}

    acc = accuracy_table(pred)
    acc.insert(4, "top_letter_share", [round(acc.loc[i, [f"pred_{l}" for l in LETTERS]].max() / acc.loc[i, "n"], 4)
                                       for i in acc.index])
    acc["ece"] = [round(ece(probs[c], correct[c]), 4) for c in acc["condition"]]
    acc.drop(columns=[f"pred_{l}" for l in LETTERS] + ["pred_invalid"]).to_csv(R / "qwen/summary.csv", index=False)

    rows = []
    for run, (answers, p_none, p_gold) in sciq.items():
        for cond, p in [("none", p_none), ("gold_support", p_gold)]:
            c = p.argmax(1) == answers
            rows.append(dict(model=run, condition=cond, n=len(c), accuracy=round(c.mean(), 4), ece=round(ece(p, c), 4)))
    pd.DataFrame(rows).to_csv(R / "qwen/sciq.csv", index=False)

    evidence = questions["evidence_margin"].values > 0
    qtype = questions["type"].values
    runs = list(dict.fromkeys(c.split("/")[0] for c in correct))
    rows = []
    for run in runs:
        c0 = correct[f"{run}/none"]
        for col in [c for c in correct if c.startswith(run + "/") and c != f"{run}/none"]:
            c1 = correct[col]
            row = dict(model=run, condition=col.split("/")[1], acc_none=c0.mean(), acc=c1.mean(),
                       positive_flips=int(np.sum(~c0 & c1)), negative_flips=int(np.sum(c0 & ~c1)),
                       nfr=np.sum(c0 & ~c1) / len(c0), acc_either=np.mean(c0 | c1))
            for mask, name in [(evidence, "evidence"), (~evidence, "no_evidence")]:
                row[f"diff_{name}"] = (c1[mask].mean() - c0[mask].mean()) * 100
            for t in ["negation", "calculation", "other"]:
                row[f"diff_{t}"] = (c1[qtype == t].mean() - c0[qtype == t].mean()) * 100
            rows.append(row)
    pd.DataFrame(rows).round(4).to_csv(R / "qwen/flips.csv", index=False)

    pairs = []
    for m in ["0.5B", "1.5B", "3B"]:
        pairs += [(f"{m}/none", f"{m}/retrieved"), (f"{m}/retrieved_uncleaned", f"{m}/retrieved")]
        pairs += [(f"{m}/random_s{s}", f"{m}/retrieved") for s in (0, 1, 2)]
        pairs += [(f"{m}/none", f"{m}/{e}") for e in ["confidence_switch", "ensemble", "per_doc", "per_doc_weighted"]]
    for m in ["0.5B", "1.5B"]:
        for v in ["no_context", "gold", "raft"]:
            ft = f"{m}-{v}"
            pairs += [(f"{m}/none", f"{ft}/none"), (f"{ft}/none", f"{ft}/retrieved"),
                      (f"{ft}/random_s0", f"{ft}/retrieved"), (f"{m}/retrieved", f"{ft}/retrieved")]
        pairs += [(f"{m}-no_context/retrieved", f"{m}-raft/retrieved"),
                  (f"{m}-no_context/none", f"{m}-raft/per_doc_weighted")]
    pairs += [(f"{m}/retrieved", f"{m}/ensemble") for m in ["0.5B", "1.5B", "3B"]]
    rng = np.random.default_rng(0)
    rows = []
    for a, b in pairs:
        if a not in correct or b not in correct:
            continue
        ca, cb = correct[a], correct[b]
        a_only, b_only, p = mcnemar(ca, cb)
        idx = rng.integers(0, len(ca), size=(2000, len(ca)))
        boot = (cb[idx].mean(1) - ca[idx].mean(1)) * 100
        rows.append(dict(a=a, b=b, a_only=a_only, b_only=b_only, diff_pp=(cb.mean() - ca.mean()) * 100,
                         boot_low=np.percentile(boot, 2.5), boot_high=np.percentile(boot, 97.5), p_value=p))
    tests = pd.DataFrame(rows)
    tests["p_holm"] = holm(tests["p_value"])
    tests.round(4).to_csv(R / "qwen/paired_tests.csv", index=False)


if __name__ == "__main__":
    gpt2()
    qwen()
