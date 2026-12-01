"""Combining the no-context and retrieved-context answers without any training or tuning.

- ensemble:          mean of the two option distributions (the method reported in the README)
- confidence_switch: take whichever of the two is more confident
- per_doc:           mean of {no context, chunk 1, chunk 2, chunk 3}, each chunk read on its own
- per_doc_weighted:  as per_doc, weighted by softmax(re-ranker score / 2) with weight exp(0) for
                     no context (REPLUG-style); the temperature and the 0 were fixed beforehand
"""

import numpy as np


def ensemble(p_none, p_ret):
    return (p_none + p_ret) / 2


def confidence_switch(p_none, p_ret):
    return np.where((p_ret.max(1) > p_none.max(1))[:, None], p_ret, p_none)


def per_doc(p_none, p_chunks):
    return (p_none + sum(p_chunks)) / (1 + len(p_chunks))


def per_doc_weighted(p_none, p_chunks, rerank_scores, temperature=2.0):
    w = np.exp(np.concatenate([np.zeros((len(p_none), 1)), np.asarray(rerank_scores) / temperature], axis=1))
    w /= w.sum(1, keepdims=True)
    return w[:, :1] * p_none + sum(w[:, k + 1:k + 2] * p for k, p in enumerate(p_chunks))


def all_ensembles(probs, rerank_scores):
    """probs: condition -> (n, 4) array with none, retrieved, chunk1..3."""
    p0, pr = probs["none"], probs["retrieved"]
    out = {"ensemble": ensemble(p0, pr), "confidence_switch": confidence_switch(p0, pr)}
    chunks = [probs.get(f"chunk{k}") for k in (1, 2, 3)]
    if all(c is not None for c in chunks):
        out["per_doc"] = per_doc(p0, chunks)
        out["per_doc_weighted"] = per_doc_weighted(p0, chunks, rerank_scores)
    return out
