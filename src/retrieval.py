"""Retrievers and the random-context control.

- dense:  all-MiniLM-L6-v2 cosine similarity (the course lab's retriever; stage 1)
- hybrid: bge-base-en-v1.5 and BM25 fused by reciprocal rank, top 20 re-ranked by
          cross-encoder/ms-marco-MiniLM-L-6-v2, top 3 kept (stage 2)

    python -m src.retrieval --kb clean --out results/qwen/retrieval_clean.json
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

BGE_QUERY = "Represent this sentence for searching relevant passages: "


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class DenseRetriever:
    def __init__(self, chunks, model="all-MiniLM-L6-v2", device=None):
        from sentence_transformers import SentenceTransformer
        self.encoder = SentenceTransformer(model, device=device)
        self.emb = self.encode(chunks, batch_size=64)

    def encode(self, texts, batch_size=32):
        return self.encoder.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                   normalize_embeddings=True, show_progress_bar=False)

    def search(self, query, k=3):
        sims = self.emb @ self.encode([query])[0]
        return [int(i) for i in np.argsort(sims)[-k:][::-1]]


class HybridRetriever:
    def __init__(self, chunks, device=None):
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer
        self.chunks = chunks
        self.bge = SentenceTransformer("BAAI/bge-base-en-v1.5", device=device)
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device)
        self.emb = self.encode(chunks)
        self.bm25 = BM25Okapi([tokenize(c) for c in chunks])

    def encode(self, texts, prefix=""):
        return self.bge.encode([prefix + t for t in texts], batch_size=64, convert_to_numpy=True,
                               normalize_embeddings=True, show_progress_bar=False)

    def candidates(self, queries, n_cand=50, n_keep=20):
        """Reciprocal-rank fusion (k = 60) of the dense and BM25 top-50 lists."""
        dense = np.argsort(-(self.encode(queries, BGE_QUERY) @ self.emb.T), axis=1)[:, :n_cand]
        fused = []
        for qi, q in enumerate(queries):
            sparse = np.argsort(-self.bm25.get_scores(tokenize(q)))[:n_cand]
            score = {}
            for ranking in (dense[qi], sparse):
                for r, j in enumerate(ranking):
                    score[j] = score.get(j, 0) + 1 / (61 + r)
            fused.append([j for j, _ in sorted(score.items(), key=lambda x: -x[1])][:n_keep])
        return fused

    def search(self, queries, k=3):
        """Top-k chunk ids per query and their re-ranker scores."""
        cand = self.candidates(queries)
        n = len(cand[0])
        scores = self.reranker.predict([(q, self.chunks[j]) for q, c in zip(queries, cand) for j in c],
                                       batch_size=128, show_progress_bar=False).reshape(len(queries), n)
        order = np.argsort(-scores, axis=1)[:, :k]
        ids = np.array([[cand[i][o] for o in order[i]] for i in range(len(queries))])
        return ids, np.take_along_axis(scores, order, axis=1)


def random_contexts(n_chunks, n_questions, seed, k=3):
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(n_chunks, size=k, replace=False) for _ in range(n_questions)])


def main():
    from .data import load_mmlu
    from .knowledge import load_kb
    p = argparse.ArgumentParser()
    p.add_argument("--kb", choices=["openstax", "clean"], default="clean")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    questions, _, _ = load_mmlu()
    chunks = load_kb(args.kb)
    ids, scores = HybridRetriever(chunks).search(questions)
    out = {"kb": args.kb, "ids": ids.tolist(), "rerank_scores": scores.round(6).tolist(),
           "random": {s: random_contexts(len(chunks), len(questions), s).tolist() for s in (0, 1, 2)}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
