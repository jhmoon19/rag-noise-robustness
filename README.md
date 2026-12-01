# When Retrieval Hurts: RAG Failure Analysis on MMLU Biology

Adding textbook retrieval to small language models on MMLU high-school biology (310 questions)
makes them worse as often as it makes them better. This repository separates the causes with
positive and negative controls, shows that the remaining problem is *negative flips* (questions
the model answered correctly without context and gets wrong with it), and reduces them.

| Qwen2.5-Instruct | No context | RAG (top-3) | RAG + no-context ensemble | Negative-flip rate: RAG → ensemble |
|---|---|---|---|---|
| 0.5B | 48.4% | 52.6% | **52.9%** | 9.0% → **3.9%** |
| 1.5B | 75.8% | 71.9% | **76.8%** | 9.7% → **2.3%** |
| 3B | 79.7% | 78.7% | **82.3%** | 7.4% → **1.9%** |

Averaging the answer distributions with and without context needs no training or tuning and
is never worse than answering without retrieval. RAFT-style fine-tuning of the 1.5B model on
SciQ gives a similar result (RAG 76.1%, negative-flip rate 2.6%). With 310 questions the
differences are 1–5 points; none survives Holm correction over the 54 comparisons made, so
they are reported as a consistent direction, not as significant gains.

This started from the four weekly labs of Advanced Topics in NLP (University of Edinburgh,
2026): evaluating GPT-2 on MMLU, building a vector index from a PDF, encoder-based QA and a
basic RAG pipeline. All experiments here were designed and run after the course. The lab
notebooks and their solutions are not included.

## Stage 1: why the lab RAG pipeline fails (GPT-2)

Retrieval over the course textbook (*Basic Biology: An Introduction*, 157 chunks; MiniLM
top-3) lowered the accuracy of the lab's instruction-tuned GPT-2 from 23.9% to 17.1%, below
the 31.6% of always answering "D". Four contexts (none, retrieved, random chunks as a negative
control, the correct option's text as a positive control) were crossed with two ways of
answering (`src/gpt2_diagnosis.py`):

| Accuracy | None | Retrieved | Random | Correct option text |
|---|---|---|---|---|
| Generate the letter (GPT-2-instruct) | 23.9% | 17.1% | 17.7% | 19.7% |
| Option log-probability (GPT-2) | 27.4% | 27.1% | 28.1–29.4% (3 seeds) | **47.7%** |

**Cause 1: letter bias in generation.** With any context the generator answers "A" almost
regardless of content (308/310 questions with retrieved chunks, 310/310 with random ones), and
with the correct answer in the context it still scores only 19.7%. Changing only the first
line of the instruction, with no context, moves its favourite letter from C (205/310) to A
(218/310).

**Cause 2: the knowledge base does not cover the questions.** Scoring by option
log-probability removes the letter bias, and the positive control shows that this scorer does
use the context (47.7% vs. 27.1%, p < 0.001). Yet retrieved chunks are no better than random
ones (all p ≥ 0.14). Reading the top-3 chunks for 30 random questions: direct evidence for 2,
partial for 7, none for 21; topics such as Barr bodies, snRNPs and Hardy-Weinberg are not in
the textbook at all.

## Stage 2: fixing both and testing larger models (Qwen2.5)

- **Scoring** (`src/scoring.py`): the probabilities of the letters A–D are read once for each
  of the four cyclic orders of the options and averaged per option, so a position or letter
  preference cannot help. The most frequent predicted letter is at most 30% of answers.
- **Knowledge base** (`src/knowledge.py`): OpenStax *Biology 2e*, full text in chunks of at most
  100 words (6,871 chunks), without end-of-chapter review questions (6,312).
- **Retrieval** (`src/retrieval.py`): bge-base and BM25 fused by reciprocal rank, top 20
  re-ranked by a cross-encoder, top 3 given to the model.
- **Models**: Qwen2.5-0.5B, 1.5B and 3B-Instruct. Controls: no context and three random draws.

| Qwen2.5-Instruct | No context | Retrieved | Random (3 seeds) | Positive flips | Negative flips |
|---|---|---|---|---|---|
| 0.5B | 48.4% | 52.6% | 44.5–46.1% | 41 | 28 |
| 1.5B | 75.8% | 71.9% | 70.0–71.9% | 18 | 30 |
| 3B | 79.7% | 78.7% | 72.6–74.5% | 20 | 23 |

Positive flip: wrong without context, right with it. Negative flip: the reverse.

- **The retrieved content is used.** For 0.5B and 3B, retrieved chunks beat random chunks with
  all three seeds (+4 to +8 points).
- **It breaks as many answers as it fixes.** Negative flips cancel the gains; the 1.5B and 3B
  models end up below their no-context accuracy.
- **Gains come from the questions the knowledge base covers.** For 22% of the questions the
  retrieved chunks contain more words of the correct option than of any wrong option
  (`src/evidence.py`). On these, retrieval adds 13.2 points for 0.5B; on the rest, 1.7 points.
  The 3B model already answers 87% of these questions without retrieval, so it gains little.
- **The bottleneck is context without evidence pulling the model away from answers it already
  knows.** Picking the better of the two answers per question would give 61.6 / 81.6 / 86.1%.

## Reducing negative flips

**RAG + no-context ensemble** (`src/ensemble.py`): answer twice, with and without the
retrieved chunks, and average the two option distributions.

| | 0.5B | 1.5B | 3B |
|---|---|---|---|
| No context | 48.4% | 75.8% | 79.7% |
| RAG | 52.6% | 71.9% | 78.7% |
| RAG + no-context ensemble | 52.9% | 76.8% | 82.3% |
| Negative-flip rate, RAG → ensemble | 9.0% → 3.9% | 9.7% → 2.3% | 7.4% → 1.9% |

Against plain RAG the ensemble gains +4.8 points for 1.5B (p = 0.01) and +3.5 for 3B
(p = 0.03), before correction.

**RAFT-style fine-tuning** (`src/raft.py`): LoRA (r = 16, all linear layers, one epoch) on
6,000 SciQ questions, a dataset separate from MMLU. The context mixes the question's own
support paragraph with distractors (35%), OpenStax chunks retrieved for the question (25%),
distractors only (20%) and no context (20%), so the model learns to use evidence and to ignore
passages without it. A control is trained on the same questions without any context.

| Qwen2.5-1.5B | No context | RAG | Random | Negative-flip rate with RAG |
|---|---|---|---|---|
| Base model | 75.8% | 71.9% | 71.9% | 9.7% |
| Fine-tuned without context (control) | 73.5% | 73.5% | 73.2% | 6.1% |
| RAFT | 74.8% | **76.1%** | 75.2% | **2.6%** |

Part of the gain comes from multiple-choice practice alone: the control also loses less from
random chunks. RAFT's own contribution is +2.6 points with retrieval over the control
(p = 0.23) and a lower negative-flip rate (2.6% vs. 6.1%). Training the 0.5B model with the
correct support paragraph always present lowers its accuracy in every condition (no context
45.5%, RAG 49.7%, random 42.9%) and makes it overconfident (expected calibration error
0.27–0.29 vs. 0.12–0.16 for the base model), the same direction as reported in the RAFT paper.

## What did not help

Each tried on the same 310 questions; numbers in `results/other_attempts.csv` and
`results/qwen/summary.csv`.

| Attempt | Result |
|---|---|
| Other knowledge bases (MiniLM top-3): intro textbook / OpenStax chapter summaries / full text | 0.5B: 43.9 / 53.2 / 52.6%; no gain for 1.5B and 3B |
| Other retrievers on the full text (0.5B): MiniLM, bge, BM25, bge + BM25, + re-ranking | 49.7–52.9%, no clear winner |
| Selective retrieval: context only above a re-ranker score threshold chosen on MMLU college biology | 50.3 / 76.1 / 79.4% (0.5B / 1.5B / 3B), below the ensemble |
| Retrieve-then-verify: NLI cross-encoder (entailment − contradiction) with retrieved evidence per option | 40.3% vs. 39.4% without evidence |
| Other ensembles: keep the more confident answer; average over each retrieved chunk read separately (equal or re-ranker weights) | Confidence: 52.6 / 76.5 / 82.3%, same as the average; per-chunk: 2–3 points lower for 1.5B and 3B |
| Removing review questions from the knowledge base | −1.0 to +1.6 points |

## Limitations

- 310 questions: a 95% interval is about ±5 points, and no difference survives Holm correction
  (the smallest corrected p-value is 0.08, 0.5B retrieved vs. random).
- One training seed per fine-tuned model.
- The evidence split uses a word-overlap rule. On the 30 hand-checked questions it flags 7 of
  the 11 with direct evidence (`results/labels/`).
- Conditions chosen on the test set (for example the best single chunk) are not reported as
  results.

## Repository layout

```
src/data.py            MMLU and SciQ loading
src/knowledge.py       PDF -> chunks, review-question filter
src/retrieval.py       MiniLM retriever (stage 1), hybrid + re-ranking retriever, random contexts
src/gpt2_diagnosis.py  stage 1: generation vs. log-probability x four contexts
src/scoring.py         permutation-averaged option probabilities
src/evaluate.py        stage 2: every context condition for one model (or LoRA adapter)
src/ensemble.py        RAG + no-context ensemble and the other combinations
src/raft.py            RAFT and control fine-tuning on SciQ
src/evidence.py        question type and evidence margin per question
src/summarize.py       all tables in results/
data/                  OpenStax Biology 2e chunks (CC BY 4.0)
results/gpt2/          stage 1 predictions, accuracy, paired tests
results/qwen/          stage 2 option probabilities (probs/), retrieved chunk ids, predictions,
                       accuracy, flips, paired tests, SciQ accuracy, training loss
results/labels/        hand-checked evidence for the top-3 chunks of 30 questions
results/other_attempts.csv
```

## Quick start

```bash
pip install -r requirements.txt

# stage 1 (download link of the textbook PDF in src/knowledge.py)
python -m src.knowledge --intro_pdf Basic-Biology-an-introduction.pdf --out data/intro_chunks.jsonl
python -m src.gpt2_diagnosis --out results/gpt2/predictions.csv

# stage 2
python -m src.retrieval --kb clean --out results/qwen/retrieval_clean.json
python -m src.retrieval --kb openstax --out results/qwen/retrieval_openstax.json
python -m src.evaluate --model Qwen/Qwen2.5-1.5B-Instruct --sciq --out results/qwen/probs/1.5B
python -m src.raft --model Qwen/Qwen2.5-1.5B-Instruct --variant raft --out checkpoints/1.5B-raft \
    --batch_size 2 --grad_accum 4
python -m src.evaluate --model Qwen/Qwen2.5-1.5B-Instruct --adapter checkpoints/1.5B-raft \
    --conditions none retrieved random_s0 chunk1 chunk2 chunk3 --out results/qwen/probs/1.5B-raft
python -m src.evidence --out results/qwen/questions.csv
python -m src.summarize
```

The commands show the 1.5B model; the others take a different `--model`, and the other
fine-tuning variants `--variant no_context` or `--variant gold` (the 0.5B runs used the default
`--batch_size 4 --grad_accum 2`). Outputs overwrite the files in `results/`, so a rerun can be
compared with `git diff`. `python -m src.summarize` on its own rebuilds every table in
`results/` from the saved option probabilities and predictions, without a GPU.

All runs used one Colab T4 GPU: stage 1 takes about 30 minutes, stage 2 (three models and five
fine-tuning runs) about 2.5 hours.

The OpenStax chunks are from *Biology 2e* by Mary Ann Clark, Matthew Douglas and Jung Choi,
OpenStax, licensed under CC BY 4.0 (https://openstax.org/details/books/biology-2e).
