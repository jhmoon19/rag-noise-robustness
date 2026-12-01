"""Knowledge bases: text chunks of at most 100 words.

- intro:    "Basic Biology: An Introduction" (the small textbook used in the course lab), 157 chunks
- openstax: OpenStax Biology 2e, full text (CC BY 4.0), 6,871 chunks
- clean:    openstax without end-of-chapter review questions (the knowledge base of stage 2)

    python -m src.knowledge --intro_pdf Basic-Biology-an-introduction.pdf --out data/intro_chunks.jsonl
    python -m src.knowledge --openstax_pdf Biology2e.pdf --out data/openstax_chunks.jsonl

data/openstax_chunks.jsonl in this repository is the output of the second command; PDF text
extraction can differ slightly between pypdf versions.
"""

import argparse
import json
import re
from pathlib import Path

import nltk

INTRO_URL = "https://www.basicbiology.net/wp-content/uploads/edd/2018/05/Basic-Biology-an-introduction.pdf"
OPENSTAX_URL = "https://openstax.org/details/books/biology-2e"


def pack_sentences(sentences, max_words=100, split_long=True):
    """Greedily pack consecutive sentences into chunks of at most max_words words."""
    chunks, cur, n = [], [], 0
    for s in sentences:
        w = len(s.split())
        if split_long and w > max_words:
            if cur:
                chunks.append(" ".join(cur))
                cur, n = [], 0
            words = s.split()
            chunks += [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
            continue
        if n + w <= max_words:
            cur.append(s)
            n += w
        else:
            if cur:
                chunks.append(" ".join(cur))
            cur, n = [s], w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def sentences(text):
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    return nltk.sent_tokenize(re.sub(r"\s+", " ", text).strip())


def intro_chunks(pdf_path):
    from pdfminer.high_level import extract_text
    return pack_sentences(sentences(extract_text(str(pdf_path))), split_long=False)


def openstax_chunks(pdf_path):
    from pypdf import PdfReader
    text = "\n".join(page.extract_text() or "" for page in PdfReader(str(pdf_path)).pages)
    text = re.sub(r"-\n(?=[a-z])", "", text)                       # re-join hyphenated words
    lines = [l for l in text.split("\n")
             if not re.search(r"Access for free at openstax\.org|^\s*\d+\s*$|^\s*Chapter \d+ \|", l)]
    chunks = pack_sentences(sentences("\n".join(lines)))

    def noisy(c):                                                  # index pages and tables
        toks = c.split()
        return len(toks) < 15 or sum(t.strip(",.;").isdigit() for t in toks) / len(toks) > 0.15
    return [c for c in chunks if not noisy(c)]


EXERCISE = re.compile(r"Review Questions|Critical Thinking Questions|Visual Connection Questions|Which of the following", re.I)


def is_exercise(chunk):
    """End-of-chapter questions: three or more option markers (a. b. c.) or a question heading."""
    return len(re.findall(r"(?:^|\s)[a-d]\.\s", chunk)) >= 3 or bool(EXERCISE.search(chunk))


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def load_kb(name, data_dir="data"):
    if name == "intro":
        return load_chunks(Path(data_dir) / "intro_chunks.jsonl")
    chunks = load_chunks(Path(data_dir) / "openstax_chunks.jsonl")
    if name == "openstax":
        return chunks
    if name == "clean":
        return [c for c in chunks if not is_exercise(c)]
    raise ValueError(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--intro_pdf")
    p.add_argument("--openstax_pdf")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if bool(args.intro_pdf) == bool(args.openstax_pdf):
        p.error("give exactly one of --intro_pdf / --openstax_pdf")
    chunks = intro_chunks(args.intro_pdf) if args.intro_pdf else openstax_chunks(args.openstax_pdf)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for i, c in enumerate(chunks):
            f.write(json.dumps({"id": i, "text": c}, ensure_ascii=False) + "\n")
    print(f"{len(chunks)} chunks -> {args.out}")


if __name__ == "__main__":
    main()
