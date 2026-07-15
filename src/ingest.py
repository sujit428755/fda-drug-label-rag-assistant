"""
Ingestion pipeline for the FDA Drug Label RAG Assistant.

Reads structured markdown drug labels (data/raw_labels/*.md), chunks each
document by section (## headers), and builds a TF-IDF vector index over the
chunks. TF-IDF + cosine similarity is a deliberate, defensible embedding
choice here: it requires no external model downloads, runs fully offline,
and is easy to explain/defend in an interview ("why not sentence-transformers?").

Swap-in path for production (documented in README):
  - Replace TfidfVectorizer with sentence-transformers embeddings (e.g.
    'all-MiniLM-L6-v2') or Azure OpenAI's text-embedding-3-small, and swap
    the in-memory matrix for a real vector DB (Chroma, FAISS, or Azure AI
    Search) once you have network access to pull model weights / call the
    embedding API. The retrieval interface (retrieve.py) is written so that
    swap only touches this file.
"""
import json
import pickle
import re
from dataclasses import dataclass, asdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_labels"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class Chunk:
    chunk_id: str
    drug: str
    section: str
    text: str
    source_url: str


def parse_drug_file(path: Path) -> list[Chunk]:
    """Split a drug label markdown file into per-section chunks."""
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    # Drug display name = first level-1 header
    drug_name = path.stem
    for line in lines:
        if line.startswith("# "):
            drug_name = line[2:].strip()
            break

    # Source URL, if present
    source_url = ""
    for line in lines:
        if line.startswith("URL:"):
            source_url = line.replace("URL:", "").strip()
            break

    # Split on level-2 headers ("## SECTION NAME")
    sections: list[tuple[str, list[str]]] = []
    current_title = "OVERVIEW"
    current_body: list[str] = []
    for line in lines:
        m = re.match(r"^##\s+(.*)$", line)
        if m:
            if current_body:
                sections.append((current_title, current_body))
            current_title = m.group(1).strip()
            current_body = []
        else:
            current_body.append(line)
    if current_body:
        sections.append((current_title, current_body))

    chunks = []
    for i, (title, body) in enumerate(sections):
        text = "\n".join(body).strip()
        if not text or len(text) < 20:
            continue
        chunk_id = f"{path.stem}::{i}::{re.sub(r'[^a-zA-Z0-9]+', '_', title)[:40]}"
        chunks.append(Chunk(
            chunk_id=chunk_id,
            drug=drug_name,
            section=title,
            text=text,
            source_url=source_url,
        ))
    return chunks


def build_index():
    all_chunks: list[Chunk] = []
    for path in sorted(RAW_DIR.glob("*.md")):
        all_chunks.extend(parse_drug_file(path))

    if not all_chunks:
        raise RuntimeError(f"No chunks found in {RAW_DIR}. Did ingestion find any .md files?")

    # Use a short canonical name (first word/token of the drug title) rather
    # than the full descriptive title in the vectorized text. Repeating a
    # long shared phrase like "Statin (HMG-CoA Reductase Inhibitor)" across
    # every chunk of a drug dilutes TF-IDF's ability to discriminate between
    # drugs on the actual clinical content -- a real retrieval-quality bug
    # caught during testing, not a theoretical one.
    def short_name(full_title: str) -> str:
        return full_title.split(" - ")[0].split(" (")[0].strip()

    corpus_texts = [
        f"{short_name(c.drug)} {c.section}\n{c.text}" for c in all_chunks
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(corpus_texts)

    # Persist vectorizer, matrix, and chunk metadata
    with open(PROCESSED_DIR / "vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(PROCESSED_DIR / "matrix.pkl", "wb") as f:
        pickle.dump(matrix, f)
    with open(PROCESSED_DIR / "chunks.json", "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in all_chunks], f, indent=2)

    print(f"Indexed {len(all_chunks)} chunks from {len(list(RAW_DIR.glob('*.md')))} drug labels.")
    drugs = sorted(set(c.drug for c in all_chunks))
    for d in drugs:
        n = sum(1 for c in all_chunks if c.drug == d)
        print(f"  - {d}: {n} chunks")


if __name__ == "__main__":
    build_index()
