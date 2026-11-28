import json
import random
import re
from pathlib import Path

from ml.data_pipeline import SEED

KNOWLEDGE_DIR = Path("base_conhecimento")
METADATA_FILE = "metadata.json"


def load_metadata(knowledge_dir=KNOWLEDGE_DIR):
    """Load source and license metadata for all public knowledge-base documents."""
    meta_path = Path(knowledge_dir) / METADATA_FILE
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_corpus_documents(knowledge_dir=KNOWLEDGE_DIR):
    """Load all public corpus documents paired with their source and license metadata."""
    base_dir = Path(knowledge_dir)
    metadata = load_metadata(base_dir)
    documents = []

    for entry in metadata:
        doc_path = base_dir / entry["filename"]
        text = doc_path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Document is empty: {doc_path}")
        documents.append({**entry, "path": str(doc_path), "text": text})

    return documents


def extract_sentences(text):
    """Extract clean natural-language sentences from a plain-text document."""
    paragraphs = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Skip plain-text headings that do not end with sentence punctuation.
        if line[-1] not in ".!?":
            continue
        paragraphs.append(line)

    sentences = []
    for block in paragraphs:
        # Split on sentence-ending punctuation, avoiding single-letter initials (R., U.S.).
        parts = re.split(r"(?<!\b[A-Z]\.)(?<=[.!?])\s+(?=[A-Z0-9])", block)
        for part in parts:
            s = part.strip()
            if len(s.split()) >= 4:
                sentences.append(s)
    return sentences


def split_corpus_train_val(documents, val_ratio=0.2, random_state=SEED):
    """Split corpus sentences deterministically into train and validation subsets."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be strictly between 0.0 and 1.0.")

    all_sentences = []
    for doc in documents:
        for sent in extract_sentences(doc["text"]):
            all_sentences.append({"doc_id": doc["id"], "text": sent})

    rng = random.Random(random_state)
    indices = list(range(len(all_sentences)))
    rng.shuffle(indices)

    val_count = max(1, int(round(len(all_sentences) * val_ratio)))
    val_idx = set(indices[:val_count])

    train_sentences = [all_sentences[i]["text"] for i in range(len(all_sentences)) if i not in val_idx]
    val_sentences = [all_sentences[i]["text"] for i in range(len(all_sentences)) if i in val_idx]
    return train_sentences, val_sentences


def summarize_corpus(documents, train_sentences, val_sentences):
    """Print source attribution, licenses, and train/validation corpus statistics."""
    print(f"Loaded {len(documents)} public documents from '{KNOWLEDGE_DIR}/':\n")
    for doc in documents:
        word_count = len(doc["text"].split())
        sent_count = len(extract_sentences(doc["text"]))
        print(
            f"- [{doc['id']}] {doc['filename']} | {word_count} words | "
            f"{sent_count} sentences\n"
            f"  Source:  {doc['source_name']} ({doc['source_url']})\n"
            f"  License: {doc['license']}"
        )

    train_words = sum(len(s.split()) for s in train_sentences)
    val_words = sum(len(s.split()) for s in val_sentences)
    print("\n=== Corpus Train / Validation Split ===")
    print(f"Train sentences:      {len(train_sentences)} ({train_words} words)")
    print(f"Validation sentences: {len(val_sentences)} ({val_words} words)")


def main():
    documents = load_corpus_documents()
    train_sents, val_sents = split_corpus_train_val(documents)
    summarize_corpus(documents, train_sents, val_sents)


if __name__ == "__main__":
    main()
