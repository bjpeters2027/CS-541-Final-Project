"""Build frozen Word2Vec + BERT embeddings for every class label across all splits.

Both embedding models stay frozen for the rest of the project. Training loads
the resulting label_embeddings.npz lookup table and orders its vectors to match
data.seen_classes; no manual .pt conversion is needed.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import BERT_MODEL_NAME, BERT_TEMPLATE, EMBEDDINGS_DIR, SPLITS_DIR, WORD2VEC_MODEL_NAME


WORD2VEC_TEXT_OVERRIDES = {
    "coucal": "ground cuckoo",
    "jacamar": "iridescent tropical bird",
    "kuvasz": "Hungarian sheepdog",
    "EntleBucher": "Swiss cattle dog",
    "cuirass": "steel body armor",
    "pickelhaube": "spiked helmet",
    "agaric": "gilled mushroom",
    "gyromitra": "false morel",
    "limpkin": "wading bird",
    "dowitcher": "long-billed shorebird",
    "groenendael": "Belgian sheepdog",
    "Sayornis": "tyrant flycatcher",
}


def load_all_labels() -> dict[str, list[str]]:
    """Collect every split's labels and alternative ImageNet names."""
    labels: dict[str, list[str]] = {}
    for path in sorted(SPLITS_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        classes = data["classes"] if isinstance(data, dict) and "classes" in data else data
        for c in classes:
            alternatives = labels.setdefault(c["class_name"], [])
            for synonym in (c.get("synonyms") or "").split(","):
                synonym = synonym.strip()
                if synonym and synonym not in alternatives:
                    alternatives.append(synonym)
    return dict(sorted(labels.items()))


def word2vec_vectors(model, name: str) -> list[np.ndarray]:
    # GoogleNews vectors are case-sensitive.
    vectors = []
    for word in re.findall(r"[A-Za-z0-9]+", name):
        for form in (word, word.lower(), word.capitalize()):
            if form in model:
                vectors.append(model[form])
                break
    return vectors


def build_word2vec_embeddings(labels: dict[str, list[str]]) -> dict[str, np.ndarray]:
    import gensim.downloader as gensim_api

    model = gensim_api.load(WORD2VEC_MODEL_NAME)
    embeddings: dict[str, np.ndarray] = {}
    oov = []
    for label, synonyms in labels.items():
        names = [label, *synonyms]
        if label in WORD2VEC_TEXT_OVERRIDES:
            names.append(WORD2VEC_TEXT_OVERRIDES[label])
        for name in names:
            vectors = word2vec_vectors(model, name)
            if vectors:
                break
        if not vectors:
            oov.append(label)
            continue
        embeddings[label] = np.mean(vectors, axis=0)
    if oov:
        print(f"word2vec OOV ({len(oov)}): {oov}")
    return embeddings


def build_bert_embeddings(labels: list[str]) -> dict[str, np.ndarray]:
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    model = AutoModel.from_pretrained(BERT_MODEL_NAME)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    embeddings: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for label in labels:
            text = BERT_TEMPLATE.format(label=label)
            inputs = tokenizer(text, return_tensors="pt").to(device)
            outputs = model(**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (outputs.last_hidden_state * mask).sum(1) / mask.sum(1)
            embeddings[label] = pooled.squeeze(0).cpu().numpy()
    return embeddings


def main() -> None:
    synonyms = load_all_labels()
    if not synonyms:
        raise RuntimeError(f"No labels found in {SPLITS_DIR}. Run scripts/05 first.")
    labels = list(synonyms)

    word2vec = build_word2vec_embeddings(synonyms)
    bert = build_bert_embeddings(labels)

    missing_bert = [l for l in labels if l not in bert]
    if missing_bert:
        raise RuntimeError(f"BERT embedding failed for: {missing_bert}")

    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        EMBEDDINGS_DIR / "label_embeddings.npz",
        labels=np.array(labels, dtype=object),
        word2vec=np.array([word2vec.get(l) for l in labels], dtype=object),
        bert=np.array([bert[l] for l in labels], dtype=object),
    )

    missing_w2v = sum(1 for l in labels if l not in word2vec)
    print(f"embedded {len(labels)} labels ({missing_w2v} missing word2vec/OOV) -> {EMBEDDINGS_DIR}")


if __name__ == "__main__":
    main()
