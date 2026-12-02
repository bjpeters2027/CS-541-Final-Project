"""Build the seen/unseen class splits used throughout training and evaluation.

Seen classes come from ImageNet; two kinds of unseen classes are produced so
in-domain and out-of-domain generalization can be compared separately:
  - unseen_imagenet: ImageNet classes held out of training (same domain as seen)
  - unseen_<domain>: AWA2 / CUB / SUN classes under their official Xian et al.
    proposed split, which is verified to have zero overlap with ImageNet-1k.

Disjointness uses WordNet IDs when both classes have them, otherwise normalized
label strings. Distinct ImageNet synsets can legitimately share a display name.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    DEFAULT_K_SEEN_CLASSES,
    DOMAIN_RAW_DIRS,
    MANIFESTS_DIR,
    RANDOM_SEED,
    SPLITS_DIR,
)
from dataprep.class_splits import assert_disjoint


def build_imagenet_splits(k: int, seed: int) -> tuple[list[dict], list[dict]]:
    classes = pd.read_parquet(MANIFESTS_DIR / "imagenet_classes.parquet")
    wnids = classes["wnid"].tolist()
    rng = random.Random(seed)
    rng.shuffle(wnids)

    columns = ["wnid", "class_name"]
    if "synonyms" in classes:
        columns.append("synonyms")
    class_by_wnid = {entry["wnid"]: entry for entry in classes[columns].to_dict("records")}
    seen = [class_by_wnid[w] for w in sorted(wnids[:k])]
    unseen = [class_by_wnid[w] for w in sorted(wnids[k:])]
    return seen, unseen


def build_domain_split(domain: str) -> list[dict]:
    manifest_path = MANIFESTS_DIR / f"{domain}.parquet"
    if not manifest_path.exists():
        print(f"skip {domain}: no manifest at {manifest_path} yet (run scripts/04 first)")
        return []
    manifest = pd.read_parquet(manifest_path)
    return (
        manifest.loc[manifest["is_unseen_ps"], ["class_name"]]
        .drop_duplicates()
        .to_dict("records")
    )


def main(k: int, seed: int) -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    seen, unseen_imagenet = build_imagenet_splits(k, seed)
    unseen_by_domain = {d: build_domain_split(d) for d in DOMAIN_RAW_DIRS}

    assert_disjoint(seen, unseen_imagenet, *unseen_by_domain.values())

    (SPLITS_DIR / "seen.json").write_text(
        json.dumps({"k": k, "seed": seed, "classes": seen}, indent=2)
    )
    (SPLITS_DIR / "unseen_imagenet.json").write_text(json.dumps(unseen_imagenet, indent=2))
    for domain, classes in unseen_by_domain.items():
        (SPLITS_DIR / f"unseen_{domain}.json").write_text(json.dumps(classes, indent=2))

    counts = " ".join(f"{d}={len(c)}" for d, c in unseen_by_domain.items())
    print(f"seen={len(seen)} unseen_imagenet={len(unseen_imagenet)} {counts}")
    print(f"wrote splits -> {SPLITS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=DEFAULT_K_SEEN_CLASSES)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    main(k=args.k, seed=args.seed)
