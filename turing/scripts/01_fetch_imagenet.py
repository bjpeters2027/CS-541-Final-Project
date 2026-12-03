"""Stream an ImageNet subset into a zip without extracting individual images.

Training images come from the official training split; evaluation images come
from the official validation split. Requires access to ILSVRC/imagenet-1k and
HF_TOKEN or a saved Hugging Face login. Run on a node with internet access.
"""
import argparse
from collections import Counter
import csv
import io
import json
import os
from pathlib import Path
import random
import sys
import zipfile

from huggingface_hub import HfApi, HfFileSystem
import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import IMAGENET_RAW_DIR, RANDOM_SEED

SEEN_CLASSES = 750
IMAGES_PER_CLASS = 100
VALIDATION_PER_CLASS = 10
TEST_SEEN_PER_CLASS = 10
TEST_UNSEEN_PER_CLASS = 50
REPO_ID = "ILSVRC/imagenet-1k"
SETTINGS_MEMBER = "subset_settings.json"


def iter_source_rows(split: str, rng: random.Random):
    """Read remote Parquet row groups on demand, without caching full shards."""
    token = os.environ.get("HF_TOKEN")
    files = HfApi(token=token).list_repo_files(REPO_ID, repo_type="dataset")
    shards = sorted(
        name for name in files
        if name.startswith(f"data/{split}-") and name.endswith(".parquet")
    )
    if not shards:
        raise RuntimeError(f"No ImageNet {split} shards found.")
    rng.shuffle(shards)
    filesystem = HfFileSystem(token=token)
    for shard in shards:
        print(f"Reading {shard}", flush=True)
        with filesystem.open(f"datasets/{REPO_ID}/{shard}", "rb") as source:
            for batch in pq.ParquetFile(source).iter_batches(
                batch_size=32, columns=["image", "label"]
            ):
                yield from batch.to_pylist()


def load_mapping() -> dict[str, str]:
    url = "https://raw.githubusercontent.com/tensorflow/models/master/research/slim/datasets/"
    response = requests.get(url + "imagenet_metadata.txt", timeout=30)
    response.raise_for_status()
    descriptions = dict(line.split("\t", 1) for line in response.text.splitlines())
    response = requests.get(url + "imagenet_lsvrc_2015_synsets.txt", timeout=30)
    response.raise_for_status()
    return {wnid: descriptions[wnid] for wnid in response.text.splitlines()}


def pack_split(archive, classes, roles, split, rng, val_writer, split_writer):
    counts = Counter()
    remaining = sum(len(partitions) for partitions in roles.values())
    for row in iter_source_rows(split, rng):
        label = row["label"]
        if not isinstance(label, int) or not 0 <= label < len(classes):
            raise ValueError(f"Invalid ImageNet source label: {label!r}")
        class_id = classes[label]
        index = counts[class_id]
        partitions = roles.get(class_id, [])
        if index >= len(partitions):
            continue
        partition = partitions[index]
        # Source prefixes prevent train/validation filename collisions.
        image_id = f"{split}_{class_id}_{index:05d}"
        member = (
            f"ILSVRC/Data/CLS-LOC/train/{class_id}/{image_id}.JPEG"
            if partition == "train" else f"ILSVRC/Data/CLS-LOC/val/{image_id}.JPEG"
        )
        image_bytes = row["image"]["bytes"]
        if not image_bytes:
            raise ValueError(f"Missing image bytes for {image_id}")
        archive.writestr(member, image_bytes)
        if partition != "train":
            val_writer.writerow([image_id, class_id])
        split_writer.writerow([image_id, partition])
        counts[class_id] += 1
        remaining -= 1
        if remaining == 0:
            break
    missing = {
        wnid: len(partitions) - counts[wnid]
        for wnid, partitions in roles.items()
        if counts[wnid] != len(partitions)
    }
    if missing:
        raise ValueError(f"Not enough {split} images; missing counts per class: {missing}")
    print(f"Packed {sum(counts.values()):,} {split}-source images", flush=True)


def main(*, force: bool = False) -> None:
    if not 1 <= SEEN_CLASSES < 1000:
        raise ValueError("SEEN_CLASSES must be between 1 and 999.")
    if IMAGES_PER_CLASS < 1:
        raise ValueError("IMAGES_PER_CLASS must be positive.")
    if VALIDATION_PER_CLASS + TEST_SEEN_PER_CLASS > 50:
        raise ValueError("Seen evaluation partitions exceed 50 validation-source images.")
    IMAGENET_RAW_DIR.mkdir(parents=True, exist_ok=True)
    destination = IMAGENET_RAW_DIR / "imagenet_subset.zip"
    settings = {
        "seen_classes": SEEN_CLASSES,
        "train_images_per_class": IMAGES_PER_CLASS,
        "validation_images_per_class": VALIDATION_PER_CLASS,
        "test_seen_images_per_class": TEST_SEEN_PER_CLASS,
        "test_unseen_images_per_class": TEST_UNSEEN_PER_CLASS,
        "seed": RANDOM_SEED,
        "training_source": "train",
        "evaluation_source": "validation",
    }
    other_zips = sorted(path for path in IMAGENET_RAW_DIR.glob("*.zip") if path != destination)
    if other_zips:
        raise FileExistsError(
            f"Move other ZIP archives out of {IMAGENET_RAW_DIR} first: {other_zips}. "
            "The manifest builder must find only imagenet_subset.zip."
        )
    if destination.exists() and not force:
        with zipfile.ZipFile(destination) as archive:
            if SETTINGS_MEMBER in archive.namelist():
                if json.loads(archive.read(SETTINGS_MEMBER)) == settings:
                    print(f"Matching subset already exists: {destination}")
                    return
        raise FileExistsError(
            f"{destination} has different or legacy settings. "
            "Rerun with --force to rebuild, then rerun scripts 02, 05, and 06."
        )

    mapping = load_mapping()
    classes = sorted(mapping)
    if len(classes) != 1000:
        raise ValueError(f"Expected 1,000 ImageNet classes, found {len(classes)}.")
    rng = random.Random(RANDOM_SEED)
    shuffled = classes.copy()
    rng.shuffle(shuffled)
    seen = set(shuffled[:SEEN_CLASSES])
    train_roles = {wnid: ["train"] * IMAGES_PER_CLASS for wnid in classes if wnid in seen}
    evaluation_roles = {}
    for wnid in classes:
        evaluation_roles[wnid] = (
            ["validation"] * VALIDATION_PER_CLASS + ["test_seen"] * TEST_SEEN_PER_CLASS
            if wnid in seen else ["test_unseen"] * TEST_UNSEEN_PER_CLASS
        )
        rng.shuffle(evaluation_roles[wnid])
    val_rows, split_rows = io.StringIO(), io.StringIO()
    val_writer, split_writer = csv.writer(val_rows), csv.writer(split_rows)
    val_writer.writerow(["ImageId", "PredictionString"])
    split_writer.writerow(["ImageId", "partition"])
    temporary = destination.with_suffix(".partial")
    try:
        with zipfile.ZipFile(temporary, "w") as archive:
            archive.writestr(
                "LOC_synset_mapping.txt",
                "".join(f"{wnid} {mapping[wnid]}\n" for wnid in classes),
            )
            pack_split(archive, classes, train_roles, "train", rng, val_writer, split_writer)
            pack_split(archive, classes, evaluation_roles, "validation", rng, val_writer, split_writer)
            archive.writestr("LOC_val_solution.csv", val_rows.getvalue())
            archive.writestr("image_partitions.csv", split_rows.getvalue())
            archive.writestr(SETTINGS_MEMBER, json.dumps(settings, sort_keys=True))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(
        f"Wrote {destination}. Keep it compressed and rerun scripts 02, 05, and 06 "
        "before training with the new subset."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Replace an existing subset after a successful rebuild.")
    main(force=parser.parse_args().force)
