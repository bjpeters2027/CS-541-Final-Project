from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def load_script(root, filename):
    spec = importlib.util.spec_from_file_location(filename.removesuffix(".py"), root / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ImageNetPreparationTests(unittest.TestCase):
    project_root = ROOT

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.dict(os.environ, {
            "DATAPREP_RAW_ROOT": str(self.directory / "raw"),
            "DATAPREP_DATA_ROOT": str(self.directory / "data"),
        }))
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.fetch = load_script(self.project_root, "01_fetch_imagenet.py")
        self.raw = self.directory / "raw" / "imagenet"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.stack.enter_context(patch.object(self.fetch, "IMAGENET_RAW_DIR", self.raw))
        self.destination = self.raw / "imagenet_subset.zip"

    def test_default_subset_has_exact_counts_and_builds_downstream_splits(self):
        mapping = {f"n{index:08d}": f"class {index}" for index in range(1000)}
        image = io.BytesIO()
        Image.new("RGB", (2, 2)).save(image, format="JPEG")

        def rows(split, rng):
            per_class = 101 if split == "train" else 50
            for label in reversed(range(1000)):
                for _ in range(per_class):
                    yield {"label": label, "image": {"bytes": image.getvalue(), "path": "same.JPEG"}}

        with patch.object(self.fetch, "load_mapping", return_value=mapping), patch.object(
            self.fetch, "iter_source_rows", side_effect=rows
        ) as source:
            with zipfile.ZipFile(self.destination, "w") as archive:
                archive.writestr("legacy.txt", "old subset")
            self.fetch.main(force=True)
            self.assertEqual([call.args[0] for call in source.call_args_list], ["train", "validation"])

        manifests = self.directory / "manifests"
        manifests.mkdir()
        indexer = load_script(self.project_root, "02_build_imagenet_manifest.py")
        with patch.object(indexer, "IMAGENET_RAW_DIR", self.raw), patch.object(
            indexer, "MANIFESTS_DIR", manifests
        ):
            indexer.main()
        manifest = pd.read_parquet(manifests / "imagenet.parquet")
        self.assertEqual(manifest["partition"].value_counts().to_dict(), {
            "train": 75000, "validation": 7500, "test_seen": 7500, "test_unseen": 12500,
        })
        self.assertFalse(manifest["image_id"].duplicated().any())
        for partition, expected in (
            ("train", 100), ("validation", 10), ("test_seen", 10), ("test_unseen", 50)
        ):
            rows = manifest[manifest["partition"] == partition]
            self.assertEqual(set(rows.groupby("wnid").size()), {expected})
            prefix = "train_" if partition == "train" else "validation_"
            self.assertTrue(rows["image_id"].str.startswith(prefix).all())

        splitter = load_script(self.project_root, "05_build_class_splits.py")
        splits = self.directory / "splits"
        with patch.object(splitter, "MANIFESTS_DIR", manifests), patch.object(
            splitter, "SPLITS_DIR", splits
        ):
            splitter.main()
        seen = json.loads((splits / "seen.json").read_text())["classes"]
        unseen = json.loads((splits / "unseen_imagenet.json").read_text())
        self.assertEqual(len(seen), 750)
        self.assertEqual(len(unseen), 250)
        self.assertTrue({row["wnid"] for row in seen}.isdisjoint(row["wnid"] for row in unseen))
        expected = sorted(mapping)
        random.Random(self.fetch.RANDOM_SEED).shuffle(expected)
        self.assertEqual({row["wnid"] for row in seen}, set(expected[:750]))
        with zipfile.ZipFile(self.destination) as archive:
            self.assertIsNone(archive.testzip())
            sample = manifest.iloc[0]
            with Image.open(io.BytesIO(archive.read(sample["member_path"]))) as decoded:
                self.assertEqual(decoded.size, (2, 2))
        with patch.object(self.fetch, "load_mapping") as mapping_loader:
            self.fetch.main()
            mapping_loader.assert_not_called()

    def test_legacy_archive_requires_force_and_failed_rebuild_preserves_it(self):
        with zipfile.ZipFile(self.destination, "w") as archive:
            archive.writestr("legacy.txt", "original data")
        original = self.destination.read_bytes()
        with self.assertRaisesRegex(FileExistsError, "--force"):
            self.fetch.main()
        mapping = {f"n{index:08d}": f"class {index}" for index in range(1000)}
        with patch.object(self.fetch, "load_mapping", return_value=mapping), patch.object(
            self.fetch, "iter_source_rows", return_value=iter(())
        ), self.assertRaisesRegex(ValueError, "Not enough train images"):
            self.fetch.main(force=True)
        self.assertEqual(self.destination.read_bytes(), original)
        self.assertFalse(self.destination.with_suffix(".partial").exists())

    def test_changed_settings_require_rebuild(self):
        with zipfile.ZipFile(self.destination, "w") as archive:
            archive.writestr(self.fetch.SETTINGS_MEMBER, json.dumps({"seen_classes": 800}))
        with self.assertRaisesRegex(FileExistsError, "different or legacy"):
            self.fetch.main()

    def test_other_archives_are_not_silently_reused(self):
        (self.raw / "other.zip").touch()
        with self.assertRaisesRegex(FileExistsError, "Move other ZIP"):
            self.fetch.main(force=True)

    def test_source_reader_filters_split_and_reads_parquet(self):
        table = pa.Table.from_pylist([
            {"label": 0, "image": {"bytes": b"first", "path": "a.JPEG"}},
            {"label": 1, "image": {"bytes": b"second", "path": "b.JPEG"}},
        ])
        parquet = io.BytesIO()
        pq.write_table(table, parquet)
        with patch.object(self.fetch, "HfApi") as api, patch.object(self.fetch, "HfFileSystem") as filesystem:
            api.return_value.list_repo_files.return_value = [
                "README.md", "data/train-00000.parquet", "data/validation-00000.parquet",
            ]
            filesystem.return_value.open.return_value = io.BytesIO(parquet.getvalue())
            rows = list(self.fetch.iter_source_rows("train", random.Random(42)))
            self.assertEqual(rows, table.to_pylist())
            filesystem.return_value.open.assert_called_once_with(
                "datasets/ILSVRC/imagenet-1k/data/train-00000.parquet", "rb"
            )
            api.return_value.list_repo_files.return_value = []
            with self.assertRaisesRegex(RuntimeError, "No ImageNet validation shards"):
                list(self.fetch.iter_source_rows("validation", random.Random(42)))


class TuringImageNetPreparationTests(ImageNetPreparationTests):
    project_root = ROOT / "turing"


if __name__ == "__main__":
    unittest.main()
