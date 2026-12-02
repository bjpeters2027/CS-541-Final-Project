from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import optuna
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from src.train import (
    initializer, initialize_criterion, initialize_optimizer,
    test_model as evaluate_model, train_experiment, train_model,
)
from src.tune import tune_hyperparameters
from src.utils.load_data import close_loaders, load_data
from scripts.filter_embedding_classes import filter_embedding_classes


class TinyBackbone(nn.Module):
    output_dim = 3

    def forward(self, images):
        return images.mean(dim=(-2, -1))


class TuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        archive_path = self.root / "images.zip"
        rows = []
        with zipfile.ZipFile(archive_path, "w") as archive:
            for wnid, color in (("n1", "red"), ("n2", "blue"), ("unseen", "green")):
                for partition, count in (("train", 5), ("val", 2)):
                    for i in range(count):
                        member = f"{wnid}_{partition}_{i}.png"
                        image = BytesIO()
                        Image.new("RGB", (32, 32), color).save(image, format="PNG")
                        archive.writestr(member, image.getvalue())
                        rows.append({
                            "wnid": wnid, "split": partition,
                            "archive_path": str(archive_path), "member_path": member,
                        })
        self.manifest_path = self.root / "manifest.parquet"
        pd.DataFrame(rows).to_parquet(self.manifest_path, index=False)
        split_path = self.root / "seen.json"
        split_path.write_text(json.dumps({"classes": [{"wnid": "n2"}, {"wnid": "n1"}]}))
        self.config = {
            "seed": 541,
            "model": {"backbone": "resnet18", "weights": None, "num_classes": 2},
            "data": {
                "manifest": str(self.manifest_path), "seen_classes": str(split_path),
                "val_split": 0.4, "num_workers": 0,
            },
            "training_args": {"batch_size": 4, "epochs": 1},
            "hyperparameters": {"learning_rate": 0.001},
        }
        self.config_path = self.root / "config.yaml"
        self.config_path.write_text(yaml.safe_dump(self.config))
        self.storages = []
        self.actual_create_study = optuna.create_study
        self.addCleanup(self.close_storages)

    def create_study(self, **kwargs):
        storage = optuna.storages.RDBStorage(kwargs.pop("storage"))
        self.storages.append(storage)
        return self.actual_create_study(storage=storage, **kwargs)

    def close_storages(self):
        for storage in self.storages:
            storage.remove_session()
            storage.engine.dispose()

    @staticmethod
    def tiny_model(config):
        return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))

    def test_loaders_are_disjoint_reproducible_and_follow_label_order(self):
        first = load_data(self.config["data"], batch_size=4, seed=541)
        second = load_data(self.config["data"], batch_size=2, seed=541)
        self.addCleanup(close_loaders, *first, *second)
        partitions = []
        for left, right, count in zip(first, second, (6, 4, 4)):
            self.assertEqual(len(left.dataset), count)
            pd.testing.assert_frame_equal(left.dataset.manifest, right.dataset.manifest)
            partitions.append(set(left.dataset.manifest["member_path"]))
            self.assertEqual(set(left.dataset.manifest["wnid"]), {"n1", "n2"})
            expected_labels = left.dataset.manifest["wnid"].map({"n2": 0, "n1": 1})
            pd.testing.assert_series_equal(
                left.dataset.manifest["label"], expected_labels, check_names=False
            )
        self.assertFalse(partitions[0] & partitions[1])
        self.assertFalse(partitions[0] & partitions[2])
        self.assertFalse(partitions[1] & partitions[2])
        self.assertEqual(set(first[1].dataset.manifest["split"]), {"val"})
        self.assertEqual(set(first[2].dataset.manifest["split"]), {"train"})
        images, labels = next(iter(first[0]))
        self.assertEqual(images.shape, (4, 3, 224, 224))
        self.assertEqual(labels.dtype, torch.int64)
        # Windows DataLoader workers serialize datasets using spawn.
        restored = pickle.loads(pickle.dumps(first[0].dataset))
        self.addCleanup(restored.close)
        self.assertEqual(restored[0][1], first[0].dataset[0][1])

    def test_filtered_coverage_preserves_sources_and_excludes_classes_from_all_loaders(self):
        split_path = Path(self.config["data"]["seen_classes"])
        split_path.write_text(json.dumps({"k": 4, "seed": 541, "classes": [
            {"wnid": "n2", "class_name": "blue"},
            {"wnid": "unseen", "class_name": "green"},
            {"wnid": "n1", "class_name": "red"},
            {"wnid": "n3", "class_name": "yellow"},
        ]}))
        archive_path = self.root / "labels.npz"
        word2vec, bert = np.empty(5, dtype=object), np.empty(5, dtype=object)
        word2vec[:] = [np.array([3., 0., 0.]), np.array([0., 2., 0.]), None, np.ones(3), np.ones(3)]
        bert[:] = [np.ones(3), np.array([0., 0., 3.]), np.ones(3), None, np.ones(3)]
        np.savez(
            archive_path, labels=np.array(["red", "blue", "green", "yellow", "extra"]),
            word2vec=word2vec, bert=bert,
        )
        self.config["model"]["num_classes"] = 4
        self.config["model"]["embedding_archive"] = str(archive_path)
        self.config_path.write_text(yaml.safe_dump(self.config))
        original_split, original_config = split_path.read_bytes(), self.config_path.read_bytes()
        output = self.root / "covered"
        result = filter_embedding_classes(self.config_path, output)
        filtered_config = yaml.safe_load(result.read_text())
        filtered_split = json.loads(Path(filtered_config["data"]["seen_classes"]).read_text())
        self.assertEqual(filtered_split["classes"], [
            {"wnid": "n2", "class_name": "blue"}, {"wnid": "n1", "class_name": "red"},
        ])
        self.assertEqual(filtered_split["k"], 2)
        self.assertEqual(split_path.read_bytes(), original_split)
        self.assertEqual(self.config_path.read_bytes(), original_config)
        report = json.loads((output / "coverage_report.json").read_text())
        self.assertEqual(report["original_class_count"], 4)
        self.assertEqual(report["retained_class_count"], 2)
        self.assertEqual(
            [entry["invalid_embeddings"] for entry in report["excluded_classes"]],
            [{"Word2Vec": "missing"}, {"BERT": "missing"}],
        )
        loaders = load_data(filtered_config["data"], 2, filtered_config["seed"])
        self.addCleanup(close_loaders, *loaders)
        for loader in loaders:
            self.assertEqual(set(loader.dataset.manifest["wnid"]), {"n2", "n1"})
            self.assertEqual(
                loader.dataset.manifest.groupby("wnid")["label"].first().to_dict(),
                {"n2": 0, "n1": 1},
            )
        with patch("src.cnn_embed.FrozenResNet18", return_value=TinyBackbone()):
            for embedding in ("1", "2"):
                _, model, _, _, _ = initializer("cnn_embed", embedding, "1", result)
                self.assertEqual(model(torch.zeros(1, 3, 8, 8)).shape, (1, 2))
        baseline = yaml.safe_load((output / "baseline_config.yaml").read_text())
        self.assertEqual(baseline["model"]["num_classes"], 2)
        self.assertEqual(baseline["data"], filtered_config["data"])
        self.assertEqual(baseline["seed"], filtered_config["seed"])
        with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
            filter_embedding_classes(self.config_path, output)
        self.assertEqual(yaml.safe_load(result.read_text()), filtered_config)

    def test_coverage_filter_rejects_empty_intersection_without_creating_outputs(self):
        split_path = Path(self.config["data"]["seen_classes"])
        split_path.write_text(json.dumps([
            {"wnid": "n1", "class_name": "red"}, {"wnid": "n2", "class_name": "blue"}
        ]))
        archive_path = self.root / "invalid.npz"
        np.savez(
            archive_path, labels=np.array(["red", "blue"]),
            word2vec=np.array([[0., 0., 0.], [float("nan"), 1., 1.]]),
            bert=np.ones((2, 3)),
        )
        self.config["model"]["embedding_archive"] = str(archive_path)
        self.config_path.write_text(yaml.safe_dump(self.config))
        output = self.root / "empty"
        with self.assertRaisesRegex(ValueError, "No seen classes"):
            filter_embedding_classes(self.config_path, output)
        self.assertFalse(output.exists())

    def test_loader_rejects_leakage_and_insufficient_training_data(self):
        frame = pd.read_parquet(self.manifest_path)
        duplicate = frame.iloc[[0]].copy()
        duplicate["split"] = "val"
        pd.concat([frame, duplicate]).to_parquet(self.manifest_path, index=False)
        with self.assertRaisesRegex(ValueError, "duplicate images"):
            load_data(self.config["data"], 2)
        frame = frame.drop(frame.index[(frame["wnid"] == "n1") & (frame["split"] == "train")][1:])
        frame.to_parquet(self.manifest_path, index=False)
        with self.assertRaisesRegex(ValueError, "at least two training images"):
            load_data(self.config["data"], 2)

    def test_evaluation_weights_partial_batches_by_sample_count(self):
        logits = torch.tensor([[5., 0.], [5., 0.], [5., 0.]])
        labels = torch.tensor([0, 0, 1])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
        with patch("src.train.device", torch.device("cpu")):
            loss, accuracy = evaluate_model(
                nn.Identity(), loader, nn.CrossEntropyLoss(label_smoothing=0.2)
            )
        self.assertAlmostEqual(loss, nn.CrossEntropyLoss()(logits, labels).item(), places=6)
        self.assertAlmostEqual(accuracy, 2 / 3)

    def test_real_optuna_trials_persist_resume_and_never_evaluate_test_images(self):
        output = self.root / "study"
        starts = []

        def factory(config):
            model = self.tiny_model(config)
            starts.append(model[-1].weight.detach().clone())
            return model

        def validation_only(model, loader, criterion):
            self.assertEqual(set(loader.dataset.manifest["split"]), {"train"})
            return evaluate_model(model, loader, criterion)

        def configured_training(model, train, val, criterion, optimizer, epochs, *, scheduler):
            self.assertEqual(criterion.label_smoothing, 0.15)
            self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0.005)
            self.assertIsInstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
            return train_model(model, train, val, criterion, optimizer, epochs, scheduler=scheduler)

        options = {
            "config_path": self.config_path, "n_trials": 2,
            "learning_rate_min": 0.0001, "learning_rate_max": 0.01,
            "batch_sizes": (2, 4),
            "weight_decay_min": 0.005, "weight_decay_max": 0.005,
            "lr_schedules": ("cosine",),
            "label_smoothing_min": 0.15, "label_smoothing_max": 0.15,
        }
        original_config = deepcopy(self.config)
        with (
            patch("src.train.initialize_model_noembed", side_effect=factory),
            patch("src.tune.optuna.create_study", side_effect=self.create_study),
            patch("src.train.test_model", side_effect=validation_only) as evaluate,
            patch("src.tune.train_model", side_effect=configured_training),
            patch("src.train.device", torch.device("cpu")),
            patch("src.tune.device", torch.device("cpu")),
        ):
            study = tune_hyperparameters("cnn_noembed", output, **options)
            self.assertEqual(len(study.trials), 2)
            self.assertEqual(evaluate.call_count, 2)
            self.assertTrue(all(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials))
            self.assertEqual(study.direction, optuna.study.StudyDirection.MAXIMIZE)
            self.assertEqual(study.best_value, max(trial.value for trial in study.trials))
            torch.testing.assert_close(starts[0], starts[1], rtol=0, atol=0)
            with (output / "best_config.yaml").open() as file:
                best_config = yaml.safe_load(file)
            self.assertEqual(best_config["hyperparameters"]["learning_rate"], study.best_params["learning_rate"])
            self.assertEqual(best_config["training_args"]["batch_size"], study.best_params["batch_size"])
            self.assertEqual(best_config["training_args"]["epochs"], 1)
            for name in ("weight_decay", "lr_schedule", "label_smoothing"):
                self.assertEqual(best_config["hyperparameters"][name], study.best_params[name])
            restored_criterion, restored_model, restored_config, _, _ = initializer(
                "cnn_noembed", config_path=output / "best_config.yaml"
            )
            restored_optimizer, restored_scheduler = initialize_optimizer(
                restored_model, restored_config["hyperparameters"],
                restored_config["training_args"]["epochs"],
            )
            self.assertEqual(restored_criterion.label_smoothing, 0.15)
            self.assertEqual(restored_optimizer.param_groups[0]["weight_decay"], 0.005)
            self.assertEqual(restored_optimizer.param_groups[0]["lr"], study.best_params["learning_rate"])
            self.assertIsInstance(restored_scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
            self.assertEqual(len(pd.read_csv(output / "trials.csv")), 2)
            summary = json.loads((output / "best_trial.json").read_text())
            self.assertEqual(summary["validation_accuracy"], study.best_value)
            self.assertEqual(summary["validation_loss"], study.best_trial.user_attrs["validation_loss"])
            options["n_trials"] = 1
            resumed = tune_hyperparameters("cnn_noembed", output, **options)
            self.assertEqual(len(resumed.trials), 3)
            self.assertEqual(len(pd.read_csv(output / "trials.csv")), 3)
            options["batch_sizes"] = (8,)
            with self.assertRaisesRegex(ValueError, "setup changed"):
                tune_hyperparameters("cnn_noembed", output, **options)
            options["batch_sizes"] = (2, 4)
            options["label_smoothing_max"] = 0.2
            with self.assertRaisesRegex(ValueError, "setup changed"):
                tune_hyperparameters("cnn_noembed", output, **options)
        self.assertEqual(yaml.safe_load(self.config_path.read_text()), original_config)

    def test_objective_selects_final_accuracy_not_loss_or_best_epoch_accuracy(self):
        output = self.root / "accuracy"
        self.config["training_args"]["epochs"] = 2
        self.config_path.write_text(yaml.safe_dump(self.config))
        with (
            patch("src.train.initialize_model_noembed", side_effect=self.tiny_model),
            patch("src.tune.optuna.create_study", side_effect=self.create_study),
            patch("src.tune.device", torch.device("cpu")),
            patch("src.tune.train_model", side_effect=[
                ([0.1, 0.1], [0.01, 0.4], [0.95, 0.7]),
                ([2.0, 2.0], [10.0, 2.0], [0.6, 0.85]),
            ]),
        ):
            study = tune_hyperparameters(
                "cnn_noembed", output, config_path=self.config_path, n_trials=2,
            )
        self.assertEqual(study.best_trial.number, 1)
        self.assertEqual([trial.value for trial in study.trials], [0.7, 0.85])
        summary = json.loads((output / "best_trial.json").read_text())
        self.assertEqual(summary["validation_accuracy"], 0.85)
        self.assertEqual(summary["validation_loss"], 2.0)
        frame = pd.read_csv(output / "trials.csv")
        self.assertEqual(frame["value"].tolist(), [0.7, 0.85])
        self.assertEqual(frame["user_attrs_validation_loss"].tolist(), [0.4, 2.0])
        with patch("src.tune.optuna.create_study", side_effect=self.create_study):
            old_context = deepcopy(study.user_attrs["context"])
            old_context["objective"] = "final_validation_loss"
            study.set_user_attr("context", old_context)
            with self.assertRaisesRegex(ValueError, "setup changed"):
                tune_hyperparameters(
                    "cnn_noembed", output, config_path=self.config_path, n_trials=1,
                )
        self.assertEqual(len(study.trials), 2)

    def test_existing_minimization_study_is_rejected_before_training(self):
        output = self.root / "loss_study"
        output.mkdir()
        self.create_study(
            study_name="hyperparameters", storage=f"sqlite:///{output / 'study.db'}",
            direction="minimize",
        )
        with (
            patch("src.tune.optuna.create_study", side_effect=self.create_study),
            patch("src.tune.train_model") as train,
        ):
            with self.assertRaisesRegex(ValueError, "direction changed"):
                tune_hyperparameters(
                    "cnn_noembed", output, config_path=self.config_path, n_trials=1,
                )
            train.assert_not_called()

    def test_invalid_accuracy_is_persisted_as_failure_and_propagated(self):
        for accuracy in (float("nan"), 1.1):
            with (
                self.subTest(accuracy=accuracy),
                patch("src.train.initialize_model_noembed", side_effect=self.tiny_model),
                patch("src.tune.optuna.create_study", side_effect=self.create_study),
                patch("src.tune.device", torch.device("cpu")),
                patch("src.tune.train_model", return_value=([0.1], [0.2], [accuracy])),
            ):
                output = self.root / f"invalid_accuracy_{accuracy}"
                with self.assertRaisesRegex(ValueError, "validation accuracy"):
                    tune_hyperparameters(
                        "cnn_noembed", output, config_path=self.config_path, n_trials=1,
                    )
                study = optuna.load_study(
                    study_name="hyperparameters", storage=self.storages[-1]
                )
                self.assertEqual(study.trials[0].state, optuna.trial.TrialState.FAIL)
                self.assertFalse((output / "best_trial.json").exists())

    def test_embedding_tuning_supports_both_loss_functions(self):
        embedding_path = self.root / "label_embeddings.npz"
        np.savez(
            embedding_path, labels=np.array(["red", "blue"], dtype=object),
            word2vec=np.array([[1., 0., 0.], [0., 0., 1.]], dtype=object),
            bert=np.array([[1., 0., 0.], [0., 0., 1.]], dtype=object),
        )
        split_path = Path(self.config["data"]["seen_classes"])
        split = json.loads(split_path.read_text())
        for entry in split["classes"]:
            entry["class_name"] = "blue" if entry["wnid"] == "n2" else "red"
        split_path.write_text(json.dumps(split))
        self.config["model"]["embedding_archive"] = str(embedding_path)
        self.config_path.write_text(yaml.safe_dump(self.config))
        with (
            patch("src.cnn_embed.FrozenResNet18", return_value=TinyBackbone()),
            patch("src.tune.optuna.create_study", side_effect=self.create_study),
            patch("src.train.device", torch.device("cpu")),
            patch("src.tune.device", torch.device("cpu")),
        ):
            for embedding in ("1", "2"):
                for loss in ("1", "2"):
                    with self.subTest(embedding=embedding, loss=loss):
                        output = self.root / f"embedding_{embedding}_{loss}"
                        study = tune_hyperparameters(
                            "cnn_embed", output,
                            config_path=self.config_path, embedding_choice=embedding,
                            loss_choice=loss, n_trials=1, batch_sizes=(2,),
                        )
                        self.assertTrue(torch.isfinite(torch.tensor(study.best_value)))
                        self.assertEqual(study.best_trial.state, optuna.trial.TrialState.COMPLETE)
                        self.assertEqual("label_smoothing" in study.best_params, loss == "1")
                        best_config = yaml.safe_load((output / "best_config.yaml").read_text())
                        self.assertEqual(
                            best_config["hyperparameters"]["label_smoothing"],
                            study.best_params.get("label_smoothing", 0.0),
                        )
                        criterion, model, _, _, _ = initializer(
                            "cnn_embed", embedding, loss, output / "best_config.yaml"
                        )
                        self.assertEqual(model.class_embeddings.shape, (2, 3))
                        self.assertIsInstance(
                            criterion, nn.CrossEntropyLoss if loss == "1" else nn.CosineEmbeddingLoss
                        )

    def test_training_failure_is_persisted_and_propagated(self):
        def fail_training(model, train_loader, *args, **kwargs):
            next(iter(train_loader))
            raise RuntimeError("training failed")

        with (
            patch("src.train.initialize_model_noembed", side_effect=self.tiny_model),
            patch("src.tune.optuna.create_study", side_effect=self.create_study),
            patch("src.tune.train_model", side_effect=fail_training),
            patch("src.tune.device", torch.device("cpu")),
        ):
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                tune_hyperparameters(
                    "cnn_noembed", self.root / "failed", config_path=self.config_path,
                    n_trials=1, batch_sizes=(2,),
                )
        study = optuna.load_study(study_name="hyperparameters", storage=self.storages[-1])
        self.assertEqual(study.trials[0].state, optuna.trial.TrialState.FAIL)
        self.assertFalse((self.root / "failed" / "best_config.yaml").exists())

    def test_normal_training_saves_validation_and_one_final_test_result(self):
        self.config["hyperparameters"].update(
            weight_decay=0.005, lr_schedule="cosine", label_smoothing=0.15
        )
        self.config_path.write_text(yaml.safe_dump(self.config))
        optimizers = []

        def configured_optimizer(*args):
            optimizer, scheduler = initialize_optimizer(*args)
            optimizers.append(optimizer)
            return optimizer, scheduler

        with (
            patch("src.train.initialize_model_noembed", side_effect=self.tiny_model),
            patch("src.train.device", torch.device("cpu")),
            patch("src.train.Paths", SimpleNamespace(RESULTS=str(self.root / "results"))),
            patch("src.utils.load_model.Paths", SimpleNamespace(MODELS=str(self.root / "models"))),
            patch("src.train.test_model", wraps=evaluate_model) as evaluate,
            patch("src.train.initialize_optimizer", side_effect=configured_optimizer),
        ):
            initialized = initializer("cnn_noembed", config_path=self.config_path)
            train_experiment("tiny", *initialized)
        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(initialized[0].label_smoothing, 0.15)
        self.assertEqual(optimizers[0].param_groups[0]["weight_decay"], 0.005)
        self.assertAlmostEqual(optimizers[0].param_groups[0]["lr"], 0.0)
        self.assertEqual(set(evaluate.call_args_list[0].args[1].dataset.manifest["split"]), {"train"})
        self.assertEqual(set(evaluate.call_args_list[1].args[1].dataset.manifest["split"]), {"val"})
        metrics = json.loads((self.root / "results" / "tiny_metrics.json").read_text())
        self.assertEqual(len(metrics["val_losses"]), 1)
        self.assertTrue(0 <= metrics["test_accuracy"] <= 1)
        self.assertTrue((self.root / "models" / "tiny_model.pt").is_file())

    def test_schedules_step_once_after_each_epoch_and_defaults_stay_constant(self):
        loader = DataLoader(
            TensorDataset(torch.tensor([[1., 0.], [0., 1.]]), torch.tensor([0, 1])),
            batch_size=2,
        )
        for schedule, expected in (
            ("constant", [0.001, 0.001, 0.001]),
            ("cosine", [0.001, 0.00075, 0.00025]),
        ):
            with self.subTest(schedule=schedule):
                model = nn.Linear(2, 2)
                parameters = {"learning_rate": 0.001}
                if schedule == "cosine":
                    parameters["lr_schedule"] = schedule
                optimizer, scheduler = initialize_optimizer(model, parameters, 3)
                rates = []
                optimizer.register_step_pre_hook(
                    lambda optimizer, args, kwargs: rates.append(optimizer.param_groups[0]["lr"])
                )
                with patch("src.train.device", torch.device("cpu")):
                    train_model(
                        model, loader, loader, initialize_criterion("1", parameters),
                        optimizer, 3, scheduler=scheduler,
                    )
                for actual, target in zip(rates, expected, strict=True):
                    self.assertAlmostEqual(actual, target)
                self.assertEqual(optimizer.param_groups[0]["weight_decay"], 0.0)

    def test_invalid_new_hyperparameters_fail_explicitly(self):
        for options, message in (
            ({"weight_decay_min": -1}, "Weight-decay"),
            ({"weight_decay_max": float("inf")}, "Weight-decay"),
            ({"lr_schedules": ("invalid",)}, "schedules"),
            ({"label_smoothing_max": 1.1}, "Label-smoothing"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                tune_hyperparameters(
                    "cnn_noembed", self.root / "invalid", config_path=self.config_path,
                    **options,
                )
        for parameters in (
            {"weight_decay": -1}, {"weight_decay": float("nan")}, {"lr_schedule": "invalid"},
        ):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                initialize_optimizer(nn.Linear(2, 2), {"learning_rate": 0.001, **parameters}, 1)
        for loss, smoothing in (("1", float("nan")), ("1", -0.1), ("2", 0.1)):
            with self.subTest(loss=loss, smoothing=smoothing), self.assertRaises(ValueError):
                initialize_criterion(loss, {"label_smoothing": smoothing})


if __name__ == "__main__":
    unittest.main()
