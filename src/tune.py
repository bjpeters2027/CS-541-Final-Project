import json
import random
import sys
from pathlib import Path

import optuna
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock, JournalStorage
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import DATA_ROOT, EMBEDDINGS_DIR, MANIFESTS_DIR, SPLITS_DIR
from dataprep.archive_dataset import ArchiveBackedImageDataset
from dataprep.transforms import build_transform

from src.cnn_embed import CNNEmbed
from src.cnn_noembed import CNNNoEmbed
from src.FrozenResNet import FrozenResNet18
from src.train import forward_and_loss

from src.utils.enums.embedding_enums import Embedding
from src.utils.enums.model_name_enums import Models
from src.utils.enums.path_enums import Paths

from src.utils.label_embeddings import load_class_split
from src.utils.load_config import load_config

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Objective B holds this many seen classes out of training and scores zero-shot accuracy on them.
ZSL_VALIDATION_CLASSES = 100
EMBEDDINGS = {"1": Embedding.WORD2VEC, "2": Embedding.BERT, "3": Embedding.GLOVE}
LOSSES = {"1": "cross_entropy", "2": "cosine"}

def cached_features(config):
    """
    Frozen ResNet-18 features of every seen-class train and validation image, computed once and saved.

    The backbone never trains, so tuning trials train only the final linear layer on these features,
    which takes seconds instead of minutes. They use the evaluation transform, so tuning runs without
    the training augmentation. Delete the file to recompute it.

    Args:
        config (dict): Loaded model configuration.

    Returns:
        dict: "features" (num_images, 512) tensor, and each image's "wnid" and "partition".
    """

    weights = config["model"]["weights"]
    data_config = config["data"]
    path = DATA_ROOT / "features" / f"resnet18_{weights}_{Path(data_config['manifest']).stem}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)

    print(f"Caching backbone features -> {path}")
    manifest = pd.read_parquet(MANIFESTS_DIR / data_config["manifest"])
    rows = manifest[manifest["partition"].isin(["train", "validation"])].reset_index(drop=True)
    dataset = ArchiveBackedImageDataset(rows, build_transform(train=False), target_column="partition")
    backbone = FrozenResNet18(weights=weights).to(device)
    loader = DataLoader(dataset, batch_size=256, num_workers=data_config["num_workers"])
    features = torch.cat([backbone(images.to(device)).cpu() for images, _ in loader])

    cache = {"features": features, "wnid": rows["wnid"].tolist(), "partition": rows["partition"].tolist()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
    return cache

def build_task(cache, seen_classes, objective, seed):
    """
    Split the cached features into the training set and the validation set the objective scores.

    "seen" (objective A): train on the train partition of every seen class, and score accuracy on
    the validation partition. "zsl" (objective B): hold out ZSL_VALIDATION_CLASSES seen classes,
    train on the train partition of the rest, and score zero-shot accuracy on all cached images of
    the held-out classes against only their labels. Test partitions are never used.

    Returns:
        tuple: Training and validation (features, labels) pairs on the device, the seen-class indices
            the model trains on, and the seen-class indices validation is scored against. Labels index
            into those class lists.
    """

    seen_index = {entry["wnid"]: index for index, entry in enumerate(seen_classes)}
    labels = torch.tensor([seen_index[wnid] for wnid in cache["wnid"]])
    is_train = torch.tensor([partition == "train" for partition in cache["partition"]])

    all_classes = list(range(len(seen_classes)))
    if objective == "seen":
        train_classes, val_classes = all_classes, all_classes
        train_mask, val_mask = is_train, ~is_train
    elif objective == "zsl":
        val_classes = sorted(random.Random(seed).sample(all_classes, ZSL_VALIDATION_CLASSES))
        held_out = torch.isin(labels, torch.tensor(val_classes))
        train_classes = [index for index in all_classes if index not in set(val_classes)]
        train_mask, val_mask = is_train & ~held_out, held_out
    else:
        raise ValueError("The objective must be 'seen' or 'zsl'.")

    def subset(mask, classes):
        position = torch.full((len(seen_classes),), -1, dtype=torch.long)
        position[classes] = torch.arange(len(classes))
        return cache["features"][mask].to(device), position[labels[mask]].to(device)

    return subset(train_mask, train_classes), subset(val_mask, val_classes), train_classes, val_classes

def make_objective(model_name, embedding, loss, config, task):
    """
    Build the Optuna objective: train the final linear layer on cached features with the trial's
    hyperparameters, report validation accuracy after every epoch for pruning, and return the
    accuracy after the last epoch, since final training keeps the model from its last epoch.
    """

    (train_x, train_y), (val_x, val_y), train_classes, val_classes = task
    if model_name == Models.CNN_EMBED:
        embedding_path = EMBEDDINGS_DIR / config["model"]["embedding_paths"][embedding.value]
        seen_embeddings = torch.load(embedding_path, map_location="cpu", weights_only=True)
    epochs = config["training_args"]["epochs"]

    def objective(trial):
        torch.manual_seed(config["seed"] + trial.number)
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])

        candidates = None
        if model_name == Models.CNN_EMBED:
            # The logit scale only changes the loss for cross-entropy; cosine loss ignores it.
            logit_scale = trial.suggest_float("logit_scale", 1.0, 100.0, log=True) if loss == "cross_entropy" else 1.0
            model = CNNEmbed(seen_embeddings[train_classes], weights=None, logit_scale=logit_scale)
            candidates = seen_embeddings[val_classes].to(device)
        else:
            model = CNNNoEmbed(len(train_classes), weights=None)
        model.backbone = nn.Identity()  # Trials train on cached backbone features.
        model = model.to(device)
        criterion = nn.CosineEmbeddingLoss() if loss == "cosine" else nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

        best_accuracy, best_epoch = 0.0, 0
        for epoch in range(epochs):
            model.train()
            for batch in torch.randperm(len(train_y), device=device).split(batch_size):
                optimizer.zero_grad()
                _, batch_loss = forward_and_loss(model, train_x[batch], train_y[batch], criterion)
                batch_loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                logits = model(val_x) if candidates is None else model(val_x, candidates)
            accuracy = (logits.argmax(dim=1) == val_y).float().mean().item()
            if accuracy > best_accuracy:
                best_accuracy, best_epoch = accuracy, epoch + 1

            trial.report(accuracy, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        # Recorded for analysis; a high learning rate can peak early and then decline.
        trial.set_user_attr("best_epoch", best_epoch)
        trial.set_user_attr("best_epoch_accuracy", best_accuracy)
        return accuracy

    return objective

def tune(model_name, embedding_choice, loss_choice, objective, n_trials):
    """
    Run (or resume) an Optuna study for one experiment and save its best hyperparameters.

    Args:
        model_name (str): "cnn_embed" or "cnn_noembed".
        embedding_choice (str): "1" for Word2Vec or "2" for BERT; ignored for cnn_noembed.
        loss_choice (str): "1" for cross-entropy or "2" for cosine; ignored for cnn_noembed.
        objective (str): "seen" (A, seen-class validation accuracy) or "zsl" (B, zero-shot accuracy
            on held-out seen classes; embedding models only).
        n_trials (int): Number of trials to add to the study.

    Returns:
        dict: Summary also written to src/artifacts/results/<study>_optuna.json, which
            "python -m src.train" accepts as its tuned_params argument.
    """

    config = load_config(f"{model_name}_config")
    if model_name == Models.CNN_EMBED:
        embedding, loss = EMBEDDINGS[str(embedding_choice)], LOSSES[str(loss_choice)]
        study_name = f"{model_name}_{embedding.value}_{loss}_{objective}"
    elif objective == "seen":
        embedding, loss = None, "cross_entropy"
        study_name = f"{model_name}_{objective}"
    else:
        raise ValueError("cnn_noembed cannot score unseen classes; use the 'seen' objective.")

    results_dir = Path(Paths.RESULTS)
    results_dir.mkdir(parents=True, exist_ok=True)
    # A journal file with an open-file lock works on Windows and on shared cluster filesystems.
    log_path = str(results_dir / f"{study_name}_optuna.log")
    storage = JournalStorage(JournalFileBackend(log_path, lock_obj=JournalFileOpenLock(log_path)))
    study = optuna.create_study(
        study_name=study_name, storage=storage, load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config["seed"]),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )

    seen_classes = load_class_split(SPLITS_DIR / config["data"]["seen_classes"])
    task = build_task(cached_features(config), seen_classes, objective, config["seed"])
    study.optimize(make_objective(model_name, embedding, loss, config, task), n_trials=n_trials)

    best = study.best_trial
    summary = {
        "study": study_name,
        "objective": objective,
        "best_accuracy": best.value,
        "best_params": best.params,
        "best_epoch": best.user_attrs["best_epoch"],
        "trials": len(study.trials),
        "pruned_trials": sum(trial.state == optuna.trial.TrialState.PRUNED for trial in study.trials),
    }
    with open(results_dir / f"{study_name}_optuna.json", 'w') as f:
        json.dump(summary, f, indent=2)
    study.trials_dataframe().to_csv(results_dir / f"{study_name}_trials.csv", index=False)

    return summary

if __name__ == "__main__":
    if len(sys.argv) != 6:
        print("Usage: python -m src.tune <model> <embedding_choice> <loss_choice> <seen|zsl> <n_trials>")
        sys.exit(1)
    print(json.dumps(tune(*sys.argv[1:5], int(sys.argv[5])), indent=2))
