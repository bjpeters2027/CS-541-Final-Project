from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.FrozenResNet import FrozenResNet18
from src.utils.enums.embedding_enums import Embedding
from config import EMBEDDINGS_DIR, SPLITS_DIR


def normalize_embeddings(embeddings: torch.Tensor) -> torch.Tensor:
    if not isinstance(embeddings, torch.Tensor):
        raise TypeError("Class embeddings must be a tensor.")

    if embeddings.ndim != 2 or min(embeddings.shape) < 1:
        raise ValueError("Class embeddings must have shape (num_classes, embedding_dim).")

    if not embeddings.is_floating_point():
        raise TypeError("Class embeddings must be floating point.")

    embeddings = embeddings.detach().to(dtype=torch.float32).clone()

    if not torch.isfinite(embeddings).all():
        raise ValueError("Class embeddings must contain only finite values.")

    norms = embeddings.norm(dim=1, keepdim=True)

    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Class embeddings must have finite, nonzero row norms.")

    return embeddings / norms


def load_archive_vectors(
    archive_path: Path, embedding_type: Embedding | str
) -> dict[str, object]:
    """Read a trusted label lookup archive without changing its vocabulary."""
    embedding_type = Embedding(embedding_type)
    # Preparation archives contain object arrays; load only trusted local files.
    with np.load(archive_path, allow_pickle=True) as archive:
        key = embedding_type.value.lower()
        if "labels" not in archive or key not in archive:
            raise ValueError(f"Embedding archive must contain 'labels' and '{key}'.")
        labels, vectors = archive["labels"], archive[key]
        if (
            labels.ndim != 1 or not labels.size
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != len(labels)
        ):
            raise ValueError("Embedding archive labels must be unique, nonempty strings.")
        if vectors.ndim not in (1, 2) or len(vectors) != len(labels):
            raise ValueError(f"Embedding archive '{key}' must have one vector per label.")
        return {label: vectors[index] for index, label in enumerate(labels)}


def load_class_embeddings(
    embedding_type: Embedding | str, config: Mapping[str, object]
) -> torch.Tensor:
    """Load an explicit tensor or order a trusted preparation archive by seen classes."""
    embedding_type = Embedding(embedding_type)
    model_config = config["model"]
    if not isinstance(model_config, Mapping):
        raise TypeError("config['model'] must be a mapping.")
    paths = model_config.get("embedding_paths", {})
    if not isinstance(paths, Mapping):
        raise TypeError("model.embedding_paths must be a mapping.")
    tensor_path = paths.get(embedding_type.value, "")
    if not isinstance(tensor_path, str):
        raise TypeError(f"model.embedding_paths.{embedding_type.value} must be a string.")
    if tensor_path.strip():
        tensor = torch.load(Path(tensor_path), map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("Class embeddings must be a tensor.")
        return tensor

    archive_name = model_config.get("embedding_archive")
    if not isinstance(archive_name, str) or not archive_name.strip():
        raise ValueError(
            f"Set model.embedding_paths.{embedding_type.value} to a class-embedding .pt file "
            "or set model.embedding_archive to the prepared label_embeddings.npz."
        )
    archive_path = Path(archive_name)
    if not archive_path.is_absolute() and not archive_path.exists():
        archive_path = EMBEDDINGS_DIR / archive_path
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Embedding archive not found: {archive_path}. "
            "Run scripts/06_build_label_embeddings.py first."
        )
    data_config = config["data"]
    if not isinstance(data_config, Mapping):
        raise TypeError("config['data'] must be a mapping.")
    split_name = data_config["seen_classes"]
    if not isinstance(split_name, str) or not split_name.strip():
        raise ValueError("data.seen_classes must be a nonempty path.")
    split_path = Path(split_name)
    if not split_path.is_absolute() and not split_path.exists():
        split_path = SPLITS_DIR / split_path
    with split_path.open(encoding="utf-8") as file:
        split = json.load(file)
    classes = split["classes"] if isinstance(split, dict) else split
    if not isinstance(classes, list) or not classes:
        raise ValueError("Seen-class split must contain a nonempty list of classes.")
    names = []
    for entry in classes:
        if not isinstance(entry, Mapping):
            raise TypeError("Each seen class must be a mapping.")
        name = entry.get("class_name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each seen class must have a nonempty class_name.")
        names.append(name)

    vectors = load_archive_vectors(archive_path, embedding_type)
    missing = [name for name in names if name not in vectors or vectors[name] is None]
    if missing:
        raise ValueError(f"Missing {embedding_type.value} embeddings for seen classes: {missing}")
    rows = []
    for name in names:
        try:
            vector = np.asarray(vectors[name], dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {embedding_type.value} vector for {name!r}.") from exc
        if vector.ndim != 1 or not vector.size:
            raise ValueError(f"Embedding vector for {name!r} must be nonempty and one-dimensional.")
        if rows and vector.shape != rows[0].shape:
            raise ValueError(f"Embedding dimension mismatch for {name!r}.")
        rows.append(vector)
    return torch.from_numpy(np.stack(rows))


class CNNEmbed(nn.Module):
    """Map frozen CNN features into a fixed class-label embedding space."""

    class_embeddings: torch.Tensor

    def __init__(
        self,
        class_embeddings: torch.Tensor,
        weights: str | None = "IMAGENET1K_V1",
    ) -> None:
        super().__init__()
        if weights is not None and not isinstance(weights, str):
            raise TypeError("weights must be a ResNet-18 weight name or None.")

        self.register_buffer("class_embeddings", normalize_embeddings(class_embeddings))
        self.backbone = FrozenResNet18(weights=weights)
        self.projection = nn.Linear(
            self.backbone.output_dim, self.class_embeddings.shape[1]
        )

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Return unit-length image embeddings for cosine-loss training."""
        return F.normalize(self.projection(self.backbone(images)), dim=1)

    def score_embeddings(
        self,
        image_embeddings: torch.Tensor,
        candidate_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score the training vocabulary or a replacement zero-shot vocabulary."""
        candidates = self.class_embeddings
        if candidate_embeddings is not None:
            candidates = normalize_embeddings(candidate_embeddings)
            if candidates.shape[1] != self.projection.out_features:
                raise ValueError("Candidate embeddings must match the projection dimension.")
        candidates = candidates.to(image_embeddings)
        return F.normalize(image_embeddings, dim=1) @ candidates.T

    def forward(
        self,
        images: torch.Tensor,
        candidate_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return cosine-similarity logits, not softmax probabilities."""
        return self.score_embeddings(self.encode_images(images), candidate_embeddings)


def initialize_model(
    embedding_type: Embedding | str, config: Mapping[str, object]
) -> CNNEmbed:
    """Load fixed class embeddings and build their trainable image projection."""
    embedding_type = Embedding(embedding_type)
    model_config = config["model"]
    if not isinstance(model_config, Mapping):
        raise TypeError("config['model'] must be a mapping.")

    if model_config["backbone"] != "resnet18":
        raise ValueError("CNNEmbed supports only resnet18 backbone.")


    class_embeddings = load_class_embeddings(embedding_type, config)
    
    weights = model_config["weights"]
    if weights is not None and not isinstance(weights, str):
        raise TypeError("model.weights must be a ResNet-18 weight name or None.")
    return CNNEmbed(class_embeddings, weights=weights)