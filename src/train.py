import sys
import copy
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

from src.utils.enums.embedding_enums import Embedding

from src.cnn_embed import CNNEmbed, initialize_model as initialize_model_embed
from src.cnn_noembed import initialize_model as initialize_model_noembed

from src.utils.enums.model_name_enums import Models
from src.utils.enums.path_enums import Paths

from src.utils.load_config import load_config
from src.utils.load_data import load_data
from src.utils.load_model import save_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Early stopping: end training once validation loss has not improved for PATIENCE epochs in a row,
# and keep the weights from the epoch with the lowest validation loss. Set THRESHOLD to False to
# train for every epoch and keep the final weights.
THRESHOLD = True
PATIENCE = 3

# The team's tuned hyperparameters for each embedding experiment, keyed by (embedding_choice, loss_choice).
TUNED_PARAMS_FILES = {
    ("1", "1"): "WVCE-Best.json",
    ("1", "2"): "WVCs-Best.json",
    ("2", "1"): "BCE-Best.json",
    ("2", "2"): "BCs-Best.json",
}

def forward_and_loss(model, inputs, labels, criterion):
    if isinstance(model, CNNEmbed) and isinstance(criterion, nn.CosineEmbeddingLoss):
        embeddings = model.encode_images(inputs)
        targets = model.class_embeddings[labels]
        positive_pairs = embeddings.new_ones(labels.shape)
        loss = criterion(embeddings, targets, positive_pairs)
        return model.score_embeddings(embeddings), loss
    logits = model(inputs)
    return logits, criterion(logits, labels)

def test_model(model, test_data, criterion):
    """
    Test the given model using the provided data loader and loss criterion.

    Args:
        model (_type_): _description_
        test_data (_type_): _description_
        criterion (_type_): _description_
    """
    
    running_test_loss = 0
    running_test_accuracy = 0
    model.eval()
    with torch.no_grad():
        for inputs, labels in tqdm(test_data, desc="Validation", unit="batch", leave=False, mininterval=1.0):
            inputs, labels = inputs.to(device), labels.to(device)
            
            correct = 0
            total = 0
            
            logits, loss = forward_and_loss(model, inputs, labels, criterion)
            running_test_loss += loss.item()
            
            _, predictions = torch.max(torch.softmax(logits, dim=1), 1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()
            running_test_accuracy += correct / total
            
    test_loss = running_test_loss / len(test_data)
    test_accuracy = running_test_accuracy / len(test_data)
    
    return test_loss, test_accuracy

def train_model(model, train_data, test_data, criterion, optimizer, epochs, scheduler=None):
    """
    Train the given model using the provided data loader, loss criterion, and optimizer for up to a specified number of epochs.
    With THRESHOLD on, stops early once validation loss has not improved for PATIENCE epochs, and keeps the best epoch's weights.

    Args:
        model (nn.Module): The model we are training
        train_data (dl.DataLoader): The data loader containing the training data
        test_data (dl.DataLoader): The data loader evaluated after each epoch (the validation partition)
        criterion (nn.Module): The loss function used compute the loss
        optimizer (torch.optim.Optimizer): The optimizer used to update the model's parameters
        epochs (int): The maximum number of epochs we will train over
        scheduler (torch.optim.lr_scheduler.LRScheduler, optional): Stepped once per epoch. Defaults to None.
    """

    train_losses = []
    test_losses = []
    test_accuracies = []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(epochs):
        running_train_loss = 0
        model.train()
        for inputs, labels in tqdm(train_data, desc=f"Epoch {epoch+1}/{epochs}", unit="batch", mininterval=1.0):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            _, loss = forward_and_loss(model, inputs, labels, criterion)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item()
        if scheduler is not None:
            scheduler.step()

        running_test_loss, running_test_accuracy = test_model(model, test_data, criterion)

        train_losses.append(running_train_loss / len(train_data))
        test_losses.append(running_test_loss)
        test_accuracies.append(running_test_accuracy)
                
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Training Loss: {train_losses[-1]:.4f}, "
            f"Test Loss: {running_test_loss:.4f}, "
            f"Test Accuracy: {running_test_accuracy:.4f}"
        )

        if running_test_loss < best_loss:
            best_loss, best_epoch, best_state = running_test_loss, epoch + 1, copy.deepcopy(model.state_dict())
        elif THRESHOLD and epoch + 1 - best_epoch >= PATIENCE:
            print(f"Stopped early after epoch {epoch + 1}: validation loss has not improved since epoch {best_epoch}.")
            break

    if THRESHOLD and best_state is not None:
        model.load_state_dict(best_state)
        print(f"Kept the weights from epoch {best_epoch}, which had the lowest validation loss.")

    return train_losses, test_losses, test_accuracies

def save_metrics(train_losses, test_losses, test_accuracies, filename="metrics"):
    """
    Save the training and testing metrics to a JSON file.

    Args:
        train_losses (list): List of training losses for each epoch.
        test_losses (list): List of testing losses for each epoch.
        test_accuracies (list): List of testing accuracies for each epoch.
        filename (str, optional): Name of the JSON file to save the metrics. Defaults to "metrics".
    """
    
    output_path = Path(Paths.RESULTS) / f"{filename}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    metrics = {
        "train_losses": train_losses,
        "test_losses": test_losses,
        "test_accuracies": test_accuracies
    }
    
    with open(output_path, 'w') as f:
        json.dump(metrics, f)

def train_experiment(experimentname, criterion, model, config, modelArchitecture, embeddingModel):
    """
    Run the experiment: trains models, saves results.
    """
    
    torch.manual_seed(config["seed"])
    model = model.to(device)
    
    data_config = config["data"]
    training_args = config["training_args"]
    hyperparameters = config["hyperparameters"]
    
    # The seen-class test partition is held out for src/evalutate.py.
    print("Loading the Data")
    train_loader, val_loader, _, num_classes = load_data(data_config, training_args["batch_size"], config["seed"])
    print("Data Loaded")
    model_classes = model.class_embeddings.shape[0] if isinstance(model, CNNEmbed) else model.classifier.out_features
    if model_classes != num_classes:
        raise ValueError(f"The model predicts {model_classes} classes but there are {num_classes} seen classes.")

    print(f"Device: {device} | Training batches: {len(train_loader)} | Validation batches: {len(val_loader)}", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=hyperparameters["learning_rate"], weight_decay=hyperparameters["weight_decay"])

    epochs = training_args["epochs"]
    if hyperparameters["lr_schedule"] == "cosine":
        # The learning rate reaches zero after cosine_epochs, so training cannot usefully continue past it.
        epochs = min(epochs, hyperparameters["cosine_epochs"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif hyperparameters["lr_schedule"] == "constant":
        scheduler = None
    else:
        raise ValueError("hyperparameters.lr_schedule must be 'constant' or 'cosine'.")

    train_losses, test_losses, test_accuracies = train_model(model, train_loader, val_loader, criterion, optimizer, epochs, scheduler)
    
    print("Model Trained, Saving Metrics")
    
    save_metrics(train_losses, test_losses, test_accuracies, filename=f"{experimentname}_metrics")
    
    print("Saving Model")
    
    save_model(model, f"{experimentname}_model", modelArchitecture, config=config, experimentName=experimentname, embeddingModel=embeddingModel)

def default_tuned_params(model_name, embedding_choice, loss_choice):
    """
    Find the team's tuned hyperparameters for an experiment in src/artifacts/tuned_params.

    Args:
        model_name (str): "cnn_embed" or "cnn_noembed".
        embedding_choice (str): "1" for Word2Vec or "2" for BERT.
        loss_choice (str): "1" for cross-entropy or "2" for cosine.

    Returns:
        str | None: Path to the tuned hyperparameters file, or None for cnn_noembed, which has none
            and uses its configuration.
    """

    file_name = TUNED_PARAMS_FILES.get((str(embedding_choice), str(loss_choice)))
    if model_name != Models.CNN_EMBED or file_name is None:
        print("No tuned hyperparameters for this experiment; using its configuration.", flush=True)
        return None
    path = Path(Paths.TUNED_PARAMS) / file_name
    if not path.is_file():
        raise FileNotFoundError(f"Missing tuned hyperparameters: {path}")
    return str(path)

def apply_tuned_params(config, tuned_params):
    """
    Override configuration values with tuned hyperparameters.

    Args:
        config (dict): Loaded model configuration, updated in place.
        tuned_params (str | None): Path to a tuned hyperparameters JSON file, or None. Reads the team's
            src/artifacts/tuned_params files ("params") and src/tune.py output ("best_params").
    """

    if tuned_params is None:
        return
    with open(tuned_params) as f:
        saved = json.load(f)
    best_params = saved["params"] if "params" in saved else saved["best_params"]
    applied = {}
    for section, key in (("hyperparameters", "learning_rate"), ("hyperparameters", "weight_decay"),
                         ("hyperparameters", "label_smoothing"), ("hyperparameters", "lr_schedule"),
                         ("training_args", "batch_size"), ("model", "logit_scale")):
        if key in best_params:
            config[section][key] = best_params[key]
            applied[key] = best_params[key]
    print(f"Using tuned hyperparameters from {tuned_params}: {applied}", flush=True)
    ignored = set(best_params) - set(applied)
    if ignored:
        print(f"Warning: tuned hyperparameters not supported by training were ignored: {sorted(ignored)}", flush=True)

def initializer(model_name, embedding_choice, loss_choice, tuned_params=None):
    embeddingModel = None
    
    if model_name == Models.CNN_EMBED:
        modelArchitecture = Models.CNN_EMBED
        config = load_config(f"{Models.CNN_EMBED}_config")
        apply_tuned_params(config, tuned_params)
        
        if str(embedding_choice) == "1":
            embeddingModel = Embedding.WORD2VEC
            model = initialize_model_embed(Embedding.WORD2VEC, config)
        elif str(embedding_choice) == "2":
            embeddingModel = Embedding.BERT
            model = initialize_model_embed(Embedding.BERT, config)
        elif str(embedding_choice) == "3":
            embeddingModel = Embedding.GLOVE
            model = initialize_model_embed(Embedding.GLOVE, config)
        else:
            print("Invalid embedding choice. Please select 1, 2, or 3.")
            sys.exit(1)
        
        if str(loss_choice) == "1":
            criterion = nn.CrossEntropyLoss(label_smoothing=config["hyperparameters"]["label_smoothing"])
        elif str(loss_choice) == "2":
            criterion = nn.CosineEmbeddingLoss()
        else:
            print("Invalid loss choice. Please select either 1 or 2.")
            sys.exit(1)
    
    else:
        modelArchitecture = Models.CNN_NOEMBED
        config = load_config(f"{Models.CNN_NOEMBED}_config")
        apply_tuned_params(config, tuned_params)
        
        model = initialize_model_noembed(config)
        criterion = nn.CrossEntropyLoss(label_smoothing=config["hyperparameters"]["label_smoothing"])
        
    return criterion, model, config, modelArchitecture, embeddingModel

if __name__ == "__main__":
    # python -m src.train <experiment_name> <model> <embedding_choice> <loss_choice> [tuned_params.json]
    # Without a file, uses the experiment's file in src/artifacts/tuned_params.
    if len(sys.argv) not in (5, 6):
        sys.exit(1)
    else:
        model_name, embedding_choice, loss_choice = sys.argv[2:5]
        tuned_params = sys.argv[5] if len(sys.argv) == 6 else default_tuned_params(model_name, embedding_choice, loss_choice)
        train_experiment(sys.argv[1], *initializer(model_name, embedding_choice, loss_choice, tuned_params))
