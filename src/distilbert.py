import random

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from src.preprocessing import LABEL_TO_ID, ID_TO_LABEL
from src.evaluation import calculate_metrics


MODEL_NAME = "distilbert/distilbert-base-uncased"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"

SEED = 42
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 5
PATIENCE = 2

ENCODER_LR = 2e-5
HEAD_LR = 1e-4


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def select_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def configure_trainable_layers(model):

    for param in model.distilbert.parameters():
        param.requires_grad = False

    for layer in model.distilbert.transformer.layer[-2:]:
        for param in layer.parameters():
            param.requires_grad = True

    for module in (
        model.pre_classifier,
        model.classifier,
    ):
        for param in module.parameters():
            param.requires_grad = True

    return model


def build_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        num_labels=3,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        attn_implementation="eager",
        use_safetensors=True,
    )

    model = configure_trainable_layers(model)

    return model, tokenizer


def tokenize_batch(tokenizer, texts, device):

    inputs = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )

    return {
        key: value.to(device)
        for key, value in inputs.items()
    }


def predict_scores(model, tokenizer, texts):

    model.eval()

    device = next(model.parameters()).device

    texts = list(texts)

    predictions = []

    with torch.inference_mode():

        for start in range(0, len(texts), BATCH_SIZE):

            batch = texts[
                start:start + BATCH_SIZE
            ]

            inputs = tokenize_batch(
                tokenizer,
                batch,
                device,
            )

            logits = model(**inputs).logits

            scores = torch.softmax(
                logits,
                dim=1,
            )

            predictions.append(
                scores.cpu().numpy()
            )

    return np.concatenate(
        predictions,
        axis=0,
    )


def fit_distilbert(
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    log_path=None,
):

    set_seed()

    device = select_device()

    if log_path is not None:
        log_path.write_text("", encoding="utf-8")

    def log(message):

        print(message, flush=True)

        if log_path is not None:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(message + "\n")

    log(f"Device: {device}")

    model, tokenizer = build_model()

    model = model.to(device)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    log(f"Total parameters: {total_params}")
    log(f"Trainable parameters: {trainable_params}")

    labels = torch.tensor(
        np.asarray(train_labels),
        dtype=torch.long,
    )

    dataset = list(zip(
        list(train_texts),
        labels.tolist(),
    ))

    generator = torch.Generator().manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    counts = torch.bincount(
        labels,
        minlength=3,
    ).float()

    assert torch.all(counts > 0)

    class_weights = len(labels) / (3 * counts)

    log(f"Class weights: {class_weights.tolist()}")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
    )

    encoder_params = [
        p for p in model.distilbert.parameters()
        if p.requires_grad
    ]

    head_params = (
        list(model.pre_classifier.parameters())
        + list(model.classifier.parameters())
    )

    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_params,
                "lr": ENCODER_LR,
            },
            {
                "params": head_params,
                "lr": HEAD_LR,
            },
        ],
        weight_decay=0.01,
    )

    total_steps = len(loader) * EPOCHS

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    patience_counter = 0

    history = []

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0

        for batch_index, (texts, batch_y) in enumerate(
            loader,
            start=1,
        ):

            inputs = tokenize_batch(
                tokenizer,
                texts,
                device,
            )

            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            logits = model(**inputs).logits

            loss = criterion(
                logits,
                batch_y,
            )

            loss_value = loss.item()

            if not np.isfinite(loss_value):
                raise RuntimeError("Non-finite training loss")

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()
            scheduler.step()

            total_loss += loss_value * len(batch_y)

            if batch_index % 100 == 0:

                log(
                    f"Epoch {epoch:02d} | "
                    f"Batch {batch_index}/{len(loader)} | "
                    f"Loss: {loss_value:.4f}"
                )

        train_loss = total_loss / len(labels)

        val_scores = predict_scores(
            model,
            tokenizer,
            val_texts,
        )

        metrics = calculate_metrics(
            val_labels,
            val_scores,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            **metrics,
        })

        log(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {train_loss:.4f} | "
            f"Val Accuracy: {metrics['accuracy']:.4f} | "
            f"Val Macro F1: {metrics['macro_f1']:.4f}"
        )

        if metrics["macro_f1"] > best_f1:

            best_f1 = metrics["macro_f1"]
            best_epoch = epoch

            best_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            }

            patience_counter = 0

        else:

            patience_counter += 1

            if patience_counter >= PATIENCE:
                log("Early stopping")
                break

    model.load_state_dict(best_state)
    model.eval()

    log(f"Best epoch: {best_epoch}")
    log(f"Best Validation Macro F1: {best_f1:.4f}")

    return (
        model,
        tokenizer,
        pd.DataFrame(history),
    )


def save_distilbert(model, tokenizer, path):

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save_pretrained(
        path,
        safe_serialization=True,
    )

    tokenizer.save_pretrained(path)


def load_distilbert(path, device="cpu"):

    tokenizer = AutoTokenizer.from_pretrained(
        path,
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        local_files_only=True,
        attn_implementation="eager",
        use_safetensors=True,
    )

    model = model.to(device)
    model.eval()

    return model, tokenizer
