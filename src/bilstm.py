import random
from collections import Counter

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils.rnn import pack_padded_sequence

from src.evaluation import calculate_metrics


SEED = 42
MAX_LENGTH = 64
MAX_VOCAB_SIZE = 20000
BATCH_SIZE = 64
EMBEDDING_DIM = 128
HIDDEN_DIM = 128
DROPOUT = 0.3
LEARNING_RATE = 0.001
EPOCHS = 15
PATIENCE = 3

PAD_ID = 0
UNK_ID = 1


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def build_vocab(texts):

    counter = Counter()

    for text in texts:
        counter.update(text.split())

    vocab = {
        "<pad>": PAD_ID,
        "<unk>": UNK_ID,
    }

    for word, count in counter.most_common():

        if count < 2:
            continue

        if len(vocab) >= MAX_VOCAB_SIZE:
            break

        if word not in vocab:
            vocab[word] = len(vocab)

    return vocab


def encode_texts(texts, vocab):

    sequences = []
    lengths = []

    for text in texts:

        tokens = text.split()[:MAX_LENGTH]

        ids = [
            vocab.get(token, UNK_ID)
            for token in tokens
        ]

        if not ids:
            ids = [UNK_ID]

        lengths.append(len(ids))

        ids += [PAD_ID] * (MAX_LENGTH - len(ids))

        sequences.append(ids)

    return (
        torch.tensor(sequences, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
    )


class BiLSTMClassifier(nn.Module):

    def __init__(self, vocab_size):

        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=EMBEDDING_DIM,
            padding_idx=PAD_ID,
        )

        self.lstm = nn.LSTM(
            input_size=EMBEDDING_DIM,
            hidden_size=HIDDEN_DIM,
            batch_first=True,
            bidirectional=True,
        )

        self.dropout = nn.Dropout(DROPOUT)

        self.classifier = nn.Linear(
            HIDDEN_DIM * 2,
            3,
        )

    def forward(self, x, lengths):

        x = self.embedding(x)

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        _, (hidden, _) = self.lstm(packed)

        hidden = torch.cat(
            (hidden[-2], hidden[-1]),
            dim=1,
        )

        hidden = self.dropout(hidden)

        return self.classifier(hidden)


def select_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():

        try:
            device = torch.device("mps")

            model = BiLSTMClassifier(10).to(device)

            x = torch.tensor([
                [2, 3, 4, 0],
                [5, 6, 0, 0],
            ]).to(device)

            lengths = torch.tensor([3, 2])

            output = model(x, lengths)

            output.square().mean().backward()

            torch.mps.synchronize()

            return device

        except (RuntimeError, NotImplementedError) as error:
            print("MPS fallback:", error)

    return torch.device("cpu")


def predict_scores(model, vocab, texts):

    model.eval()

    device = next(model.parameters()).device

    X, lengths = encode_texts(texts, vocab)

    loader = DataLoader(
        TensorDataset(X, lengths),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    predictions = []

    with torch.inference_mode():

        for batch_x, batch_lengths in loader:

            logits = model(
                batch_x.to(device),
                batch_lengths,
            )

            scores = torch.softmax(
                logits,
                dim=1,
            )

            predictions.append(
                scores.cpu().numpy()
            )

    return np.concatenate(predictions, axis=0)


def fit_bilstm(
    train_texts,
    train_labels,
    val_texts,
    val_labels,
):

    set_seed()

    device = select_device()

    set_seed()

    print("Device:", device)

    if device.type == "cpu":
        torch.set_num_threads(4)

    vocab = build_vocab(train_texts)

    print("Vocabulary size:", len(vocab))

    X, lengths = encode_texts(
        train_texts,
        vocab,
    )

    y = torch.tensor(
        np.asarray(train_labels),
        dtype=torch.long,
    )

    generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        TensorDataset(X, lengths, y),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    model = BiLSTMClassifier(
        vocab_size=len(vocab)
    ).to(device)

    counts = torch.bincount(
        y,
        minlength=3,
    ).float()

    assert torch.all(counts > 0)

    class_weights = len(y) / (3 * counts)

    print("Class weights:", class_weights.tolist())

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    patience_counter = 0

    history = []

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0

        for batch_x, batch_lengths, batch_y in train_loader:

            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            logits = model(
                batch_x,
                batch_lengths,
            )

            loss = criterion(
                logits,
                batch_y,
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            total_loss += loss.item() * len(batch_y)

        train_loss = total_loss / len(y)

        val_scores = predict_scores(
            model,
            vocab,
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

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {train_loss:.4f} | "
            f"Val Accuracy: {metrics['accuracy']:.4f} | "
            f"Val Macro F1: {metrics['macro_f1']:.4f}",
            flush=True,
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
                print("Early stopping")
                break

    model.load_state_dict(best_state)
    model.eval()

    print("Best epoch:", best_epoch)
    print("Best Validation Macro F1:", round(best_f1, 4))

    return (
        model,
        vocab,
        pd.DataFrame(history),
    )


def save_bilstm(model, vocab, path):

    torch.save({
        "vocab": vocab,
        "model_state": {
            key: value.detach().cpu()
            for key, value
            in model.state_dict().items()
        },
    }, path)


def load_bilstm(path, device="cpu"):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    vocab = checkpoint["vocab"]

    model = BiLSTMClassifier(
        vocab_size=len(vocab)
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model = model.to(device)
    model.eval()

    return model, vocab
