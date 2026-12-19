"""Inference for the Russian experiment, using the bundle exported in Colab."""

import json
import unicodedata
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer


TOXIC_LABELS = ("INSULT", "THREAT", "OBSCENITY")


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.lstm = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(256, len(TOXIC_LABELS))

    def forward(self, token_ids, lengths):
        embeddings = self.embedding(token_ids)
        packed = pack_padded_sequence(embeddings, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.classifier(self.dropout(torch.cat((hidden[-2], hidden[-1]), dim=1)))


class RussianClassifier:
    def __init__(self, bundle_dir):
        bundle_dir = Path(bundle_dir)
        metadata = json.loads((bundle_dir / "model.json").read_text(encoding="utf-8"))
        if metadata["version"] != 1 or tuple(metadata["labels"]) != TOXIC_LABELS:
            raise ValueError("Unsupported Russian model bundle")

        self.thresholds = np.asarray(metadata["thresholds"], dtype=float)
        self.weights = np.asarray(metadata["weights"], dtype=float)
        if (
            self.thresholds.shape != (3,)
            or not np.all((0 <= self.thresholds) & (self.thresholds <= 1))
            or self.weights.shape != (3,)
            or not np.all(self.weights >= 0)
            or not np.isclose(self.weights.sum(), 1.0)
        ):
            raise ValueError("Invalid Russian model thresholds or weights")

        with np.load(bundle_dir / "tfidf.npz") as arrays:
            self.vectorizers = []
            for index, config in enumerate(metadata["tfidf"]):
                config["ngram_range"] = tuple(config["ngram_range"])
                vectorizer = TfidfVectorizer(**config, dtype=np.float32)
                vectorizer.idf_ = arrays[f"idf_{index}"]
                self.vectorizers.append(vectorizer)
            self.coef = arrays["coef"]
            self.intercept = arrays["intercept"]

        self.vocab = metadata["vocab"]
        self.bilstm_max_length = metadata["bilstm_max_length"]
        self.bilstm = BiLSTMClassifier(len(self.vocab) + 2)
        self.bilstm.load_state_dict(
            torch.load(bundle_dir / "bilstm.pt", map_location="cpu", weights_only=True)
        )
        self.bilstm.eval()

        self.rubert_max_length = metadata["rubert_max_length"]
        model_dir = bundle_dir / "rubert"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.rubert = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True
        ).eval()

    @torch.inference_mode()
    def predict_scores(self, text):
        text = " ".join(unicodedata.normalize("NFC", text).split())
        features = hstack(
            [vectorizer.transform([text]) for vectorizer in self.vectorizers], format="csr"
        ).astype(np.float64)
        classic_scores = expit((features @ self.coef.T)[0] + self.intercept)

        ids = [self.vocab.get(word, 1) for word in text.casefold().split()[:self.bilstm_max_length]] or [1]
        bilstm_scores = self.bilstm(torch.tensor([ids]), torch.tensor([len(ids)]))[0].sigmoid().numpy()

        inputs = self.tokenizer(
            text, truncation=True, max_length=self.rubert_max_length, return_tensors="pt"
        )
        rubert_scores = self.rubert(**inputs).logits[0].sigmoid().numpy()
        return np.average([classic_scores, bilstm_scores, rubert_scores], axis=0, weights=self.weights)

    def predict(self, text):
        scores = self.predict_scores(text)
        return [label for label, passed in zip(TOXIC_LABELS, scores >= self.thresholds) if passed] or ["NORMAL"]
