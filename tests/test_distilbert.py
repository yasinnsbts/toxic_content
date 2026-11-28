import unittest

import torch

from transformers import (
    DistilBertConfig,
    DistilBertForSequenceClassification,
)

from src.distilbert import (
    configure_trainable_layers,
)


class TestDistilBERT(unittest.TestCase):

    def setUp(self):

        config = DistilBertConfig(
            vocab_size=100,
            n_layers=3,
            n_heads=4,
            dim=32,
            hidden_dim=64,
            max_position_embeddings=128,
            num_labels=3,
        )

        self.model = (
            DistilBertForSequenceClassification(
                config
            )
        )

        configure_trainable_layers(
            self.model
        )

    def test_frozen_embeddings(self):

        self.assertTrue(
            all(
                not p.requires_grad
                for p in self.model.distilbert.embeddings.parameters()
            )
        )

    def test_trainable_layers(self):

        layers = (
            self.model.distilbert.transformer.layer
        )

        self.assertTrue(
            all(
                not p.requires_grad
                for p in layers[0].parameters()
            )
        )

        for layer in layers[-2:]:

            self.assertTrue(
                all(
                    p.requires_grad
                    for p in layer.parameters()
                )
            )

        self.assertTrue(
            self.model.classifier.weight.requires_grad
        )

    def test_forward_backward(self):

        input_ids = torch.tensor([
            [2, 3, 4, 5],
            [6, 7, 8, 0],
        ])

        attention_mask = (
            input_ids != 0
        ).long()

        labels = torch.tensor([0, 1])

        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        self.assertEqual(
            tuple(output.logits.shape),
            (2, 3),
        )

        self.assertTrue(
            torch.isfinite(output.loss).item()
        )

        output.loss.backward()

        self.assertIsNotNone(
            self.model.classifier.weight.grad
        )

        self.assertIsNone(
            self.model.distilbert.embeddings.word_embeddings.weight.grad
        )


if __name__ == "__main__":
    unittest.main()
