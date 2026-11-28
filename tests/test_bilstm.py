import unittest

import torch

from src.bilstm import (
    build_vocab,
    encode_texts,
    BiLSTMClassifier,
    PAD_ID,
    UNK_ID,
    MAX_LENGTH,
)


class TestBiLSTM(unittest.TestCase):

    def test_vocabulary(self):

        vocab = build_vocab([
            "hello world",
            "hello friend",
        ])

        self.assertIn("hello", vocab)
        self.assertNotIn("friend", vocab)

    def test_encoding(self):

        vocab = build_vocab([
            "hello hello",
        ])

        X, lengths = encode_texts(
            ["hello unknown"],
            vocab,
        )

        self.assertEqual(
            tuple(X.shape),
            (1, MAX_LENGTH),
        )

        self.assertEqual(lengths[0].item(), 2)
        self.assertEqual(X[0, 1].item(), UNK_ID)
        self.assertEqual(X[0, 2].item(), PAD_ID)

    def test_model_output(self):

        model = BiLSTMClassifier(10)

        x = torch.tensor([
            [2, 3, 4, 0],
            [5, 6, 0, 0],
        ])

        lengths = torch.tensor([3, 2])

        logits = model(x, lengths)

        self.assertEqual(
            tuple(logits.shape),
            (2, 3),
        )

        logits.square().mean().backward()

    def test_padding(self):

        model = BiLSTMClassifier(10)
        model.eval()

        lengths = torch.tensor([3])

        with torch.inference_mode():

            first = model(
                torch.tensor([[2, 3, 4]]),
                lengths,
            )

            second = model(
                torch.tensor([[2, 3, 4, 0, 0]]),
                lengths,
            )

        torch.testing.assert_close(first, second)


if __name__ == "__main__":
    unittest.main()
