import unittest

from src.preprocessing import (
    preprocess_text,
    LABEL_TO_ID,
    ID_TO_LABEL,
)


class TestPreprocessing(unittest.TestCase):

    def test_lowercase(self):
        self.assertEqual(
            preprocess_text("HELLO WORLD"),
            "hello world",
        )

    def test_special_tokens(self):
        self.assertEqual(
            preprocess_text(
                "<user> has <number> <percent>"
            ),
            "has number percent",
        )

    def test_whitespace(self):
        self.assertEqual(
            preprocess_text("  hello    world  "),
            "hello world",
        )

    def test_empty_text(self):
        self.assertEqual(
            preprocess_text(""),
            "",
        )

    def test_label_mapping(self):
        for label, label_id in LABEL_TO_ID.items():
            self.assertEqual(
                ID_TO_LABEL[label_id],
                label,
            )


if __name__ == "__main__":
    unittest.main()
