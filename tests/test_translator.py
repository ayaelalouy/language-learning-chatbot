import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

from translation_service import Translator, DEFAULT_MODELS, MODEL_REVISIONS, load_model


class Batch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, text, **kwargs):
        return Batch(input_ids=text)

    def decode(self, output, **kwargs):
        return output


class FakeModel:
    def __init__(self, name):
        self.name = name

    def generate(self, input_ids, **kwargs):
        return [f"{self.name}: {input_ids}"]


class TranslationTests(unittest.TestCase):
    def test_official_models_use_safetensors(self):
        tokenizer = MagicMock()
        model = MagicMock()
        fake = SimpleNamespace(AutoTokenizer=tokenizer, AutoModelForSeq2SeqLM=model)
        with patch.dict("sys.modules", {"transformers": fake}):
            for name in DEFAULT_MODELS.values():
                load_model(name, "cpu")
                revision = {"revision": MODEL_REVISIONS[name]} if name in MODEL_REVISIONS else {}
                tokenizer.from_pretrained.assert_called_with(name, **revision)
                model.from_pretrained.assert_called_with(name, use_safetensors=True, **revision)

    def test_both_directions_and_cache(self):
        loaded = []

        def loader(name, device):
            loaded.append(name)
            return FakeTokenizer(), FakeModel(name)

        translator = Translator(device="cpu", loader=loader)
        with patch.dict("sys.modules", {"torch": SimpleNamespace(no_grad=nullcontext)}):
            self.assertEqual(translator.translate("Hello", "en-fr"),
                             DEFAULT_MODELS["en-fr"] + ": Hello")
            self.assertEqual(translator.translate("Bonjour", "fr-en"),
                             DEFAULT_MODELS["fr-en"] + ": Bonjour")
            translator.translate("Good morning", "en-fr")
        self.assertEqual(loaded, [DEFAULT_MODELS["en-fr"], DEFAULT_MODELS["fr-en"]])

    def test_invalid_direction_and_empty_text(self):
        translator = Translator(device="cpu")
        with self.assertRaises(ValueError):
            translator.translate("Hello", "unknown")
        self.assertEqual(translator.translate("  ", "en-fr"), "")


if __name__ == "__main__":
    unittest.main()
