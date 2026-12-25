import json
import unittest
from pathlib import Path


class AcceptanceConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(
            Path(__file__).with_name("acceptance.json").read_text(encoding="utf-8")
        )

    def test_required_models_and_modalities(self):
        audio_models = ("google/gemma-4-E2B-it", "google/gemma-4-E4B-it")
        expected = {
            model: ["text", "image_text", "audio_text"] for model in audio_models
        }
        expected["google/gemma-4-31B-it"] = ["text", "image_text"]
        self.assertEqual(self.config["model_type"], "gemma4")
        self.assertEqual(self.config["device"], "metax")
        self.assertEqual(self.config["hardware"], "C550")
        self.assertEqual(set(self.config["required"]), set(expected))
        for model, modalities in expected.items():
            with self.subTest(model=model):
                self.assertCountEqual(self.config["required"][model], modalities)
        self.assertIn("google/gemma-4-26B-A4B-it", self.config["optional"])

    def test_reference_and_timing_protocol(self):
        reference = self.config["reference"]
        self.assertGreaterEqual(reference["text_prompts_per_model_min"], 20)
        self.assertEqual(reference["generation"], "greedy")
        perf = self.config["performance"]
        self.assertEqual(
            (perf["text_input_tokens"], perf["text_output_tokens"]), (2048, 128)
        )
        self.assertEqual((perf["warmup_runs"], perf["measured_runs"]), (1, 3))
        self.assertEqual(perf["aggregate"], "median")
