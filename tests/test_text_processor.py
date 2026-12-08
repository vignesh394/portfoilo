"""Unit tests for Module 1: Text and Phoneme Processing (Phase 2)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.text_processor import classify_ipa_phoneme, process_text


class TestTextProcessor(unittest.TestCase):
    """Tests for eSpeak NG phonemization, classification, and edge-case handling."""

    def test_standard_sentence_with_punctuation(self) -> None:
        result = process_text("Hello, how are you feeling today?")
        self.assertTrue(result.is_valid)
        self.assertEqual(result.backend_used, "espeak")
        self.assertEqual(result.word_count, 6)
        self.assertGreaterEqual(result.syllable_count, 8)
        self.assertGreater(result.vowel_count, 0)
        self.assertGreater(result.consonant_count, 0)
        self.assertEqual(result.punctuation_counts[","], 1)
        self.assertEqual(result.punctuation_counts["?"], 1)
        self.assertIn(",", result.sentence_ipa)
        self.assertIn("?", result.sentence_ipa)

    def test_consonant_articulatory_classes_detected(self) -> None:
        # Contains plosives (p, t, k, b, d, g), fricatives (f, v, s, z, θ, ʃ),
        # affricates (tʃ, dʒ), nasals (m, n, ŋ), and approximants (l, ɹ, w, j)
        text = "Stop! Think very fast, my long yellow river church judge."
        result = process_text(text)
        self.assertTrue(result.is_valid)
        self.assertEqual(result.backend_used, "espeak")
        for cls_name in ("vowel", "plosive", "fricative", "affricate", "nasal", "approximant"):
            self.assertGreater(
                result.category_counts[cls_name],
                0,
                f"Expected positive count for class '{cls_name}'",
            )

    def test_empty_and_whitespace_input(self) -> None:
        for empty in ("", "   \n\t "):
            result = process_text(empty)
            self.assertFalse(result.is_valid)
            self.assertEqual(result.word_count, 0)
            self.assertEqual(result.syllable_count, 0)
            self.assertTrue(result.warnings)

    def test_punctuation_only_input(self) -> None:
        result = process_text("?!...")
        self.assertTrue(result.is_valid)
        self.assertEqual(result.word_count, 0)
        self.assertEqual(result.punctuation_counts["?"], 1)
        self.assertEqual(result.punctuation_counts["!"], 1)
        self.assertEqual(result.punctuation_counts["."], 3)
        self.assertTrue(result.warnings)

    def test_contractions_and_unsupported_symbols_graceful(self) -> None:
        result = process_text("I don't know 🚀 42!")
        self.assertTrue(result.is_valid)
        self.assertGreaterEqual(result.word_count, 4)
        self.assertEqual(result.punctuation_counts["!"], 1)
        # Ensure serialization works cleanly
        payload = result.to_dict()
        self.assertIn("words", payload)
        self.assertIn("category_counts", payload)

    def test_fallback_when_espeak_unavailable(self) -> None:
        with patch(
            "modules.text_processor._get_espeak_backend",
            side_effect=RuntimeError("Simulated missing eSpeak"),
        ):
            result = process_text("Hello world!")
        self.assertTrue(result.is_valid)
        self.assertEqual(result.backend_used, "fallback_orthographic")
        self.assertEqual(result.word_count, 2)
        self.assertGreaterEqual(result.syllable_count, 3)
        self.assertTrue(any("fallback" in w.lower() for w in result.warnings))

    def test_classify_ipa_phoneme_categories(self) -> None:
        self.assertEqual(classify_ipa_phoneme("ˈoʊ").category, "vowel")
        self.assertEqual(classify_ipa_phoneme("p").category, "plosive")
        self.assertEqual(classify_ipa_phoneme("θ").category, "fricative")
        self.assertEqual(classify_ipa_phoneme("tʃ").category, "affricate")
        self.assertEqual(classify_ipa_phoneme("ŋ").category, "nasal")
        self.assertEqual(classify_ipa_phoneme("ɹ").category, "approximant")


if __name__ == "__main__":
    unittest.main()
