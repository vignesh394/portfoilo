"""Unit tests for Module 3: Acoustic & Linguistic Feature Extraction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.emotion_engine import AverageTimingBaseline, get_emotion_parameters
from modules.feature_extractor import FEATURE_NAMES, extract_feature_matrix, extract_features
from modules.text_processor import process_text


class TestFeatureExtractor(unittest.TestCase):
    """Tests for fixed-order linguistic, emotion, and timing baseline features."""

    def test_extract_features_values_and_shape(self) -> None:
        text_res = process_text("Hello, how are you today?")
        happy = get_emotion_parameters("Happy")
        tb = AverageTimingBaseline(
            wpm=105.0,
            avg_word_duration_ms=570.0,
            avg_syllable_duration_ms=230.0,
            short_pause_ms=150.0,
            long_pause_ms=400.0,
        )

        fv = extract_features(text_res, happy, tb)
        arr = fv.to_array()
        df = fv.to_dataframe()

        self.assertEqual(len(arr), len(FEATURE_NAMES))
        self.assertEqual(list(df.columns), list(FEATURE_NAMES))
        self.assertEqual(fv.features["word_count"], 5.0)
        self.assertEqual(fv.features["short_pause_punct_count"], 1.0)
        self.assertEqual(fv.features["long_pause_punct_count"], 1.0)
        self.assertEqual(fv.features["is_question"], 1.0)
        self.assertEqual(fv.features["emotion_happy"], 1.0)
        self.assertEqual(fv.features["emotion_neutral"], 0.0)
        self.assertEqual(fv.features["baseline_wpm"], 105.0)
        self.assertEqual(fv.features["baseline_short_pause_ms"], 150.0)

    def test_extract_feature_matrix_batch(self) -> None:
        s1 = (process_text("Please pass the water."), get_emotion_parameters("Neutral"), None)
        s2 = (process_text("Stop right there!"), get_emotion_parameters("Angry"), None)
        mat = extract_feature_matrix([s1, s2])
        self.assertEqual(mat.shape, (2, len(FEATURE_NAMES)))


if __name__ == "__main__":
    unittest.main()
