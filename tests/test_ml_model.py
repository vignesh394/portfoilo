"""Unit tests for Module 4: Excitation Parameter Prediction & ML Pipeline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.emotion_engine import AverageTimingBaseline, get_emotion_parameters
from modules.feature_extractor import FEATURE_NAMES, extract_features
from modules.ml_model import (
    MIN_TRAINING_SAMPLES,
    TARGET_COLUMNS,
    ExcitationPredictorModel,
    build_harmonic_profile,
    predict_excitation_parameters,
    predict_rule_based,
)
from modules.text_processor import process_text


class TestExcitationPrediction(unittest.TestCase):
    """Tests for rule-based baseline prediction, ML fallback, and RandomForest training."""

    def test_harmonic_profile_normalized(self) -> None:
        harmonics = build_harmonic_profile(0.65, num_harmonics=6)
        self.assertEqual(len(harmonics), 6)
        self.assertAlmostEqual(sum(harmonics), 1.0, places=3)
        self.assertGreater(harmonics[0], harmonics[-1])

    def test_rule_based_prediction_and_pause_plan(self) -> None:
        text_res = process_text("Hello, please speak slowly.")
        neutral = get_emotion_parameters("Neutral")
        tb = AverageTimingBaseline(
            wpm=105.0,
            avg_word_duration_ms=570.0,
            avg_syllable_duration_ms=230.0,
            short_pause_ms=150.0,
            long_pause_ms=400.0,
        )

        pred = predict_rule_based(text_res, neutral, tb)
        self.assertEqual(pred.prediction_source, "rule_based_baseline")
        self.assertGreater(pred.f0_hz, 0.0)
        self.assertGreater(pred.estimated_total_duration_sec, 0.5)
        pause_labels = [s.label for s in pred.timing_plan if s.segment_type == "pause"]
        self.assertEqual(len(pause_labels), 2)
        self.assertTrue(pause_labels[0].startswith("short_pause"))
        self.assertTrue(pause_labels[1].startswith("long_pause"))

    def test_untrained_ml_falls_back_with_warning(self) -> None:
        text_res = process_text("How are you?")
        happy = get_emotion_parameters("Happy")
        pred = predict_excitation_parameters(
            text_res, happy, ml_model=ExcitationPredictorModel(), use_ml=True
        )
        self.assertEqual(pred.prediction_source, "rule_based_baseline")
        self.assertTrue(
            any("insufficient real target data" in w.lower() for w in pred.warnings)
        )

    def test_ml_rejects_insufficient_samples(self) -> None:
        trainer = ExcitationPredictorModel(min_samples=MIN_TRAINING_SAMPLES)
        X = np.zeros((5, len(FEATURE_NAMES)), dtype=np.float64)
        y = np.zeros((5, len(TARGET_COLUMNS)), dtype=np.float64)
        with self.assertRaises(ValueError):
            trainer.train(X, y)

    def test_ml_train_save_load_and_predict(self) -> None:
        rng = np.random.default_rng(7)
        samples = 20
        emotions = ["Neutral", "Happy", "Sad", "Angry"]
        sentences = [
            "Hello, how are you?",
            "Please pass the water.",
            "Stop right now!",
            "I feel very tired today.",
        ]

        X_rows = []
        y_rows = []
        tb = AverageTimingBaseline()
        for i in range(samples):
            emo = get_emotion_parameters(emotions[i % 4])
            txt = process_text(sentences[i % 4])
            fv = extract_features(txt, emo, tb)
            X_rows.append(fv.to_array())
            y_rows.append(
                np.array(
                    [
                        emo.base_f0_hz + rng.normal(0, 2.0),
                        emo.amplitude,
                        230.0 * emo.syllable_duration_scale,
                        150.0 * emo.pause_duration_scale,
                        400.0 * emo.pause_duration_scale,
                        emo.harmonic_brightness,
                    ],
                    dtype=np.float64,
                )
            )

        trainer = ExcitationPredictorModel(n_estimators=20, min_samples=15)
        metrics = trainer.train(np.vstack(X_rows), np.vstack(y_rows))
        self.assertEqual(metrics.sample_count, 20)
        self.assertTrue(trainer.is_trained)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "excitation_rf_model.joblib"
            trainer.save(model_path)
            loaded = ExcitationPredictorModel.load(model_path)

        pred = predict_excitation_parameters(
            process_text("Hello today!"),
            get_emotion_parameters("Happy"),
            timing_baseline=tb,
            ml_model=loaded,
            use_ml=True,
        )
        self.assertEqual(pred.prediction_source, "random_forest_ml")
        self.assertGreater(pred.f0_hz, 65.0)
        self.assertLessEqual(pred.amplitude, 0.85)

    def test_train_from_ravdess_dataframe_and_origin_note(self) -> None:
        emotions = ["Neutral", "Happy", "Sad", "Angry"]
        rows = []
        for i in range(20):
            emo = emotions[i % 4]
            rows.append(
                {
                    "emotion": emo,
                    "statement_text": (
                        "Kids are talking by the door"
                        if i % 2 == 0
                        else "Dogs are sitting by the door"
                    ),
                    "duration_sec": 3.4 + 0.15 * (i % 4),
                    "mean_f0": 165.0 + 18.0 * (i % 4),
                    "rms_energy": 0.004 + 0.008 * (i % 4),
                    "voiced_fraction": 0.43,
                    "spectral_centroid_mean": 2100.0 + 70.0 * (i % 4),
                    "data_origin": "ravdess_normal_speech",
                }
            )
        ravdess_df = pd.DataFrame(rows)
        self.assertTrue(ExcitationPredictorModel.is_ravdess_dataframe(ravdess_df))

        trainer = ExcitationPredictorModel(n_estimators=20, min_samples=15)
        metrics = trainer.train_from_dataframe(ravdess_df, source_name="ravdess_features.csv")
        self.assertEqual(metrics.sample_count, 20)
        self.assertEqual(metrics.training_data_origin, "ravdess_normal_speech")

        with tempfile.TemporaryDirectory() as tmpdir:
            pkl_path = Path(tmpdir) / "prosody_model.pkl"
            trainer.save(pkl_path)
            loaded = ExcitationPredictorModel.load(pkl_path)

        pred = predict_excitation_parameters(
            process_text("Hello, how are you?"),
            get_emotion_parameters("Happy"),
            ml_model=loaded,
            use_ml=True,
        )
        self.assertEqual(pred.prediction_source, "random_forest_ml")
        self.assertEqual(pred.training_data_origin, "ravdess_normal_speech")
        self.assertTrue(
            any("ravdess normal speech" in w.lower() for w in pred.warnings)
        )


if __name__ == "__main__":
    unittest.main()
