"""Unit tests for Module 2: Emotion-Based Parameter Engine (Phase 3)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.emotion_engine import (
    MAX_SAFE_AMPLITUDE,
    SUPPORTED_EMOTIONS,
    EmotionParameters,
    apply_emotion_to_baseline,
    get_default_emotion_presets,
    get_emotion_parameters,
    load_emotion_presets,
    save_emotion_presets,
    validate_emotion_parameters,
)


class TestEmotionEngine(unittest.TestCase):
    """Tests for emotion presets, validation, baseline modulation, and persistence."""

    def test_default_presets_present_and_coherent(self) -> None:
        presets = get_default_emotion_presets()
        self.assertEqual(set(presets.keys()), set(SUPPORTED_EMOTIONS))
        for name, params in presets.items():
            self.assertEqual(params.emotion, name)
            self.assertLessEqual(params.pitch_min_hz, params.base_f0_hz)
            self.assertLessEqual(params.base_f0_hz, params.pitch_max_hz)
            self.assertLessEqual(params.amplitude, MAX_SAFE_AMPLITUDE)
            self.assertFalse(params.is_customized)

    def test_validation_clamps_unsafe_values_and_inverts(self) -> None:
        unsafe = EmotionParameters(
            emotion="Angry",
            base_f0_hz=500.0,
            pitch_min_hz=250.0,
            pitch_max_hz=150.0,
            pitch_variation=1.5,
            amplitude=1.2,
            speaking_rate_scale=3.0,
            syllable_duration_scale=0.1,
            pause_duration_scale=4.0,
            contour_style="unknown_style",
        )
        validated, warnings = validate_emotion_parameters(unsafe)
        self.assertLessEqual(validated.amplitude, MAX_SAFE_AMPLITUDE)
        self.assertLessEqual(validated.pitch_min_hz, validated.pitch_max_hz)
        self.assertLessEqual(validated.pitch_min_hz, validated.base_f0_hz)
        self.assertLessEqual(validated.base_f0_hz, validated.pitch_max_hz)
        self.assertEqual(validated.contour_style, "steady")
        self.assertGreaterEqual(len(warnings), 4)

    def test_apply_emotion_to_baseline_scales_relative_to_user_pitch(self) -> None:
        happy = get_emotion_parameters("Happy")
        result = apply_emotion_to_baseline(
            happy,
            baseline_f0_hz=180.0,
            baseline_syllable_sec=0.20,
            baseline_pause_sec=0.40,
            baseline_wpm=120.0,
        )
        # Happy default base F0 is higher than Neutral (165 vs 130), so effective F0 > 180
        self.assertGreater(result["effective_f0_hz"], 180.0)
        self.assertAlmostEqual(
            result["effective_syllable_duration_sec"],
            0.20 * happy.syllable_duration_scale,
            places=4,
        )
        self.assertAlmostEqual(
            result["effective_pause_duration_sec"],
            0.40 * happy.pause_duration_scale,
            places=4,
        )
        self.assertAlmostEqual(
            result["effective_wpm"],
            round(120.0 * happy.speaking_rate_scale, 1),
            places=1,
        )

    def test_save_and_load_custom_presets(self) -> None:
        presets = get_default_emotion_presets()
        presets["Sad"].base_f0_hz = 112.0
        presets["Sad"].amplitude = 0.40
        presets["Sad"].is_customized = True

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "emotion_config.json"
            save_emotion_presets(presets, cfg_path)
            loaded = load_emotion_presets(cfg_path)

        self.assertEqual(loaded["Sad"].base_f0_hz, 112.0)
        self.assertEqual(loaded["Sad"].amplitude, 0.40)
        self.assertTrue(loaded["Sad"].is_customized)

    def test_unsupported_emotion_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            get_emotion_parameters("Excited")


if __name__ == "__main__":
    unittest.main()
