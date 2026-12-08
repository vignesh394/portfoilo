"""Unit tests for Excitation Generator, Visualization, and End-to-End Pipeline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.emotion_engine import (
    MAX_SAFE_AMPLITUDE,
    AverageTimingBaseline,
    get_emotion_parameters,
)
from modules.excitation_generator import (
    generate_from_prediction,
    synthesize_harmonic_excitation,
)
from modules.ml_model import predict_rule_based
from modules.text_processor import process_text
from modules.visualization import (
    plot_amplitude_and_timing,
    plot_harmonic_spectrum,
    plot_pitch_contour,
    plot_spectrogram,
    plot_waveform,
)


class TestExcitationAndVisualization(unittest.TestCase):
    """Tests for harmonic signal synthesis, WAV export, and Matplotlib plots."""

    def test_synthesize_harmonic_excitation_safe_and_continuous(self) -> None:
        gen = synthesize_harmonic_excitation(
            f0_hz=150.0,
            harmonic_amplitudes=[1.0, 0.5, 0.25],
            amplitude=1.5,  # intentionally unsafe -> should clamp
            duration_sec=1.2,
            sample_rate=16000,
            fade_in_ms=20.0,
            fade_out_ms=30.0,
            contour_style="rising_expressive",
        )
        self.assertEqual(gen.sample_rate, 16000)
        self.assertAlmostEqual(gen.duration_sec, 1.2, places=2)
        self.assertLessEqual(gen.peak_level, MAX_SAFE_AMPLITUDE + 1e-6)
        self.assertGreater(gen.rms_level, 0.0)
        # Edge fades start and end near zero
        self.assertAlmostEqual(float(abs(gen.waveform[0])), 0.0, places=4)
        self.assertAlmostEqual(float(abs(gen.waveform[-1])), 0.0, places=4)
        self.assertTrue(any("safe limit" in w.lower() for w in gen.warnings))

    def test_generate_from_prediction_and_wav_roundtrip(self) -> None:
        text_res = process_text("Hello, how are you today?")
        happy = get_emotion_parameters("Happy")
        tb = AverageTimingBaseline()
        pred = predict_rule_based(text_res, happy, tb)

        gen = generate_from_prediction(pred, sample_rate=16000)
        self.assertGreater(len(gen.waveform), 16000)
        self.assertLessEqual(gen.peak_level, MAX_SAFE_AMPLITUDE + 1e-6)

        wav_bytes = gen.to_wav_bytes()
        self.assertTrue(wav_bytes.startswith(b"RIFF"))

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "test_excitation.wav"
            gen.save_wav(wav_path)
            self.assertTrue(wav_path.exists())
            sr_read, data_read = wavfile.read(wav_path)
            self.assertEqual(sr_read, 16000)
            self.assertEqual(data_read.dtype, np.int16)
            self.assertEqual(len(data_read), len(gen.waveform))

    def test_all_visualizations_render_cleanly(self) -> None:
        text_res = process_text("Stop! Watch out.")
        angry = get_emotion_parameters("Angry")
        pred = predict_rule_based(text_res, angry, AverageTimingBaseline())
        gen = generate_from_prediction(pred, sample_rate=16000)

        figs = [
            plot_pitch_contour(gen, pred),
            plot_amplitude_and_timing(gen, pred),
            plot_waveform(gen),
            plot_spectrogram(gen),
            plot_harmonic_spectrum(gen.harmonic_amplitudes, pred.f0_hz),
        ]
        try:
            for fig in figs:
                self.assertGreaterEqual(len(fig.axes), 1)
        finally:
            for fig in figs:
                plt.close(fig)


if __name__ == "__main__":
    unittest.main()
