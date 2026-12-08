"""Unit tests for the RAVDESS .wav -> .csv feature extraction script."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.extract_ravdess_features import (
    CSV_COLUMNS,
    DEFAULT_RAVDESS_INPUT_DIR,
    build_arg_parser,
    extract_ravdess_dataset,
    main,
    parse_ravdess_filename,
)


def _write_test_wav(path: Path, f0_hz: float, duration_sec: float = 1.0, sr: int = 16000) -> None:
    """Write a synthetic voiced+silence 16-bit PCM WAV file for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float64) / sr
    signal = 0.25 * np.sin(2.0 * np.pi * f0_hz * t) + 0.12 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
    # Add 20% leading silence to test voiced_fraction < 1.0
    silence_n = int(0.2 * len(signal))
    signal[:silence_n] = 0.0
    pcm = (np.clip(signal, -0.85, 0.85) * 32767.0).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


class TestRavdessExtractor(unittest.TestCase):
    """Tests for RAVDESS filename parsing and acoustic CSV extraction."""

    def test_parse_ravdess_filename_mappings_and_skips(self) -> None:
        meta_angry, err = parse_ravdess_filename(Path("03-01-05-02-02-01-12.wav"))
        self.assertIsNone(err)
        self.assertIsNotNone(meta_angry)
        self.assertEqual(meta_angry.emotion, "Angry")
        self.assertEqual(meta_angry.intensity, "strong")
        self.assertEqual(meta_angry.actor_id, 12)
        self.assertEqual(meta_angry.actor_gender, "female")
        self.assertEqual(meta_angry.statement_text, "Dogs are sitting by the door")

        # Fearful ('06') is skipped by default
        meta_fear, err_fear = parse_ravdess_filename(Path("03-01-06-01-01-01-01.wav"))
        self.assertIsNone(meta_fear)
        self.assertEqual(err_fear, "unmapped_emotion")

        # Calm ('02') is skipped unless include_calm_as_neutral=True
        _, err_calm = parse_ravdess_filename(Path("03-01-02-01-01-01-01.wav"))
        self.assertEqual(err_calm, "unmapped_emotion")
        meta_calm, err_calm_inc = parse_ravdess_filename(
            Path("03-01-02-01-01-01-01.wav"), include_calm_as_neutral=True
        )
        self.assertIsNone(err_calm_inc)
        self.assertEqual(meta_calm.emotion, "Neutral")

        # Song ('02' vocal channel) skipped by default
        _, err_song = parse_ravdess_filename(Path("03-02-03-01-01-01-01.wav"))
        self.assertEqual(err_song, "skipped_vocal_channel")

        # Invalid filename
        _, err_bad = parse_ravdess_filename(Path("not_ravdess.wav"))
        self.assertEqual(err_bad, "invalid_filename")

    def test_extract_ravdess_dataset_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = Path(tmpdir) / "ravdess"
            out_csv = Path(tmpdir) / "out" / "ravdess_features.csv"

            # Valid speech files across Actor subfolders
            _write_test_wav(raw_dir / "Actor_01" / "03-01-01-01-01-01-01.wav", f0_hz=130.0)
            _write_test_wav(raw_dir / "Actor_02" / "03-01-03-02-02-01-02.wav", f0_hz=200.0)
            _write_test_wav(raw_dir / "Actor_03" / "03-01-05-02-01-02-03.wav", f0_hz=175.0)
            # Skipped files
            _write_test_wav(raw_dir / "Actor_01" / "03-01-06-01-01-01-01.wav", f0_hz=160.0)
            _write_test_wav(raw_dir / "Actor_01" / "03-02-03-01-01-01-01.wav", f0_hz=190.0)
            _write_test_wav(raw_dir / "Actor_01" / "bad_name.wav", f0_hz=150.0)

            summary = extract_ravdess_dataset(raw_dir, out_csv, verbose=False)
            self.assertEqual(summary.total_wav_found, 6)
            self.assertEqual(summary.processed_count, 3)
            self.assertEqual(summary.skipped_unmapped_emotion, 1)
            self.assertEqual(summary.skipped_vocal_channel, 1)
            self.assertEqual(summary.skipped_invalid_name, 1)
            self.assertEqual(summary.failed_count, 0)
            self.assertEqual(summary.emotion_counts, {"Neutral": 1, "Happy": 1, "Angry": 1})

            df = pd.read_csv(out_csv)
            self.assertEqual(list(df.columns), CSV_COLUMNS)
            self.assertEqual(len(df), 3)
            self.assertTrue((df["data_origin"] == "ravdess_normal_speech").all())

            # Check F0 accuracy within ~3 Hz on synthetic tones
            happy_f0 = float(df.loc[df["emotion"] == "Happy", "mean_f0"].iloc[0])
            self.assertAlmostEqual(happy_f0, 200.0, delta=4.0)

            # Verify CLI entrypoint works cleanly
            cli_out = Path(tmpdir) / "cli_out.csv"
            exit_code = main(["--input-dir", str(raw_dir), "--output-csv", str(cli_out)])
            self.assertEqual(exit_code, 0)
            self.assertTrue(cli_out.exists())

    def test_missing_or_empty_input_dir_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_dir = Path(tmpdir) / "empty"
            empty_dir.mkdir()
            out_csv = Path(tmpdir) / "out.csv"

            with self.assertRaises(FileNotFoundError):
                extract_ravdess_dataset(Path(tmpdir) / "missing", out_csv, verbose=False)

            with self.assertRaises(FileNotFoundError):
                extract_ravdess_dataset(empty_dir, out_csv, verbose=False)

    def test_default_cli_paths(self) -> None:
        args = build_arg_parser().parse_args([])
        self.assertEqual(args.input_dir, DEFAULT_RAVDESS_INPUT_DIR)
        self.assertEqual(args.output_csv.name, "ravdess_features.csv")
        self.assertEqual(args.output_csv.parent.name, "dataset")


if __name__ == "__main__":
    unittest.main()
