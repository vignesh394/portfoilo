"""RAVDESS Audio Feature Extraction Script (.wav -> .csv).

Scans a local RAVDESS dataset directory (flat or Actor_XX subdirectories),
maps RAVDESS emotion codes to project emotion labels (Neutral, Happy, Sad, Angry),
extracts acoustic prosody and energy descriptors via Librosa and NumPy, and
exports a clean CSV dataset for downstream ML training.

Important research note:
RAVDESS contains normal human speech recordings, NOT oral-articulated speech
prosthesis recordings. Extracted targets serve only as an initial prosodic
reference dataset.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd

DEFAULT_RAVDESS_INPUT_DIR = Path(r"C:\Users\Vignesh S\Downloads\Audio_Speech_Actors_01-24")

RAVDESS_EMOTION_LABELS: dict[str, str] = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

DEFAULT_PROJECT_EMOTION_MAP: dict[str, str] = {
    "01": "Neutral",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
}

RAVDESS_INTENSITY_MAP: dict[str, str] = {
    "01": "normal",
    "02": "strong",
}

RAVDESS_STATEMENT_MAP: dict[str, str] = {
    "01": "Kids are talking by the door",
    "02": "Dogs are sitting by the door",
}

RAVDESS_VOCAL_CHANNEL_MAP: dict[str, str] = {
    "01": "speech",
    "02": "song",
}

CSV_COLUMNS: list[str] = [
    "file_name",
    "relative_path",
    "actor_id",
    "actor_gender",
    "vocal_channel",
    "emotion_code",
    "raw_ravdess_emotion",
    "emotion",
    "intensity_code",
    "intensity",
    "statement_code",
    "statement_text",
    "repetition",
    "sample_rate",
    "duration_sec",
    "mean_f0",
    "std_f0",
    "min_f0",
    "max_f0",
    "voiced_fraction",
    "rms_energy",
    "mean_energy",
    "energy_std",
    "spectral_centroid_mean",
    "f0_method",
    "data_origin",
]


@dataclass
class RavdessMetadata:
    """Parsed metadata fields from a standard 7-part RAVDESS filename."""

    modality_code: str
    vocal_channel_code: str
    vocal_channel: str
    emotion_code: str
    raw_ravdess_emotion: str
    emotion: str
    intensity_code: str
    intensity: str
    statement_code: str
    statement_text: str
    repetition: int
    actor_id: int
    actor_gender: str


@dataclass
class ExtractionSummary:
    """Summary statistics from a RAVDESS batch extraction run."""

    input_dir: str
    output_csv: str
    total_wav_found: int
    processed_count: int
    skipped_invalid_name: int
    skipped_unmapped_emotion: int
    skipped_vocal_channel: int
    failed_count: int
    emotion_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def parse_ravdess_filename(
    wav_path: Path,
    include_calm_as_neutral: bool = False,
    include_song: bool = False,
) -> tuple[RavdessMetadata | None, str | None]:
    """Parse a RAVDESS filename into metadata or return a skip reason.

    Standard RAVDESS naming format: ``MM-VC-EM-IN-ST-RP-AC.wav``
    Example: ``03-01-05-01-02-01-12.wav``
    """
    parts = wav_path.stem.split("-")
    if len(parts) != 7 or not all(p.isdigit() and len(p) == 2 for p in parts):
        return None, "invalid_filename"

    modality, vocal_ch, emotion_code, intensity_code, statement_code, rep_code, actor_code = parts

    if vocal_ch not in RAVDESS_VOCAL_CHANNEL_MAP:
        return None, "invalid_filename"
    if not include_song and vocal_ch != "01":
        return None, "skipped_vocal_channel"

    emotion_map = dict(DEFAULT_PROJECT_EMOTION_MAP)
    if include_calm_as_neutral:
        emotion_map["02"] = "Neutral"

    if emotion_code not in emotion_map:
        return None, "unmapped_emotion"

    actor_id = int(actor_code)
    actor_gender = "male" if actor_id % 2 == 1 else "female"

    meta = RavdessMetadata(
        modality_code=modality,
        vocal_channel_code=vocal_ch,
        vocal_channel=RAVDESS_VOCAL_CHANNEL_MAP[vocal_ch],
        emotion_code=emotion_code,
        raw_ravdess_emotion=RAVDESS_EMOTION_LABELS.get(emotion_code, "unknown"),
        emotion=emotion_map[emotion_code],
        intensity_code=intensity_code,
        intensity=RAVDESS_INTENSITY_MAP.get(intensity_code, "unknown"),
        statement_code=statement_code,
        statement_text=RAVDESS_STATEMENT_MAP.get(statement_code, ""),
        repetition=int(rep_code),
        actor_id=actor_id,
        actor_gender=actor_gender,
    )
    return meta, None


def extract_acoustic_features(
    wav_path: Path,
    sample_rate: int = 16000,
    fmin: float = 65.0,
    fmax: float = 400.0,
    f0_method: str = "yin",
) -> dict[str, Any]:
    """Extract duration, F0 stats, RMS energy, voiced fraction, and spectral centroid."""
    y, sr = librosa.load(str(wav_path), sr=sample_rate, mono=True)
    if y.size == 0:
        raise ValueError("Audio file contains zero samples.")

    duration_sec = float(len(y) / float(sr))
    frame_length = min(2048, max(256, len(y)))
    hop_length = max(64, frame_length // 4)

    rms_frames = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    rms_energy = float(np.mean(rms_frames)) if rms_frames.size > 0 else 0.0
    energy_std = float(np.std(rms_frames)) if rms_frames.size > 0 else 0.0

    centroid_frames = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=frame_length, hop_length=hop_length
    )[0]
    spectral_centroid_mean = (
        float(np.mean(centroid_frames)) if centroid_frames.size > 0 else float("nan")
    )

    if f0_method == "pyin":
        f0_vals, voiced_flags, _ = librosa.pyin(
            y,
            fmin=fmin,
            fmax=fmax,
            sr=sr,
            frame_length=frame_length,
            hop_length=hop_length,
        )
        valid_mask = np.asarray(voiced_flags, dtype=bool) & np.isfinite(f0_vals)
        voiced_f0 = f0_vals[valid_mask]
        voiced_fraction = float(np.mean(valid_mask)) if valid_mask.size > 0 else 0.0
    else:
        f0_vals = librosa.yin(
            y,
            fmin=fmin,
            fmax=fmax,
            sr=sr,
            frame_length=frame_length,
            hop_length=hop_length,
        )
        n_frames = min(len(f0_vals), len(rms_frames))
        f0_vals = f0_vals[:n_frames]
        rms_aligned = rms_frames[:n_frames]
        rms_threshold = max(1e-4, 0.08 * float(np.max(rms_aligned))) if rms_aligned.size > 0 else 1e-4
        valid_mask = (
            np.isfinite(f0_vals)
            & (rms_aligned > rms_threshold)
            & (f0_vals > fmin * 1.02)
            & (f0_vals < fmax * 0.98)
        )
        voiced_f0 = f0_vals[valid_mask]
        voiced_fraction = float(np.mean(valid_mask)) if n_frames > 0 else 0.0

    if voiced_f0.size > 0:
        mean_f0 = round(float(np.mean(voiced_f0)), 3)
        std_f0 = round(float(np.std(voiced_f0)), 3)
        min_f0 = round(float(np.min(voiced_f0)), 3)
        max_f0 = round(float(np.max(voiced_f0)), 3)
    else:
        mean_f0 = float("nan")
        std_f0 = float("nan")
        min_f0 = float("nan")
        max_f0 = float("nan")

    return {
        "sample_rate": int(sr),
        "duration_sec": round(duration_sec, 4),
        "mean_f0": mean_f0,
        "std_f0": std_f0,
        "min_f0": min_f0,
        "max_f0": max_f0,
        "voiced_fraction": round(voiced_fraction, 4),
        "rms_energy": round(rms_energy, 6),
        "mean_energy": round(rms_energy, 6),
        "energy_std": round(energy_std, 6),
        "spectral_centroid_mean": (
            round(spectral_centroid_mean, 2)
            if np.isfinite(spectral_centroid_mean)
            else float("nan")
        ),
        "f0_method": f0_method,
    }


def extract_ravdess_dataset(
    input_dir: Path,
    output_csv: Path,
    sample_rate: int = 16000,
    fmin: float = 65.0,
    fmax: float = 400.0,
    f0_method: str = "yin",
    include_calm_as_neutral: bool = False,
    include_song: bool = False,
    max_files: int | None = None,
    verbose: bool = True,
) -> ExtractionSummary:
    """Scan ``input_dir`` for RAVDESS .wav files, extract features, and write CSV."""
    if not input_dir.exists():
        raise FileNotFoundError(f"RAVDESS input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"RAVDESS input path is not a directory: {input_dir}")

    wav_files = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"
    )
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found inside directory: {input_dir}")

    if max_files is not None and max_files > 0:
        wav_files = wav_files[:max_files]

    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    skipped_invalid = 0
    skipped_unmapped = 0
    skipped_channel = 0
    failed_count = 0
    emotion_counts: dict[str, int] = {}

    total = len(wav_files)
    for idx, wav_path in enumerate(wav_files, start=1):
        meta, skip_reason = parse_ravdess_filename(
            wav_path,
            include_calm_as_neutral=include_calm_as_neutral,
            include_song=include_song,
        )
        if skip_reason == "invalid_filename":
            skipped_invalid += 1
            continue
        if skip_reason == "unmapped_emotion":
            skipped_unmapped += 1
            continue
        if skip_reason == "skipped_vocal_channel":
            skipped_channel += 1
            continue
        assert meta is not None

        try:
            feats = extract_acoustic_features(
                wav_path,
                sample_rate=sample_rate,
                fmin=fmin,
                fmax=fmax,
                f0_method=f0_method,
            )
        except Exception as exc:
            failed_count += 1
            warnings.append(f"Failed to process '{wav_path.name}': {exc}")
            continue

        row = {
            "file_name": wav_path.name,
            "relative_path": str(wav_path.relative_to(input_dir)),
            "actor_id": meta.actor_id,
            "actor_gender": meta.actor_gender,
            "vocal_channel": meta.vocal_channel,
            "emotion_code": meta.emotion_code,
            "raw_ravdess_emotion": meta.raw_ravdess_emotion,
            "emotion": meta.emotion,
            "intensity_code": meta.intensity_code,
            "intensity": meta.intensity,
            "statement_code": meta.statement_code,
            "statement_text": meta.statement_text,
            "repetition": meta.repetition,
            **feats,
            "data_origin": "ravdess_normal_speech",
        }
        rows.append(row)
        emotion_counts[meta.emotion] = emotion_counts.get(meta.emotion, 0) + 1

        if verbose and (idx % 25 == 0 or idx == total):
            print(f"Processed {idx}/{total} files (kept {len(rows)} rows)...")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df.to_csv(output_csv, index=False)

    if not rows:
        warnings.append(
            "Zero matching RAVDESS speech files were extracted. "
            "Check filename format (MM-VC-EM-IN-ST-RP-AC.wav) and emotion filters."
        )

    return ExtractionSummary(
        input_dir=str(input_dir),
        output_csv=str(output_csv),
        total_wav_found=total,
        processed_count=len(rows),
        skipped_invalid_name=skipped_invalid,
        skipped_unmapped_emotion=skipped_unmapped,
        skipped_vocal_channel=skipped_channel,
        failed_count=failed_count,
        emotion_counts=emotion_counts,
        warnings=warnings,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for RAVDESS feature extraction."""
    default_csv = Path(__file__).resolve().parents[1] / "dataset" / "ravdess_features.csv"
    parser = argparse.ArgumentParser(
        description="Extract prosodic & acoustic features from RAVDESS .wav files into a CSV."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_RAVDESS_INPUT_DIR,
        help=f"Path to local RAVDESS .wav folder (default: {DEFAULT_RAVDESS_INPUT_DIR}).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=default_csv,
        help=f"Output CSV path (default: {default_csv}).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sample rate for Librosa loading (default: 16000).",
    )
    parser.add_argument(
        "--fmin",
        type=float,
        default=65.0,
        help="Minimum F0 search bound in Hz (default: 65.0).",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=400.0,
        help="Maximum F0 search bound in Hz (default: 400.0).",
    )
    parser.add_argument(
        "--f0-method",
        choices=("yin", "pyin"),
        default="yin",
        help="F0 estimation method: 'yin' (fast batch) or 'pyin' (slower probabilistic).",
    )
    parser.add_argument(
        "--include-calm-as-neutral",
        action="store_true",
        help="Optionally map RAVDESS code '02' (calm) to 'Neutral'.",
    )
    parser.add_argument(
        "--include-song",
        action="store_true",
        help="Include vocal channel '02' (song) files in addition to '01' (speech).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional limit on number of .wav files to scan (useful for quick smoke tests).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        summary = extract_ravdess_dataset(
            input_dir=args.input_dir,
            output_csv=args.output_csv,
            sample_rate=args.sample_rate,
            fmin=args.fmin,
            fmax=args.fmax,
            f0_method=args.f0_method,
            include_calm_as_neutral=args.include_calm_as_neutral,
            include_song=args.include_song,
            max_files=args.max_files,
            verbose=True,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    total_skipped = (
        summary.skipped_invalid_name
        + summary.skipped_unmapped_emotion
        + summary.skipped_vocal_channel
        + summary.failed_count
    )
    print("\n--- RAVDESS Extraction Summary ---")
    print(f"input_dir: {summary.input_dir}")
    print(f"output_csv: {summary.output_csv}")
    print(f"total_wav_found: {summary.total_wav_found}")
    print(f"processed_count: {summary.processed_count}")
    print(f"skipped_total: {total_skipped}")
    print(
        f"  (unmapped_emotion={summary.skipped_unmapped_emotion}, "
        f"invalid_name={summary.skipped_invalid_name}, "
        f"vocal_channel={summary.skipped_vocal_channel}, "
        f"failed_read={summary.failed_count})"
    )
    print(f"emotion_counts: {summary.emotion_counts}")
    for warn in summary.warnings:
        print(f"WARNING: {warn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
