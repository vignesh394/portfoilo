"""Module 4: Excitation Parameter Prediction & Machine-Learning Pipeline.

Predicts controllable acoustic excitation parameters (F0, pitch contour bounds,
amplitude, harmonic composition, syllable/word/pause durations, speaking rate,
and word-level timing plans) for the Emotion-Adaptive Speech Prosthesis.

Engineering policy:
- Uses the configurable rule-based emotion engine and average timing baseline
  whenever real target data is absent or insufficient.
- Trains Scikit-learn RandomForestRegressor models strictly on real collected
  target data (never fabricated data), with Joblib persistence and clear warnings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from modules.emotion_engine import (
    MAX_F0_HZ,
    MAX_SAFE_AMPLITUDE,
    MIN_F0_HZ,
    MIN_SAFE_AMPLITUDE,
    AverageTimingBaseline,
    EmotionParameters,
    apply_emotion_to_baseline,
    get_default_emotion_presets,
    get_default_timing_baseline,
    validate_emotion_parameters,
    validate_timing_baseline,
)
from modules.feature_extractor import FEATURE_NAMES, extract_features
from modules.text_processor import TextAnalysisResult, process_text

TARGET_COLUMNS: tuple[str, ...] = (
    "f0_hz",
    "amplitude",
    "syllable_duration_ms",
    "short_pause_ms",
    "long_pause_ms",
    "harmonic_brightness",
)

MIN_TRAINING_SAMPLES = 15
NUM_HARMONICS = 6
SHORT_PAUSE_PUNCT = set(",;:")
LONG_PAUSE_PUNCT = set(".?!")


@dataclass
class TimingSegment:
    """Single scheduled word or pause segment for excitation synthesis."""

    segment_type: str  # "word" or "pause"
    label: str
    duration_ms: float
    syllable_count: int
    target_f0_hz: float
    amplitude: float
    phoneme_classes: list[str] = field(default_factory=list)


@dataclass
class ExcitationParameters:
    """Complete predicted excitation specification (hardware-independent)."""

    text: str
    emotion: str
    prediction_source: str  # "rule_based_baseline" or "random_forest_ml"
    f0_hz: float
    pitch_min_hz: float
    pitch_max_hz: float
    pitch_variation: float
    contour_style: str
    amplitude: float
    harmonic_brightness: float
    harmonic_amplitudes: list[float]
    syllable_duration_ms: float
    word_duration_ms: float
    short_pause_ms: float
    long_pause_ms: float
    speaking_rate_wpm: float
    estimated_total_duration_sec: float
    timing_plan: list[TimingSegment]
    training_data_origin: str = "rule_based"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters into a hardware-agnostic dictionary."""
        return asdict(self)


@dataclass
class ModelEvaluationMetrics:
    """Evaluation summary for a trained Scikit-learn excitation regressor."""

    sample_count: int
    train_count: int
    test_count: int
    mae_overall: float
    rmse_overall: float
    r2_overall: float
    mae_by_target: dict[str, float]
    rmse_by_target: dict[str, float]
    trained_at: str
    training_data_origin: str = "custom_target_csv"


RAVDESS_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "emotion",
        "duration_sec",
        "mean_f0",
        "rms_energy",
        "voiced_fraction",
        "spectral_centroid_mean",
    }
)


def build_harmonic_profile(
    brightness: float, num_harmonics: int = NUM_HARMONICS
) -> list[float]:
    """Generate normalized harmonic amplitudes [H1..Hk] from brightness (0.1–1.0)."""
    b = float(np.clip(brightness, 0.1, 1.0))
    # Higher brightness yields slower spectral roll-off across harmonics
    rolloff = 1.65 - 0.95 * b
    raw = np.array([1.0 / ((k + 1) ** rolloff) for k in range(num_harmonics)], dtype=float)
    raw = raw / raw.sum()
    return [round(float(x), 4) for x in raw]


def _build_timing_plan(
    text_analysis: TextAnalysisResult,
    f0_hz: float,
    pitch_min_hz: float,
    pitch_max_hz: float,
    pitch_variation: float,
    contour_style: str,
    amplitude: float,
    syllable_duration_ms: float,
    word_duration_ms: float,
    short_pause_ms: float,
    long_pause_ms: float,
) -> tuple[list[TimingSegment], float]:
    """Construct word-level and pause-level excitation timing schedule."""
    segments: list[TimingSegment] = []
    words = text_analysis.words
    if not words:
        return segments, 0.0

    n_words = len(words)
    is_question = text_analysis.punctuation_counts.get("?", 0) > 0
    span_half = 0.5 * (pitch_max_hz - pitch_min_hz) * pitch_variation

    for idx, w in enumerate(words):
        progress = idx / max(1, n_words - 1) if n_words > 1 else 0.5

        if contour_style == "rising_expressive":
            contour_offset = span_half * (2.0 * progress - 0.8)
        elif contour_style == "falling_gentle":
            contour_offset = span_half * (0.6 - 1.4 * progress)
        elif contour_style == "emphatic_sharp":
            contour_offset = span_half * np.sin(np.pi * progress) * 1.15
        else:  # steady
            contour_offset = span_half * 0.35 * np.sin(np.pi * progress)

        if is_question and idx == n_words - 1:
            contour_offset += max(8.0, 0.10 * f0_hz)

        word_f0 = float(np.clip(f0_hz + contour_offset, pitch_min_hz, pitch_max_hz))

        # Scale word duration gently by syllable count & articulatory phone weights
        syls = max(1, w.syllable_count)
        if w.phonemes:
            avg_weight = float(
                np.mean([ph.relative_duration_weight for ph in w.phonemes])
            )
        else:
            avg_weight = 1.0

        syllable_based_ms = syls * syllable_duration_ms * avg_weight
        # Blend baseline word duration and syllable-weighted duration smoothly
        blended_word_ms = max(140.0, 0.45 * word_duration_ms + 0.55 * syllable_based_ms)

        classes = sorted({ph.category for ph in w.phonemes}) if w.phonemes else ["other"]
        segments.append(
            TimingSegment(
                segment_type="word",
                label=w.clean_word,
                duration_ms=round(blended_word_ms, 1),
                syllable_count=syls,
                target_f0_hz=round(word_f0, 2),
                amplitude=round(amplitude, 3),
                phoneme_classes=classes,
            )
        )

        # Insert pause if trailing punctuation marks a phrase or sentence boundary
        trailing = set(w.trailing_punctuation)
        if trailing & LONG_PAUSE_PUNCT:
            segments.append(
                TimingSegment(
                    segment_type="pause",
                    label=f"long_pause ({w.trailing_punctuation})",
                    duration_ms=round(long_pause_ms, 1),
                    syllable_count=0,
                    target_f0_hz=round(word_f0, 2),
                    amplitude=0.0,
                    phoneme_classes=[],
                )
            )
        elif trailing & SHORT_PAUSE_PUNCT:
            segments.append(
                TimingSegment(
                    segment_type="pause",
                    label=f"short_pause ({w.trailing_punctuation})",
                    duration_ms=round(short_pause_ms, 1),
                    syllable_count=0,
                    target_f0_hz=round(word_f0, 2),
                    amplitude=0.0,
                    phoneme_classes=[],
                )
            )

    total_sec = round(sum(seg.duration_ms for seg in segments) / 1000.0, 3)
    return segments, total_sec


def predict_rule_based(
    text_analysis: TextAnalysisResult,
    emotion_params: EmotionParameters,
    timing_baseline: AverageTimingBaseline | None = None,
) -> ExcitationParameters:
    """Predict acoustic excitation parameters using configurable rules & baseline."""
    validated_emotion, emo_warnings = validate_emotion_parameters(emotion_params)
    tb_raw = timing_baseline if timing_baseline is not None else get_default_timing_baseline()
    tb, tb_warnings = validate_timing_baseline(tb_raw)

    warnings = [*text_analysis.warnings, *emo_warnings, *tb_warnings]

    baseline_applied = apply_emotion_to_baseline(
        validated_emotion,
        timing_baseline=tb,
    )

    f0_hz = float(baseline_applied["effective_f0_hz"])
    pitch_min_hz = float(baseline_applied["effective_pitch_min_hz"])
    pitch_max_hz = float(baseline_applied["effective_pitch_max_hz"])
    amplitude = float(baseline_applied["amplitude"])
    brightness = float(baseline_applied["harmonic_brightness"])

    # Gentle linguistic cues from punctuation
    if text_analysis.punctuation_counts.get("!", 0) > 0:
        f0_hz = min(pitch_max_hz, f0_hz * 1.04)
        amplitude = min(MAX_SAFE_AMPLITUDE, amplitude + 0.04)
    if text_analysis.punctuation_counts.get("?", 0) > 0:
        f0_hz = min(pitch_max_hz, f0_hz * 1.03)

    syllable_ms = float(baseline_applied["effective_syllable_duration_sec"]) * 1000.0
    word_ms = float(baseline_applied["effective_word_duration_sec"]) * 1000.0
    short_pause_ms = float(baseline_applied["effective_pause_duration_sec"]) * 1000.0
    long_pause_ms = float(baseline_applied["effective_long_pause_duration_sec"]) * 1000.0
    effective_wpm = float(baseline_applied["effective_wpm"] or tb.wpm)

    segments, total_sec = _build_timing_plan(
        text_analysis=text_analysis,
        f0_hz=f0_hz,
        pitch_min_hz=pitch_min_hz,
        pitch_max_hz=pitch_max_hz,
        pitch_variation=validated_emotion.pitch_variation,
        contour_style=validated_emotion.contour_style,
        amplitude=amplitude,
        syllable_duration_ms=syllable_ms,
        word_duration_ms=word_ms,
        short_pause_ms=short_pause_ms,
        long_pause_ms=long_pause_ms,
    )

    return ExcitationParameters(
        text=text_analysis.cleaned_text,
        emotion=validated_emotion.emotion,
        prediction_source="rule_based_baseline",
        f0_hz=round(f0_hz, 2),
        pitch_min_hz=round(pitch_min_hz, 2),
        pitch_max_hz=round(pitch_max_hz, 2),
        pitch_variation=round(validated_emotion.pitch_variation, 3),
        contour_style=validated_emotion.contour_style,
        amplitude=round(amplitude, 3),
        harmonic_brightness=round(brightness, 3),
        harmonic_amplitudes=build_harmonic_profile(brightness),
        syllable_duration_ms=round(syllable_ms, 1),
        word_duration_ms=round(word_ms, 1),
        short_pause_ms=round(short_pause_ms, 1),
        long_pause_ms=round(long_pause_ms, 1),
        speaking_rate_wpm=round(effective_wpm, 1),
        estimated_total_duration_sec=total_sec,
        timing_plan=segments,
        warnings=warnings,
    )


class ExcitationPredictorModel:
    """Scikit-learn RandomForestRegressor pipeline for excitation parameter prediction."""

    def __init__(
        self,
        n_estimators: int = 100,
        random_state: int = 42,
        min_samples: int = MIN_TRAINING_SAMPLES,
    ) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.min_samples = min_samples
        self.feature_names: tuple[str, ...] = FEATURE_NAMES
        self.target_names: tuple[str, ...] = TARGET_COLUMNS
        self.model: RandomForestRegressor | None = None
        self.metrics: ModelEvaluationMetrics | None = None
        self.training_data_origin: str = "unknown"
        self.source_name: str = ""

    @property
    def is_trained(self) -> bool:
        """True only when a real fitted RandomForestRegressor is loaded."""
        return self.model is not None

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        training_data_origin: str = "custom_target_csv",
        source_name: str = "",
    ) -> ModelEvaluationMetrics:
        """Train and evaluate RandomForestRegressor on real collected target arrays."""
        if X.ndim != 2 or y.ndim != 2:
            raise ValueError("Feature matrix X and target matrix y must be 2D arrays.")
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of samples.")
        if len(X) < self.min_samples:
            raise ValueError(
                f"Insufficient real training data: found {len(X)} samples, "
                f"need at least {self.min_samples} before training an ML model."
            )
        if X.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} feature columns, got {X.shape[1]}."
            )
        if y.shape[1] != len(self.target_names):
            raise ValueError(
                f"Expected {len(self.target_names)} target columns, got {y.shape[1]}."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )

        estimator = RandomForestRegressor(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        )
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)

        mae_by_target: dict[str, float] = {}
        rmse_by_target: dict[str, float] = {}
        for idx, target_name in enumerate(self.target_names):
            mae_val = float(mean_absolute_error(y_test[:, idx], y_pred[:, idx]))
            rmse_val = float(np.sqrt(mean_squared_error(y_test[:, idx], y_pred[:, idx])))
            mae_by_target[target_name] = round(mae_val, 4)
            rmse_by_target[target_name] = round(rmse_val, 4)

        mae_overall = round(float(mean_absolute_error(y_test, y_pred)), 4)
        rmse_overall = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4)
        r2_overall = round(float(r2_score(y_test, y_pred, multioutput="variance_weighted")), 4)

        # Refit final model on full dataset after evaluation split
        final_estimator = RandomForestRegressor(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        )
        final_estimator.fit(X, y)
        self.model = final_estimator
        self.training_data_origin = training_data_origin
        self.source_name = source_name
        self.metrics = ModelEvaluationMetrics(
            sample_count=int(len(X)),
            train_count=int(len(X_train)),
            test_count=int(len(X_test)),
            mae_overall=mae_overall,
            rmse_overall=rmse_overall,
            r2_overall=r2_overall,
            mae_by_target=mae_by_target,
            rmse_by_target=rmse_by_target,
            trained_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            training_data_origin=training_data_origin,
        )
        return self.metrics

    @staticmethod
    def is_ravdess_dataframe(df: pd.DataFrame) -> bool:
        """Return True if DataFrame matches the extracted RAVDESS CSV schema."""
        return RAVDESS_REQUIRED_COLUMNS.issubset(set(df.columns))

    def train_from_ravdess_dataframe(
        self,
        df: pd.DataFrame,
        timing_baseline: AverageTimingBaseline | None = None,
        source_name: str = "ravdess_features.csv",
    ) -> ModelEvaluationMetrics:
        """Train RandomForestRegressor on extracted RAVDESS acoustic features.

        Maps measured RAVDESS acoustics (F0, RMS energy, voiced speech duration,
        and spectral centroid) into excitation parameter targets while explicitly
        tagging ``training_data_origin='ravdess_normal_speech'``.
        """
        missing = sorted(RAVDESS_REQUIRED_COLUMNS - set(df.columns))
        if missing:
            raise ValueError(
                f"RAVDESS dataset is missing required columns: {', '.join(missing)}"
            )

        presets = get_default_emotion_presets()
        clean_df = df.dropna(subset=list(RAVDESS_REQUIRED_COLUMNS)).copy()
        clean_df["emotion_norm"] = clean_df["emotion"].astype(str).str.strip().str.title()
        clean_df = clean_df[clean_df["emotion_norm"].isin(presets.keys())].copy()

        if len(clean_df) < self.min_samples:
            raise ValueError(
                f"Insufficient valid RAVDESS rows ({len(clean_df)}). Need at least "
                f"{self.min_samples} rows before training."
            )

        default_tb = (
            timing_baseline if timing_baseline is not None else get_default_timing_baseline()
        )
        p95_rms = max(1e-4, float(np.percentile(clean_df["rms_energy"].astype(float), 95)))

        text_cache: dict[str, TextAnalysisResult] = {}
        feature_rows: list[np.ndarray] = []
        target_rows: list[np.ndarray] = []

        for _, row in clean_df.iterrows():
            emotion_name = str(row["emotion_norm"])
            raw_stmt = row.get("statement_text", "")
            stmt = (
                str(raw_stmt).strip()
                if pd.notna(raw_stmt) and str(raw_stmt).strip()
                else "Kids are talking by the door"
            )
            if stmt not in text_cache:
                text_cache[stmt] = process_text(stmt)
            text_res = text_cache[stmt]

            fv = extract_features(text_res, presets[emotion_name], default_tb)
            feature_rows.append(fv.to_array())

            f0_target = float(np.clip(float(row["mean_f0"]), MIN_F0_HZ, MAX_F0_HZ))
            rms_val = max(0.0, float(row["rms_energy"]))
            amp_target = float(np.clip(0.18 + 0.55 * (rms_val / p95_rms), 0.15, 0.80))

            dur_sec = max(0.2, float(row["duration_sec"]))
            voiced_frac = float(np.clip(float(row["voiced_fraction"]), 0.10, 0.95))
            syls = max(1, text_res.syllable_count)
            syl_dur_ms = float(
                np.clip((dur_sec * voiced_frac * 1000.0) / syls, 90.0, 500.0)
            )
            non_voiced_ms = dur_sec * (1.0 - voiced_frac) * 1000.0
            short_pause_ms = float(np.clip(non_voiced_ms * 0.08, 60.0, 450.0))
            long_pause_ms = float(np.clip(short_pause_ms * 2.5, 150.0, 900.0))

            centroid = float(row["spectral_centroid_mean"])
            brightness = float(np.clip((centroid - 1200.0) / 2000.0, 0.15, 0.95))

            target_rows.append(
                np.array(
                    [
                        f0_target,
                        amp_target,
                        syl_dur_ms,
                        short_pause_ms,
                        long_pause_ms,
                        brightness,
                    ],
                    dtype=np.float64,
                )
            )

        origin = (
            str(clean_df["data_origin"].iloc[0])
            if "data_origin" in clean_df.columns and pd.notna(clean_df["data_origin"].iloc[0])
            else "ravdess_normal_speech"
        )
        return self.train(
            np.vstack(feature_rows),
            np.vstack(target_rows),
            training_data_origin=origin,
            source_name=source_name,
        )

    def train_from_dataframe(
        self,
        df: pd.DataFrame,
        timing_baseline: AverageTimingBaseline | None = None,
        source_name: str = "",
    ) -> ModelEvaluationMetrics:
        """Train from either a direct target CSV or an extracted RAVDESS CSV."""
        if self.is_ravdess_dataframe(df) and not set(TARGET_COLUMNS).issubset(set(df.columns)):
            return self.train_from_ravdess_dataframe(
                df,
                timing_baseline=timing_baseline,
                source_name=source_name or "ravdess_features.csv",
            )
        required = {"text", "emotion", *TARGET_COLUMNS}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(
                f"Training dataset is missing required columns: {', '.join(missing)}"
            )

        clean_df = df.dropna(subset=list(required)).copy()
        if len(clean_df) < self.min_samples:
            raise ValueError(
                f"Insufficient valid rows ({len(clean_df)}). Collect at least "
                f"{self.min_samples} real target rows before training."
            )

        presets = get_default_emotion_presets()
        default_tb = timing_baseline if timing_baseline is not None else get_default_timing_baseline()

        feature_rows: list[np.ndarray] = []
        target_rows: list[np.ndarray] = []

        for _, row in clean_df.iterrows():
            emotion_name = str(row["emotion"]).strip().title()
            if emotion_name not in presets:
                raise ValueError(f"Unsupported emotion '{row['emotion']}' in dataset.")

            tb = AverageTimingBaseline(
                wpm=float(row.get("baseline_wpm", default_tb.wpm)),
                avg_word_duration_ms=float(
                    row.get("baseline_word_duration_ms", default_tb.avg_word_duration_ms)
                ),
                avg_syllable_duration_ms=float(
                    row.get("baseline_syllable_duration_ms", default_tb.avg_syllable_duration_ms)
                ),
                short_pause_ms=float(
                    row.get("baseline_short_pause_ms", default_tb.short_pause_ms)
                ),
                long_pause_ms=float(
                    row.get("baseline_long_pause_ms", default_tb.long_pause_ms)
                ),
            )
            text_res = process_text(str(row["text"]))
            fv = extract_features(text_res, presets[emotion_name], tb)
            feature_rows.append(fv.to_array())
            target_rows.append(
                np.array([float(row[col]) for col in TARGET_COLUMNS], dtype=np.float64)
            )

        return self.train(
            np.vstack(feature_rows),
            np.vstack(target_rows),
            training_data_origin="custom_target_csv",
            source_name=source_name,
        )

    def predict_raw(self, feature_array: np.ndarray) -> np.ndarray:
        """Predict raw 6-element target array from a 1D or 2D feature array."""
        if not self.is_trained or self.model is None:
            raise RuntimeError("ML model is not trained yet.")
        arr = np.atleast_2d(feature_array)
        return self.model.predict(arr)

    def save(self, filepath: Path) -> Path:
        """Persist trained model bundle with metadata using Joblib."""
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained ML model.")
        filepath.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "metrics": self.metrics,
            "feature_names": self.feature_names,
            "target_names": self.target_names,
            "min_samples": self.min_samples,
            "training_data_origin": self.training_data_origin,
            "source_name": self.source_name,
        }
        joblib.dump(payload, filepath)
        return filepath

    @classmethod
    def load(cls, filepath: Path) -> ExcitationPredictorModel:
        """Load a saved Joblib model bundle."""
        if not filepath.exists():
            raise FileNotFoundError(f"Saved model file not found: {filepath}")
        payload = joblib.load(filepath)
        instance = cls(min_samples=int(payload.get("min_samples", MIN_TRAINING_SAMPLES)))
        instance.model = payload["model"]
        instance.metrics = payload.get("metrics")
        instance.training_data_origin = str(
            payload.get("training_data_origin", "custom_target_csv")
        )
        instance.source_name = str(payload.get("source_name", ""))
        return instance


def predict_excitation_parameters(
    text_analysis: TextAnalysisResult,
    emotion_params: EmotionParameters,
    timing_baseline: AverageTimingBaseline | None = None,
    ml_model: ExcitationPredictorModel | None = None,
    use_ml: bool = True,
) -> ExcitationParameters:
    """Unified prediction entry point with transparent rule-based fallback."""
    if not use_ml or ml_model is None or not ml_model.is_trained:
        result = predict_rule_based(text_analysis, emotion_params, timing_baseline)
        if use_ml and (ml_model is None or not ml_model.is_trained):
            result.warnings.append(
                "No trained ML model available (insufficient real target data). "
                "Using configurable rule-based emotion + average timing baseline."
            )
        return result

    validated_emotion, emo_warnings = validate_emotion_parameters(emotion_params)
    tb_raw = timing_baseline if timing_baseline is not None else get_default_timing_baseline()
    tb, tb_warnings = validate_timing_baseline(tb_raw)

    fv = extract_features(text_analysis, validated_emotion, tb)
    preds = ml_model.predict_raw(fv.to_array())[0]

    f0_hz = float(np.clip(preds[0], MIN_F0_HZ, MAX_F0_HZ))
    amplitude = float(np.clip(preds[1], MIN_SAFE_AMPLITUDE, MAX_SAFE_AMPLITUDE))
    syllable_ms = float(np.clip(preds[2], 60.0, 900.0))
    short_pause_ms = float(np.clip(preds[3], 40.0, 1000.0))
    long_pause_ms = float(np.clip(preds[4], short_pause_ms, 2200.0))
    brightness = float(np.clip(preds[5], 0.1, 1.0))

    # Derive word duration & WPM coherently from predicted syllable duration
    avg_syls = (
        text_analysis.syllable_count / text_analysis.word_count
        if text_analysis.word_count > 0
        else 2.2
    )
    word_ms = max(140.0, syllable_ms * max(1.0, avg_syls))
    speaking_rate_wpm = round(60000.0 / word_ms, 1)

    pitch_min_hz = max(MIN_F0_HZ, min(validated_emotion.pitch_min_hz, f0_hz * 0.85))
    pitch_max_hz = min(MAX_F0_HZ, max(validated_emotion.pitch_max_hz, f0_hz * 1.18))

    segments, total_sec = _build_timing_plan(
        text_analysis=text_analysis,
        f0_hz=f0_hz,
        pitch_min_hz=pitch_min_hz,
        pitch_max_hz=pitch_max_hz,
        pitch_variation=validated_emotion.pitch_variation,
        contour_style=validated_emotion.contour_style,
        amplitude=amplitude,
        syllable_duration_ms=syllable_ms,
        word_duration_ms=word_ms,
        short_pause_ms=short_pause_ms,
        long_pause_ms=long_pause_ms,
    )

    ml_warnings = [*text_analysis.warnings, *emo_warnings, *tb_warnings]
    if ml_model.training_data_origin == "ravdess_normal_speech":
        ml_warnings.append(
            "Active ML model was trained on RAVDESS normal speech recordings "
            "(not oral-articulated prosthesis experiments)."
        )

    return ExcitationParameters(
        text=text_analysis.cleaned_text,
        emotion=validated_emotion.emotion,
        prediction_source="random_forest_ml",
        f0_hz=round(f0_hz, 2),
        pitch_min_hz=round(pitch_min_hz, 2),
        pitch_max_hz=round(pitch_max_hz, 2),
        pitch_variation=round(validated_emotion.pitch_variation, 3),
        contour_style=validated_emotion.contour_style,
        amplitude=round(amplitude, 3),
        harmonic_brightness=round(brightness, 3),
        harmonic_amplitudes=build_harmonic_profile(brightness),
        syllable_duration_ms=round(syllable_ms, 1),
        word_duration_ms=round(word_ms, 1),
        short_pause_ms=round(short_pause_ms, 1),
        long_pause_ms=round(long_pause_ms, 1),
        speaking_rate_wpm=speaking_rate_wpm,
        estimated_total_duration_sec=total_sec,
        timing_plan=segments,
        training_data_origin=ml_model.training_data_origin,
        warnings=ml_warnings,
    )
