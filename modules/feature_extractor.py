"""Module 3: Acoustic & Linguistic Feature Extraction.

Extracts fixed-order numerical feature vectors from processed text
(`TextAnalysisResult`), configurable emotion rules (`EmotionParameters`), and
the configurable average timing baseline (`AverageTimingBaseline`) for
rule-based excitation prediction and Scikit-learn regression models.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from modules.emotion_engine import (
    SUPPORTED_EMOTIONS,
    AverageTimingBaseline,
    EmotionParameters,
    get_default_timing_baseline,
    validate_emotion_parameters,
    validate_timing_baseline,
)
from modules.text_processor import TextAnalysisResult

FEATURE_NAMES: tuple[str, ...] = (
    "word_count",
    "syllable_count",
    "phoneme_count",
    "avg_syllables_per_word",
    "avg_phonemes_per_syllable",
    "vowel_count",
    "consonant_count",
    "vowel_ratio",
    "plosive_count",
    "fricative_count",
    "affricate_count",
    "nasal_count",
    "approximant_count",
    "stressed_phoneme_count",
    "short_pause_punct_count",
    "long_pause_punct_count",
    "is_question",
    "is_exclamation",
    "emotion_neutral",
    "emotion_happy",
    "emotion_sad",
    "emotion_angry",
    "emotion_base_f0_hz",
    "emotion_pitch_range_hz",
    "emotion_pitch_variation",
    "emotion_amplitude",
    "emotion_speaking_rate_scale",
    "emotion_syllable_duration_scale",
    "emotion_pause_duration_scale",
    "emotion_harmonic_brightness",
    "baseline_wpm",
    "baseline_word_duration_ms",
    "baseline_syllable_duration_ms",
    "baseline_short_pause_ms",
    "baseline_long_pause_ms",
)


@dataclass
class FeatureVector:
    """Structured numerical feature representation ready for prediction."""

    features: dict[str, float]
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def to_array(self) -> np.ndarray:
        """Return a 1D float64 NumPy array ordered by ``feature_names``."""
        return np.array([self.features[name] for name in self.feature_names], dtype=np.float64)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a single-row Pandas DataFrame with named feature columns."""
        return pd.DataFrame([[self.features[name] for name in self.feature_names]], columns=list(self.feature_names))


def extract_features(
    text_analysis: TextAnalysisResult,
    emotion_params: EmotionParameters,
    timing_baseline: AverageTimingBaseline | None = None,
) -> FeatureVector:
    """Extract numerical linguistic, emotion, and timing baseline features."""
    validated_emotion, _ = validate_emotion_parameters(emotion_params)
    tb_raw = timing_baseline if timing_baseline is not None else get_default_timing_baseline()
    tb, _ = validate_timing_baseline(tb_raw)

    words = float(text_analysis.word_count)
    syllables = float(text_analysis.syllable_count)
    phonemes = float(text_analysis.phoneme_count)

    avg_syl_per_word = syllables / words if words > 0 else 0.0
    avg_ph_per_syl = phonemes / syllables if syllables > 0 else 0.0
    vowel_ratio = float(text_analysis.vowel_count) / phonemes if phonemes > 0 else 0.0

    cats = text_analysis.category_counts
    stressed_count = float(sum(1 for ph in text_analysis.phoneme_sequence if ph.stressed))

    punct = text_analysis.punctuation_counts
    short_pause_punct = float(punct.get(",", 0) + punct.get(";", 0) + punct.get(":", 0))
    long_pause_punct = float(punct.get(".", 0) + punct.get("?", 0) + punct.get("!", 0))

    is_question = 1.0 if punct.get("?", 0) > 0 else 0.0
    is_exclamation = 1.0 if punct.get("!", 0) > 0 else 0.0

    emotion_one_hot = {
        f"emotion_{name.lower()}": (1.0 if validated_emotion.emotion == name else 0.0)
        for name in SUPPORTED_EMOTIONS
    }

    feature_map: dict[str, float] = {
        "word_count": words,
        "syllable_count": syllables,
        "phoneme_count": phonemes,
        "avg_syllables_per_word": round(avg_syl_per_word, 4),
        "avg_phonemes_per_syllable": round(avg_ph_per_syl, 4),
        "vowel_count": float(text_analysis.vowel_count),
        "consonant_count": float(text_analysis.consonant_count),
        "vowel_ratio": round(vowel_ratio, 4),
        "plosive_count": float(cats.get("plosive", 0)),
        "fricative_count": float(cats.get("fricative", 0)),
        "affricate_count": float(cats.get("affricate", 0)),
        "nasal_count": float(cats.get("nasal", 0)),
        "approximant_count": float(cats.get("approximant", 0)),
        "stressed_phoneme_count": stressed_count,
        "short_pause_punct_count": short_pause_punct,
        "long_pause_punct_count": long_pause_punct,
        "is_question": is_question,
        "is_exclamation": is_exclamation,
        "emotion_neutral": emotion_one_hot["emotion_neutral"],
        "emotion_happy": emotion_one_hot["emotion_happy"],
        "emotion_sad": emotion_one_hot["emotion_sad"],
        "emotion_angry": emotion_one_hot["emotion_angry"],
        "emotion_base_f0_hz": float(validated_emotion.base_f0_hz),
        "emotion_pitch_range_hz": float(validated_emotion.pitch_range_hz),
        "emotion_pitch_variation": float(validated_emotion.pitch_variation),
        "emotion_amplitude": float(validated_emotion.amplitude),
        "emotion_speaking_rate_scale": float(validated_emotion.speaking_rate_scale),
        "emotion_syllable_duration_scale": float(validated_emotion.syllable_duration_scale),
        "emotion_pause_duration_scale": float(validated_emotion.pause_duration_scale),
        "emotion_harmonic_brightness": float(validated_emotion.harmonic_brightness),
        "baseline_wpm": float(tb.wpm),
        "baseline_word_duration_ms": float(tb.avg_word_duration_ms),
        "baseline_syllable_duration_ms": float(tb.avg_syllable_duration_ms),
        "baseline_short_pause_ms": float(tb.short_pause_ms),
        "baseline_long_pause_ms": float(tb.long_pause_ms),
    }

    return FeatureVector(features=feature_map, feature_names=FEATURE_NAMES)


def extract_feature_matrix(
    samples: list[tuple[TextAnalysisResult, EmotionParameters, AverageTimingBaseline | None]],
) -> np.ndarray:
    """Convert a sequence of (text, emotion, timing_baseline) tuples to a 2D array."""
    if not samples:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
    rows = [extract_features(text_res, emo, tb).to_array() for text_res, emo, tb in samples]
    return np.vstack(rows)
