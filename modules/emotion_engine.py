"""Module 2: Emotion-Based Parameter Engine.

Provides a configurable, rule-based emotional tone system (Neutral, Happy, Sad,
Angry) that adjusts pitch range, pitch variation, amplitude, speaking rate,
syllable duration, pause duration, and harmonic brightness for the
Emotion-Adaptive Personalized Speech Prosthesis.

Initial values are sensible research defaults and are explicitly configurable
per user rather than assuming everyone expresses emotions identically.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SUPPORTED_EMOTIONS: tuple[str, ...] = ("Neutral", "Happy", "Sad", "Angry")
CONTOUR_STYLES: tuple[str, ...] = (
    "steady",
    "rising_expressive",
    "falling_gentle",
    "emphatic_sharp",
)

# Safety and physical plausibility bounds for excitation parameters
MIN_F0_HZ = 65.0
MAX_F0_HZ = 380.0
MIN_SAFE_AMPLITUDE = 0.05
MAX_SAFE_AMPLITUDE = 0.85
MIN_RATE_SCALE = 0.50
MAX_RATE_SCALE = 1.80
MIN_DURATION_SCALE = 0.50
MAX_DURATION_SCALE = 2.20


@dataclass
class AverageTimingBaseline:
    """Configurable average articulation timing baseline for testing.

    Replaces per-user personal calibration with sensible average defaults
    that can be manually adjusted via sliders/inputs.
    """

    wpm: float = 105.0
    avg_word_duration_ms: float = 570.0
    avg_syllable_duration_ms: float = 230.0
    short_pause_ms: float = 150.0
    long_pause_ms: float = 400.0

    def to_dict(self) -> dict[str, float]:
        """Serialize timing baseline values."""
        return asdict(self)


def get_default_timing_baseline() -> AverageTimingBaseline:
    """Return a fresh copy of the default average timing baseline."""
    return AverageTimingBaseline()


def validate_timing_baseline(
    baseline: AverageTimingBaseline,
) -> tuple[AverageTimingBaseline, list[str]]:
    """Clamp average timing baseline values to safe, realistic bounds."""
    warnings: list[str] = []
    b = deepcopy(baseline)

    def _clamp(val: float, low: float, high: float, label: str) -> float:
        if val < low:
            warnings.append(f"{label} ({val}) raised to minimum {low}.")
            return low
        if val > high:
            warnings.append(f"{label} ({val}) capped at maximum {high}.")
            return high
        return float(val)

    b.wpm = _clamp(b.wpm, 40.0, 220.0, "Baseline WPM")
    b.avg_word_duration_ms = _clamp(b.avg_word_duration_ms, 200.0, 1500.0, "Avg word duration (ms)")
    b.avg_syllable_duration_ms = _clamp(
        b.avg_syllable_duration_ms, 80.0, 700.0, "Avg syllable duration (ms)"
    )
    b.short_pause_ms = _clamp(b.short_pause_ms, 40.0, 800.0, "Short pause (ms)")
    b.long_pause_ms = _clamp(b.long_pause_ms, 100.0, 2000.0, "Long pause (ms)")
    if b.short_pause_ms > b.long_pause_ms:
        b.short_pause_ms, b.long_pause_ms = b.long_pause_ms, b.short_pause_ms
        warnings.append("Swapped short_pause_ms and long_pause_ms so short <= long.")
    return b, warnings


@dataclass
class EmotionParameters:
    """Configurable rule-based acoustic modulation parameters for an emotion."""

    emotion: str
    base_f0_hz: float
    pitch_min_hz: float
    pitch_max_hz: float
    pitch_variation: float
    amplitude: float
    speaking_rate_scale: float
    syllable_duration_scale: float
    pause_duration_scale: float
    harmonic_brightness: float = 0.55
    contour_style: str = "steady"
    description: str = ""
    is_customized: bool = False

    @property
    def pitch_range_hz(self) -> float:
        """Span between maximum and minimum F0 in Hz."""
        return round(max(0.0, self.pitch_max_hz - self.pitch_min_hz), 2)

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters into a plain dictionary."""
        data = asdict(self)
        data["pitch_range_hz"] = self.pitch_range_hz
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EmotionParameters:
        """Construct EmotionParameters from a dictionary, ignoring extra keys."""
        valid_fields = {
            "emotion",
            "base_f0_hz",
            "pitch_min_hz",
            "pitch_max_hz",
            "pitch_variation",
            "amplitude",
            "speaking_rate_scale",
            "syllable_duration_scale",
            "pause_duration_scale",
            "harmonic_brightness",
            "contour_style",
            "description",
            "is_customized",
        }
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


_DEFAULT_PRESETS: dict[str, EmotionParameters] = {
    "Neutral": EmotionParameters(
        emotion="Neutral",
        base_f0_hz=130.0,
        pitch_min_hz=115.0,
        pitch_max_hz=150.0,
        pitch_variation=0.15,
        amplitude=0.45,
        speaking_rate_scale=1.00,
        syllable_duration_scale=1.00,
        pause_duration_scale=1.00,
        harmonic_brightness=0.55,
        contour_style="steady",
        description="Balanced baseline pitch, moderate loudness, and steady articulation pacing.",
        is_customized=False,
    ),
    "Happy": EmotionParameters(
        emotion="Happy",
        base_f0_hz=165.0,
        pitch_min_hz=135.0,
        pitch_max_hz=220.0,
        pitch_variation=0.45,
        amplitude=0.60,
        speaking_rate_scale=1.15,
        syllable_duration_scale=0.88,
        pause_duration_scale=0.82,
        harmonic_brightness=0.72,
        contour_style="rising_expressive",
        description="Elevated pitch range, livelier pitch movement, brighter harmonics, and brisk pacing.",
        is_customized=False,
    ),
    "Sad": EmotionParameters(
        emotion="Sad",
        base_f0_hz=105.0,
        pitch_min_hz=88.0,
        pitch_max_hz=122.0,
        pitch_variation=0.10,
        amplitude=0.32,
        speaking_rate_scale=0.80,
        syllable_duration_scale=1.28,
        pause_duration_scale=1.40,
        harmonic_brightness=0.38,
        contour_style="falling_gentle",
        description="Lower pitch range, narrow variation, softer amplitude, longer syllables, and extended pauses.",
        is_customized=False,
    ),
    "Angry": EmotionParameters(
        emotion="Angry",
        base_f0_hz=155.0,
        pitch_min_hz=120.0,
        pitch_max_hz=210.0,
        pitch_variation=0.38,
        amplitude=0.72,
        speaking_rate_scale=1.18,
        syllable_duration_scale=0.85,
        pause_duration_scale=0.78,
        harmonic_brightness=0.88,
        contour_style="emphatic_sharp",
        description="Stronger safe amplitude, richer upper harmonics, wider pitch excursions, and shorter pauses.",
        is_customized=False,
    ),
}


def get_default_emotion_presets() -> dict[str, EmotionParameters]:
    """Return fresh deep copies of the default rule-based emotion presets."""
    return {name: deepcopy(params) for name, params in _DEFAULT_PRESETS.items()}


def validate_emotion_parameters(
    params: EmotionParameters,
) -> tuple[EmotionParameters, list[str]]:
    """Validate and clamp emotion parameters to safe, physically coherent bounds."""
    warnings: list[str] = []
    p = deepcopy(params)

    if p.emotion not in SUPPORTED_EMOTIONS:
        warnings.append(
            f"Unknown emotion '{p.emotion}'; defaulting label to 'Neutral'."
        )
        p.emotion = "Neutral"

    def _clamp(val: float, low: float, high: float, label: str) -> float:
        if val < low:
            warnings.append(f"{label} ({val}) raised to minimum safe limit {low}.")
            return low
        if val > high:
            warnings.append(f"{label} ({val}) capped at maximum safe limit {high}.")
            return high
        return float(val)

    p.pitch_min_hz = _clamp(p.pitch_min_hz, MIN_F0_HZ, MAX_F0_HZ - 5.0, "Pitch min (Hz)")
    p.pitch_max_hz = _clamp(p.pitch_max_hz, MIN_F0_HZ + 5.0, MAX_F0_HZ, "Pitch max (Hz)")
    if p.pitch_min_hz > p.pitch_max_hz:
        p.pitch_min_hz, p.pitch_max_hz = p.pitch_max_hz, p.pitch_min_hz
        warnings.append("Swapped pitch_min_hz and pitch_max_hz so min <= max.")

    p.base_f0_hz = _clamp(p.base_f0_hz, p.pitch_min_hz, p.pitch_max_hz, "Base F0 (Hz)")
    p.pitch_variation = _clamp(p.pitch_variation, 0.0, 1.0, "Pitch variation")
    p.amplitude = _clamp(p.amplitude, MIN_SAFE_AMPLITUDE, MAX_SAFE_AMPLITUDE, "Amplitude")
    p.speaking_rate_scale = _clamp(
        p.speaking_rate_scale, MIN_RATE_SCALE, MAX_RATE_SCALE, "Speaking rate scale"
    )
    p.syllable_duration_scale = _clamp(
        p.syllable_duration_scale,
        MIN_DURATION_SCALE,
        MAX_DURATION_SCALE,
        "Syllable duration scale",
    )
    p.pause_duration_scale = _clamp(
        p.pause_duration_scale,
        MIN_DURATION_SCALE,
        MAX_DURATION_SCALE,
        "Pause duration scale",
    )
    p.harmonic_brightness = _clamp(
        p.harmonic_brightness, 0.1, 1.0, "Harmonic brightness"
    )

    if p.contour_style not in CONTOUR_STYLES:
        warnings.append(
            f"Unsupported contour_style '{p.contour_style}'; using 'steady'."
        )
        p.contour_style = "steady"

    return p, warnings


def get_emotion_parameters(
    emotion: str,
    custom_presets: dict[str, EmotionParameters] | None = None,
) -> EmotionParameters:
    """Retrieve emotion parameters from custom presets (if given) or defaults."""
    presets = custom_presets if custom_presets is not None else get_default_emotion_presets()
    if emotion in presets:
        return deepcopy(presets[emotion])
    fallback = get_default_emotion_presets()
    if emotion in fallback:
        return fallback[emotion]
    raise ValueError(
        f"Unsupported emotion '{emotion}'. Choose one of: {', '.join(SUPPORTED_EMOTIONS)}."
    )


def apply_emotion_to_baseline(
    params: EmotionParameters,
    baseline_f0_hz: float | None = None,
    baseline_syllable_sec: float = 0.23,
    baseline_pause_sec: float = 0.15,
    baseline_wpm: float | None = None,
    timing_baseline: AverageTimingBaseline | None = None,
) -> dict[str, Any]:
    """Combine emotion rules with optional average timing/pitch baseline references.

    If ``timing_baseline`` is supplied, its WPM, word, syllable, short pause,
    and long pause durations override the scalar fallback defaults.
    """
    validated, warnings = validate_emotion_parameters(params)
    neutral_default = _DEFAULT_PRESETS["Neutral"]

    if timing_baseline is not None:
        tb, tb_warnings = validate_timing_baseline(timing_baseline)
        warnings.extend(tb_warnings)
        baseline_syllable_sec = tb.avg_syllable_duration_ms / 1000.0
        baseline_word_sec = tb.avg_word_duration_ms / 1000.0
        baseline_short_pause_sec = tb.short_pause_ms / 1000.0
        baseline_long_pause_sec = tb.long_pause_ms / 1000.0
        baseline_wpm = tb.wpm if baseline_wpm is None else baseline_wpm
    else:
        baseline_word_sec = 0.57
        baseline_short_pause_sec = baseline_pause_sec
        baseline_long_pause_sec = max(baseline_pause_sec, 0.40)

    if baseline_f0_hz is not None and baseline_f0_hz > 0:
        f0_ratio = validated.base_f0_hz / neutral_default.base_f0_hz
        effective_f0 = max(MIN_F0_HZ, min(MAX_F0_HZ, baseline_f0_hz * f0_ratio))
        min_ratio = validated.pitch_min_hz / validated.base_f0_hz
        max_ratio = validated.pitch_max_hz / validated.base_f0_hz
        effective_min_hz = max(MIN_F0_HZ, effective_f0 * min_ratio)
        effective_max_hz = min(MAX_F0_HZ, effective_f0 * max_ratio)
    else:
        effective_f0 = validated.base_f0_hz
        effective_min_hz = validated.pitch_min_hz
        effective_max_hz = validated.pitch_max_hz

    effective_syllable_sec = max(0.05, baseline_syllable_sec * validated.syllable_duration_scale)
    effective_word_sec = max(0.10, baseline_word_sec * validated.syllable_duration_scale)
    effective_pause_sec = max(0.04, baseline_short_pause_sec * validated.pause_duration_scale)
    effective_long_pause_sec = max(0.08, baseline_long_pause_sec * validated.pause_duration_scale)
    effective_wpm = (
        round(baseline_wpm * validated.speaking_rate_scale, 1)
        if baseline_wpm is not None and baseline_wpm > 0
        else None
    )

    return {
        "emotion": validated.emotion,
        "effective_f0_hz": round(effective_f0, 2),
        "effective_pitch_min_hz": round(effective_min_hz, 2),
        "effective_pitch_max_hz": round(effective_max_hz, 2),
        "effective_pitch_range_hz": round(max(0.0, effective_max_hz - effective_min_hz), 2),
        "pitch_variation": round(validated.pitch_variation, 3),
        "amplitude": round(validated.amplitude, 3),
        "speaking_rate_scale": round(validated.speaking_rate_scale, 3),
        "effective_syllable_duration_sec": round(effective_syllable_sec, 4),
        "effective_word_duration_sec": round(effective_word_sec, 4),
        "effective_pause_duration_sec": round(effective_pause_sec, 4),
        "effective_long_pause_duration_sec": round(effective_long_pause_sec, 4),
        "effective_wpm": effective_wpm,
        "harmonic_brightness": round(validated.harmonic_brightness, 3),
        "contour_style": validated.contour_style,
        "is_customized": validated.is_customized,
        "warnings": warnings,
    }


def save_emotion_presets(
    presets: dict[str, EmotionParameters],
    filepath: Path,
) -> Path:
    """Persist emotion preset configurations to a JSON file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    serialized = {
        name: presets[name].to_dict()
        for name in SUPPORTED_EMOTIONS
        if name in presets
    }
    filepath.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
    return filepath


def load_emotion_presets(filepath: Path) -> dict[str, EmotionParameters]:
    """Load emotion presets from JSON, merging safely with defaults."""
    presets = get_default_emotion_presets()
    if not filepath.exists():
        return presets

    raw = json.loads(filepath.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return presets

    for emotion_name in SUPPORTED_EMOTIONS:
        if emotion_name in raw and isinstance(raw[emotion_name], dict):
            loaded = EmotionParameters.from_dict(raw[emotion_name])
            validated, _ = validate_emotion_parameters(loaded)
            presets[emotion_name] = validated
    return presets
