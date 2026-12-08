"""Module 5: Experimental Harmonic Excitation Signal Generator.

Synthesizes a software-only, continuous buzz-like harmonic excitation signal
using NumPy and SciPy:

    x(t) = sum_{k=1..K} A_k * sin(2 * pi * integral(k * f0(tau) dtau) + phi_k)

Intended strictly as an experimental acoustic excitation signal for safe,
low-volume external audio preview, WAV export, and acoustic analysis—NOT as a
conventional text-to-speech voice or proof of oral-cavity intelligibility.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

from modules.emotion_engine import MAX_F0_HZ, MAX_SAFE_AMPLITUDE, MIN_F0_HZ, MIN_SAFE_AMPLITUDE
from modules.ml_model import ExcitationParameters, TimingSegment

DEFAULT_SAMPLE_RATE = 16000
MAX_EXPERIMENTAL_DURATION_SEC = 30.0


@dataclass
class GeneratedExcitation:
    """Container for a synthesized experimental harmonic excitation waveform."""

    waveform: np.ndarray
    sample_rate: int
    time_axis: np.ndarray
    f0_contour: np.ndarray
    amplitude_envelope: np.ndarray
    duration_sec: float
    harmonic_amplitudes: list[float]
    harmonic_phases: list[float]
    source_text: str = ""
    emotion: str = "Neutral"
    rms_level: float = 0.0
    peak_level: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_int16(self) -> np.ndarray:
        """Convert float waveform in [-1.0, 1.0] to 16-bit signed PCM."""
        clipped = np.clip(self.waveform, -MAX_SAFE_AMPLITUDE, MAX_SAFE_AMPLITUDE)
        return (clipped * 32767.0).astype(np.int16)

    def to_wav_bytes(self) -> bytes:
        """Serialize the excitation waveform as in-memory 16-bit PCM WAV bytes."""
        buf = io.BytesIO()
        wavfile.write(buf, self.sample_rate, self.to_int16())
        return buf.getvalue()

    def save_wav(self, filepath: Path) -> Path:
        """Write the experimental excitation waveform to a WAV file."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(filepath, self.sample_rate, self.to_int16())
        return filepath


def _apply_edge_fade(
    signal_arr: np.ndarray,
    sample_rate: int,
    fade_in_ms: float,
    fade_out_ms: float,
) -> np.ndarray:
    """Apply smooth raised-cosine fade-in and fade-out ramps to prevent clicks."""
    n = len(signal_arr)
    if n == 0:
        return signal_arr

    env = np.ones(n, dtype=np.float64)
    n_in = min(n // 2, max(0, int(round(sample_rate * fade_in_ms / 1000.0))))
    n_out = min(n // 2, max(0, int(round(sample_rate * fade_out_ms / 1000.0))))

    if n_in > 0:
        t_in = np.linspace(0.0, np.pi, n_in)
        env[:n_in] *= 0.5 * (1.0 - np.cos(t_in))
    if n_out > 0:
        t_out = np.linspace(0.0, np.pi, n_out)
        env[-n_out:] *= 0.5 * (1.0 + np.cos(t_out))

    return signal_arr * env


def _build_f0_and_envelope_from_timing_plan(
    timing_plan: list[TimingSegment],
    base_f0_hz: float,
    pitch_min_hz: float,
    pitch_max_hz: float,
    pitch_variation: float,
    overall_amplitude: float,
    sample_rate: int,
    segment_fade_ms: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct sample-level F0(t) and amplitude envelope from a timing plan."""
    f0_chunks: list[np.ndarray] = []
    env_chunks: list[np.ndarray] = []

    for seg in timing_plan:
        n_samples = max(1, int(round(sample_rate * seg.duration_ms / 1000.0)))
        if seg.segment_type == "pause":
            f0_chunks.append(np.full(n_samples, seg.target_f0_hz, dtype=np.float64))
            env_chunks.append(np.zeros(n_samples, dtype=np.float64))
        else:
            # Subtle natural micro-intonation arch inside each articulated word
            progress = np.linspace(0.0, 1.0, n_samples, endpoint=False)
            arch_hz = (
                0.15
                * (pitch_max_hz - pitch_min_hz)
                * pitch_variation
                * np.sin(np.pi * progress)
            )
            seg_f0 = np.clip(seg.target_f0_hz + arch_hz, pitch_min_hz, pitch_max_hz)
            seg_env = np.full(n_samples, overall_amplitude, dtype=np.float64)
            seg_env = _apply_edge_fade(
                seg_env, sample_rate, fade_in_ms=segment_fade_ms, fade_out_ms=segment_fade_ms
            )
            f0_chunks.append(seg_f0)
            env_chunks.append(seg_env)

    if not f0_chunks:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    return np.concatenate(f0_chunks), np.concatenate(env_chunks)


def _build_standalone_contour(
    duration_sec: float,
    base_f0_hz: float,
    pitch_min_hz: float,
    pitch_max_hz: float,
    pitch_variation: float,
    contour_style: str,
    overall_amplitude: float,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct sample-level F0(t) and flat envelope for standalone excitation tests."""
    n_samples = max(1, int(round(sample_rate * duration_sec)))
    progress = np.linspace(0.0, 1.0, n_samples, endpoint=False)
    span_half = 0.5 * (pitch_max_hz - pitch_min_hz) * pitch_variation

    if contour_style == "rising_expressive":
        offset = span_half * (2.0 * progress - 0.8)
    elif contour_style == "falling_gentle":
        offset = span_half * (0.6 - 1.4 * progress)
    elif contour_style == "emphatic_sharp":
        offset = span_half * np.sin(np.pi * progress) * 1.15
    else:
        offset = span_half * 0.35 * np.sin(2.0 * np.pi * progress * 1.5)

    f0_contour = np.clip(base_f0_hz + offset, pitch_min_hz, pitch_max_hz)
    env = np.full(n_samples, overall_amplitude, dtype=np.float64)
    return f0_contour, env


def synthesize_harmonic_excitation(
    f0_hz: float = 130.0,
    harmonic_amplitudes: list[float] | None = None,
    harmonic_phases: list[float] | None = None,
    amplitude: float = 0.45,
    duration_sec: float = 2.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    fade_in_ms: float = 25.0,
    fade_out_ms: float = 35.0,
    pitch_min_hz: float = 90.0,
    pitch_max_hz: float = 220.0,
    pitch_variation: float = 0.20,
    contour_style: str = "steady",
    timing_plan: list[TimingSegment] | None = None,
    source_text: str = "",
    emotion: str = "Neutral",
) -> GeneratedExcitation:
    """Synthesize a continuous buzz-like harmonic excitation signal.

    Uses cumulative phase integration over ``f0(t)`` so pitch contours remain
    phase-continuous without clicks or aliasing above Nyquist.
    """
    warnings: list[str] = []

    sr = int(sample_rate)
    if sr < 8000:
        sr = 8000
        warnings.append("Sample rate raised to minimum 8000 Hz.")

    safe_f0 = float(np.clip(f0_hz, MIN_F0_HZ, MAX_F0_HZ))
    safe_min_f0 = float(np.clip(min(pitch_min_hz, safe_f0), MIN_F0_HZ, MAX_F0_HZ))
    safe_max_f0 = float(np.clip(max(pitch_max_hz, safe_f0), safe_min_f0, MAX_F0_HZ))

    safe_amp = float(np.clip(amplitude, MIN_SAFE_AMPLITUDE, MAX_SAFE_AMPLITUDE))
    if amplitude > MAX_SAFE_AMPLITUDE:
        warnings.append(
            f"Requested amplitude ({amplitude:.2f}) capped at safe limit {MAX_SAFE_AMPLITUDE:.2f}."
        )

    amps = list(harmonic_amplitudes) if harmonic_amplitudes else [1.0, 0.55, 0.35, 0.22, 0.14, 0.08]
    amps = [max(0.0, float(a)) for a in amps]
    if sum(amps) <= 0.0:
        amps = [1.0]
        warnings.append("All harmonic amplitudes were zero; reset fundamental H1 to 1.0.")
    # Normalize harmonic sum to keep overall peak predictable
    amp_sum = sum(amps)
    norm_amps = [a / amp_sum for a in amps]

    if harmonic_phases is not None and len(harmonic_phases) == len(norm_amps):
        phases = [float(p) for p in harmonic_phases]
    else:
        phases = [0.0] * len(norm_amps)

    if timing_plan:
        f0_contour, envelope = _build_f0_and_envelope_from_timing_plan(
            timing_plan=timing_plan,
            base_f0_hz=safe_f0,
            pitch_min_hz=safe_min_f0,
            pitch_max_hz=safe_max_f0,
            pitch_variation=float(np.clip(pitch_variation, 0.0, 1.0)),
            overall_amplitude=safe_amp,
            sample_rate=sr,
        )
        if len(f0_contour) == 0:
            dur = float(np.clip(duration_sec, 0.2, MAX_EXPERIMENTAL_DURATION_SEC))
            f0_contour, envelope = _build_standalone_contour(
                dur, safe_f0, safe_min_f0, safe_max_f0, pitch_variation, contour_style, safe_amp, sr
            )
    else:
        dur = float(np.clip(duration_sec, 0.2, MAX_EXPERIMENTAL_DURATION_SEC))
        if duration_sec > MAX_EXPERIMENTAL_DURATION_SEC:
            warnings.append(
                f"Requested duration capped at {MAX_EXPERIMENTAL_DURATION_SEC:.0f} s."
            )
        f0_contour, envelope = _build_standalone_contour(
            dur,
            safe_f0,
            safe_min_f0,
            safe_max_f0,
            float(np.clip(pitch_variation, 0.0, 1.0)),
            contour_style,
            safe_amp,
            sr,
        )

    n_samples = len(f0_contour)
    actual_duration_sec = round(n_samples / float(sr), 4)
    time_axis = np.arange(n_samples, dtype=np.float64) / float(sr)

    # Phase-continuous integration: phi(t) = 2 * pi * sum(f0 / sr)
    base_phase = 2.0 * np.pi * np.cumsum(f0_contour) / float(sr)
    nyquist = sr * 0.48

    raw_signal = np.zeros(n_samples, dtype=np.float64)
    for idx, (h_amp, h_phase) in enumerate(zip(norm_amps, phases), start=1):
        if h_amp <= 0.0:
            continue
        # Band-limit harmonic if it would alias above Nyquist
        if np.max(f0_contour) * idx >= nyquist:
            continue
        raw_signal += h_amp * np.sin(idx * base_phase + h_phase)

    # Scale raw sum so peak matches 1.0 before applying envelope
    raw_peak = float(np.max(np.abs(raw_signal))) if n_samples > 0 else 1.0
    if raw_peak > 1e-8:
        raw_signal = raw_signal / raw_peak

    modulated = raw_signal * envelope
    modulated = _apply_edge_fade(modulated, sr, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms)

    # Final hard safety limiter
    peak_level = float(np.max(np.abs(modulated))) if n_samples > 0 else 0.0
    if peak_level > MAX_SAFE_AMPLITUDE:
        modulated = modulated * (MAX_SAFE_AMPLITUDE / peak_level)
        peak_level = MAX_SAFE_AMPLITUDE

    rms_level = float(np.sqrt(np.mean(modulated ** 2))) if n_samples > 0 else 0.0

    return GeneratedExcitation(
        waveform=modulated.astype(np.float32),
        sample_rate=sr,
        time_axis=time_axis,
        f0_contour=f0_contour,
        amplitude_envelope=envelope,
        duration_sec=actual_duration_sec,
        harmonic_amplitudes=[round(a, 4) for a in norm_amps],
        harmonic_phases=phases,
        source_text=source_text,
        emotion=emotion,
        rms_level=round(rms_level, 4),
        peak_level=round(peak_level, 4),
        warnings=warnings,
    )


def generate_from_prediction(
    prediction: ExcitationParameters,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    fade_in_ms: float = 25.0,
    fade_out_ms: float = 35.0,
    harmonic_phases: list[float] | None = None,
    use_timing_plan: bool = True,
) -> GeneratedExcitation:
    """Generate an experimental harmonic excitation signal directly from ExcitationParameters."""
    return synthesize_harmonic_excitation(
        f0_hz=prediction.f0_hz,
        harmonic_amplitudes=prediction.harmonic_amplitudes,
        harmonic_phases=harmonic_phases,
        amplitude=prediction.amplitude,
        duration_sec=max(0.5, prediction.estimated_total_duration_sec),
        sample_rate=sample_rate,
        fade_in_ms=fade_in_ms,
        fade_out_ms=fade_out_ms,
        pitch_min_hz=prediction.pitch_min_hz,
        pitch_max_hz=prediction.pitch_max_hz,
        pitch_variation=prediction.pitch_variation,
        contour_style=prediction.contour_style,
        timing_plan=prediction.timing_plan if use_timing_plan else None,
        source_text=prediction.text,
        emotion=prediction.emotion,
    )
