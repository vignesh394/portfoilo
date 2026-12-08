"""Module 6: Signal & Articulation Visualization.

Builds Matplotlib figures for inspecting typed-utterance excitation outputs:
- Predicted pitch contour F0(t)
- Amplitude modulation profile & word/pause timing timeline
- Generated harmonic excitation waveform (full + zoomed periodic cycle)
- STFT spectrogram via Librosa
- Harmonic frequency composition bar/stem spectrum
"""

from __future__ import annotations

import librosa
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from modules.excitation_generator import GeneratedExcitation
from modules.ml_model import ExcitationParameters

# Ensure non-interactive Agg backend works cleanly in headless tests & Streamlit
matplotlib.use("Agg", force=False)


def plot_pitch_contour(
    generated: GeneratedExcitation,
    prediction: ExcitationParameters | None = None,
) -> Figure:
    """Plot predicted fundamental frequency F0(t) over the excitation timeline."""
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=110)

    t = generated.time_axis
    f0 = generated.f0_contour

    if len(t) > 0:
        ax.plot(t, f0, color="#1f77b4", linewidth=2.0, label="F0(t) Contour (Hz)")
        ax.fill_between(
            t,
            np.min(f0) * 0.95,
            f0,
            where=(generated.amplitude_envelope > 1e-4),
            color="#1f77b4",
            alpha=0.14,
            label="Active Voiced Segments",
        )

    if prediction and prediction.timing_plan:
        cursor_sec = 0.0
        y_top = float(np.max(f0)) * 1.03 if len(f0) > 0 else 200.0
        for seg in prediction.timing_plan:
            dur_sec = seg.duration_ms / 1000.0
            mid_sec = cursor_sec + dur_sec * 0.5
            if seg.segment_type == "pause":
                ax.axvspan(cursor_sec, cursor_sec + dur_sec, color="#d62728", alpha=0.10)
            else:
                ax.text(
                    mid_sec,
                    y_top,
                    seg.label,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    rotation=15,
                    color="#333333",
                )
            cursor_sec += dur_sec
        ax.set_ylim(
            max(40.0, float(np.min(f0)) * 0.88) if len(f0) > 0 else 60.0,
            y_top * 1.09,
        )

    ax.set_title(f"Predicted Pitch Contour (Emotion: {generated.emotion})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_amplitude_and_timing(
    generated: GeneratedExcitation,
    prediction: ExcitationParameters | None = None,
) -> Figure:
    """Plot amplitude envelope alongside word/syllable and pause timing blocks."""
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=110)

    t = generated.time_axis
    env = generated.amplitude_envelope
    if len(t) > 0:
        ax.plot(t, env, color="#2ca02c", linewidth=1.8, label="Amplitude Envelope")
        ax.fill_between(t, 0.0, env, color="#2ca02c", alpha=0.18)

    if prediction and prediction.timing_plan:
        cursor_sec = 0.0
        for seg in prediction.timing_plan:
            dur_sec = seg.duration_ms / 1000.0
            if seg.segment_type == "pause":
                ax.axvspan(
                    cursor_sec,
                    cursor_sec + dur_sec,
                    color="#ff7f0e",
                    alpha=0.18,
                    label="Pause" if cursor_sec == 0 else None,
                )
                ax.text(
                    cursor_sec + dur_sec * 0.5,
                    max(0.05, float(np.max(env)) * 0.5) if len(env) > 0 else 0.1,
                    f"pause\n{seg.duration_ms:.0f}ms",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#a04000",
                )
            else:
                ax.axvline(cursor_sec, color="#888888", linestyle=":", linewidth=0.8)
                ax.text(
                    cursor_sec + dur_sec * 0.5,
                    float(np.max(env)) * 0.12 if len(env) > 0 else 0.05,
                    f"{seg.label}\n({seg.syllable_count} syl)",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#1b4f22",
                )
            cursor_sec += dur_sec

    ax.set_title("Amplitude Modulation Profile & Syllable/Pause Timing")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (Safe Scale)")
    ax.set_ylim(0.0, max(0.25, float(np.max(env)) * 1.18) if len(env) > 0 else 0.9)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_waveform(generated: GeneratedExcitation) -> Figure:
    """Plot full experimental excitation waveform and a 35 ms zoomed periodic slice."""
    fig, (ax_full, ax_zoom) = plt.subplots(2, 1, figsize=(9, 4.8), dpi=110)

    t = generated.time_axis
    y = generated.waveform

    if len(t) > 0:
        ax_full.plot(t, y, color="#0d6efd", linewidth=0.7)
        ax_full.set_xlim(0.0, t[-1])
    ax_full.set_title(
        f"Experimental Harmonic Excitation Waveform (RMS: {generated.rms_level:.3f}, Peak: {generated.peak_level:.3f})"
    )
    ax_full.set_xlabel("Time (s)")
    ax_full.set_ylabel("Amplitude")
    ax_full.set_ylim(-0.95, 0.95)
    ax_full.grid(True, linestyle="--", alpha=0.35)

    # Find an active voiced window (~35 ms) for the zoomed harmonic cycle plot
    if len(y) > 0:
        sr = generated.sample_rate
        win_len = min(len(y), max(32, int(round(0.035 * sr))))
        active_indices = np.where(np.abs(generated.amplitude_envelope) > 1e-4)[0]
        start_idx = int(active_indices[0]) if len(active_indices) > 0 else 0
        # Step slightly past initial fade-in for clear periodic cycle
        start_idx = min(max(0, start_idx + int(0.03 * sr)), max(0, len(y) - win_len))
        end_idx = start_idx + win_len
        t_zoom_ms = (t[start_idx:end_idx] - t[start_idx]) * 1000.0
        ax_zoom.plot(t_zoom_ms, y[start_idx:end_idx], color="#6610f2", linewidth=1.3)

    ax_zoom.set_title("Zoomed 35 ms View (Periodic Harmonic Buzz Structure)")
    ax_zoom.set_xlabel("Relative Time (ms)")
    ax_zoom.set_ylabel("Amplitude")
    ax_zoom.set_ylim(-0.95, 0.95)
    ax_zoom.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    return fig


def plot_spectrogram(
    generated: GeneratedExcitation,
    max_freq_hz: float = 2500.0,
) -> Figure:
    """Compute and plot an STFT dB spectrogram showing harmonic frequency bands."""
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=110)

    y = generated.waveform.astype(np.float32)
    sr = generated.sample_rate

    if len(y) >= 64:
        n_fft = min(1024, max(64, 2 ** int(np.floor(np.log2(len(y))))))
        hop_length = max(16, n_fft // 4)
        stft_mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
        db_spec = librosa.amplitude_to_db(stft_mag, ref=np.max)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        times = librosa.frames_to_time(
            np.arange(db_spec.shape[1]), sr=sr, hop_length=hop_length
        )

        freq_mask = freqs <= min(max_freq_hz, sr * 0.5)
        img = ax.pcolormesh(
            times,
            freqs[freq_mask],
            db_spec[freq_mask, :],
            shading="auto",
            cmap="magma",
            vmin=-70.0,
            vmax=0.0,
        )
        fig.colorbar(img, ax=ax, format="%+2.0f dB", label="Magnitude (dB)")
    else:
        ax.text(0.5, 0.5, "Signal too short for spectrogram", ha="center", va="center")

    ax.set_title("Experimental Excitation Spectrogram (Harmonic Bands)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    return fig


def plot_harmonic_spectrum(
    harmonic_amplitudes: list[float],
    f0_hz: float,
) -> Figure:
    """Plot discrete harmonic frequencies (k * F0) vs. normalized amplitude."""
    fig, ax = plt.subplots(figsize=(7.5, 3.0), dpi=110)

    freqs = [(k + 1) * f0_hz for k in range(len(harmonic_amplitudes))]
    labels = [f"H{k + 1}\n{f:.0f} Hz" for k, f in enumerate(freqs)]

    bars = ax.bar(labels, harmonic_amplitudes, color="#17a2b8", edgecolor="#0f6674")
    for bar, amp in zip(bars, harmonic_amplitudes):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            amp + 0.015,
            f"{amp:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_title(f"Harmonic Composition (F0 = {f0_hz:.1f} Hz)")
    ax.set_ylabel("Normalized Weight")
    ax.set_ylim(0.0, max(0.2, max(harmonic_amplitudes, default=0.5) * 1.22))
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig
