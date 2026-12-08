"""Streamlit dashboard for the Emotion-Adaptive Speech Prosthesis.

Starter dashboard aligned with the larynx-loss acoustic excitation concept
and configurable average timing baseline (no personal calibration workflow).
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from modules.emotion_engine import (
    CONTOUR_STYLES,
    MAX_DURATION_SCALE,
    MAX_F0_HZ,
    MAX_RATE_SCALE,
    MAX_SAFE_AMPLITUDE,
    MIN_DURATION_SCALE,
    MIN_F0_HZ,
    MIN_RATE_SCALE,
    MIN_SAFE_AMPLITUDE,
    SUPPORTED_EMOTIONS,
    AverageTimingBaseline,
    EmotionParameters,
    apply_emotion_to_baseline,
    get_default_emotion_presets,
    get_default_timing_baseline,
    load_emotion_presets,
    save_emotion_presets,
    validate_emotion_parameters,
    validate_timing_baseline,
)
from modules.excitation_generator import (
    DEFAULT_SAMPLE_RATE,
    MAX_EXPERIMENTAL_DURATION_SEC,
    GeneratedExcitation,
    generate_from_prediction,
    synthesize_harmonic_excitation,
)
from modules.feature_extractor import extract_features
from modules.ml_model import (
    MIN_TRAINING_SAMPLES,
    TARGET_COLUMNS,
    ExcitationParameters,
    ExcitationPredictorModel,
    predict_excitation_parameters,
)
from modules.text_processor import ARTICULATORY_MECHANISMS, TextAnalysisResult, process_text
from modules.visualization import (
    plot_amplitude_and_timing,
    plot_harmonic_spectrum,
    plot_pitch_contour,
    plot_spectrogram,
    plot_waveform,
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
RAVDESS_CSV_PATH = DATASET_DIR / "ravdess_features.csv"
EMOTION_CONFIG_PATH = DATASET_DIR / "emotion_config.json"
MODELS_DIR = BASE_DIR / "models"
ML_MODEL_PATH = MODELS_DIR / "prosody_model.pkl"
LEGACY_ML_MODEL_PATH = MODELS_DIR / "excitation_rf_model.joblib"
RECORDINGS_DIR = BASE_DIR / "recordings"

SECTIONS = [
    "Home",
    "Text Input",
    "Emotion & Timing Baseline",
    "Prediction",
    "Excitation Generator",
    "Visualization",
    "Model Training",
]

REQUIRED_PACKAGES = [
    ("streamlit", "Streamlit UI framework"),
    ("numpy", "NumPy array and signal math"),
    ("scipy", "SciPy signal processing and WAV export"),
    ("librosa", "Librosa audio and acoustic analysis"),
    ("phonemizer", "Phonemizer G2P / eSpeak wrapper"),
    ("pandas", "Pandas tabular dataset & CSV storage"),
    ("sklearn", "Scikit-learn regression models"),
    ("matplotlib", "Matplotlib waveform & spectrogram plots"),
    ("joblib", "Joblib model serialization"),
]


def detect_espeak() -> str | None:
    """Locate eSpeak NG executable or shared library on PATH or standard Windows dirs."""
    found = shutil.which("espeak-ng") or shutil.which("espeak")
    if found:
        return found

    win_dll_candidates = [
        Path(r"C:\Program Files\eSpeak NG\libespeak-ng.dll"),
        Path(r"C:\Program Files (x86)\eSpeak NG\libespeak-ng.dll"),
    ]
    for dll in win_dll_candidates:
        if dll.exists():
            os.environ.setdefault("PHONEMIZER_ESPEAK_LIBRARY", str(dll))
            return str(dll)

    win_exe_candidates = [
        Path(r"C:\Program Files\eSpeak NG\espeak-ng.exe"),
        Path(r"C:\Program Files (x86)\eSpeak NG\espeak-ng.exe"),
    ]
    for exe in win_exe_candidates:
        if exe.exists():
            return str(exe)
    return None


def check_environment() -> dict[str, object]:
    """Inspect Python runtime, required packages, and eSpeak availability."""
    packages = {
        name: {
            "description": desc,
            "installed": importlib.util.find_spec(name) is not None,
        }
        for name, desc in REQUIRED_PACKAGES
    }
    espeak_path = detect_espeak()
    return {
        "python_version": platform.python_version(),
        "python_arch": platform.architecture()[0],
        "python_executable": sys.executable,
        "packages": packages,
        "espeak_path": espeak_path,
    }


def render_sidebar(env_info: dict[str, object]) -> str:
    """Render sidebar navigation and prototype environment status."""
    st.sidebar.title("Speech Prosthesis")
    st.sidebar.caption("Experimental Research Prototype (Software Only)")

    selected = st.sidebar.radio("Navigation", SECTIONS, index=0)

    st.sidebar.divider()
    st.sidebar.subheader("Prototype Status")
    ml_active = _get_loaded_ml_model()
    ml_label = (
        f"ML Active (`{ML_MODEL_PATH.name}`)"
        if ml_active is not None and ml_active.is_trained
        else "Rule-Based Baseline (No ML model)"
    )
    st.sidebar.markdown(
        f"- **Python:** `{env_info['python_version']}` ({env_info['python_arch']})\n"
        f"- **eSpeak Backend:** {'Available' if env_info['espeak_path'] else 'Not found (orthographic fallback active)'}\n"
        f"- **Predictor:** {ml_label}"
    )

    installed_count = sum(
        1 for pkg in env_info["packages"].values() if pkg["installed"]
    )
    total_count = len(env_info["packages"])
    st.sidebar.progress(
        installed_count / total_count,
        text=f"Dependencies: {installed_count}/{total_count} detected",
    )
    return selected


def render_home(env_info: dict[str, object]) -> None:
    """Render the Home overview, research scope, workflow, and environment panel."""
    st.title("Emotion-Adaptive Speech Prosthesis")
    st.caption(
        "Final-Year ECE Software Prototype — Acoustic Excitation Research for Laryngectomy Speech Assistance"
    )

    st.info(
        "**Project Concept:** Designed for individuals who have lost their voice box (larynx) "
        "but retain functional oral articulators (tongue, lips, jaw, and oral cavity). Rather than "
        "acting as a conventional text-to-speech (TTS) system, this software models and generates "
        "a **continuous, buzz-like harmonic excitation signal** using emotion-adaptive pitch, "
        "amplitude, harmonics, and a configurable **average timing baseline** (~105 WPM, ~570 ms "
        "average word duration, 150 ms short pause, 400 ms long pause) for oral articulation testing."
    )

    st.warning(
        "**Safety & Validation Boundary:** Audio previews and WAV exports are strictly for "
        "**safe, low-volume external testing and analysis**. Do **not** place ordinary speakers or "
        "headphones inside the mouth. Physical intraoral acoustic coupling, consonant intelligibility, "
        "and ESP32 hardware control require separate experimental validation in future stages."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("System Workflow")
        st.markdown(
            """
            1. **Text Input:** Segment text into words, syllables, phonemes, and vowel/consonant classes.
            2. **Emotion & Timing Baseline:** Choose `Neutral`, `Happy`, `Sad`, or `Angry` and tune average timing defaults.
            3. **Prediction:** Combine text, emotion, and timing baseline to estimate excitation parameters.
            4. **Excitation Generator:** Synthesize a buzz-like harmonic waveform for safe external preview & WAV export.
            5. **Visualization:** Inspect pitch contours, amplitude modulation, timing, waveform, and spectrogram.
            6. **Model Training:** Train Scikit-learn regression models only when real target data is collected.
            """
        )

    with col2:
        st.subheader("Software vs. User Articulation")
        st.markdown(
            """
            - **Software Generates:** Phonetic/articulatory timing requirements, emotion-modulated F0/harmonics/amplitude, and continuous buzz-like excitation signals.
            - **User Produces:** Oral cavity resonance shaping and articulatory constrictions (vowels, plosives, fricatives, nasals, approximants) via tongue, lips, and jaw.
            - **Future Hardware Scope:** Modular excitation parameters ready for future embedded (e.g., ESP32) delivery — not implemented in this software-only phase.
            """
        )

        st.subheader("Workspace Directories")
        st.markdown(
            f"- `dataset/`: `{DATASET_DIR.exists()}` (reserved for real collected target datasets)\n"
            f"- `models/`: `{MODELS_DIR.exists()}` (saved ML models)\n"
            f"- `recordings/`: `{RECORDINGS_DIR.exists()}` (exported excitation WAVs)\n"
            f"- `modules/`: `{(BASE_DIR / 'modules').exists()}` (modular processing pipeline)"
        )

    st.divider()
    st.subheader("Environment & Dependency Check")
    if env_info["python_version"][:4] != "3.11":
        st.warning(
            f"Detected Python {env_info['python_version']} ({env_info['python_arch']}). "
            "Python 3.11 (64-bit) is recommended for full scientific package compatibility."
        )
    if not env_info["espeak_path"]:
        st.warning(
            "eSpeak NG was not detected on PATH or standard Windows directories. "
            "Install eSpeak NG for full IPA phonemization (an orthographic fallback is available)."
        )

    cols = st.columns(3)
    for idx, (pkg_name, pkg_meta) in enumerate(env_info["packages"].items()):
        with cols[idx % 3]:
            status = "Installed" if pkg_meta["installed"] else "Missing"
            st.markdown(f"**`{pkg_name}`**: {status}  \n_{pkg_meta['description']}_")


def render_text_input() -> None:
    """Render Phase 2 Text Input, Phoneme Conversion, and Articulatory Breakdown."""
    st.title("Text Input & Phoneme Analysis")
    st.caption(
        "Convert typed communication text into words, estimated syllables, preserved "
        "punctuation, eSpeak NG phonemes, and vowel/consonant articulatory classes."
    )

    sample_sentences = {
        "Custom (type below)": st.session_state.get(
            "input_text", "Hello, how are you feeling today?"
        ),
        "Greeting (Neutral)": "Hello, how are you feeling today?",
        "Request (Vowels & Nasals)": "Please pass me a glass of warm water.",
        "Urgent (Plosives & Fricatives)": "Stop! Watch out for that sharp step.",
    }

    col_preset, col_lang = st.columns([3, 1])
    with col_preset:
        preset_choice = st.selectbox(
            "Quick Example Sentence",
            list(sample_sentences.keys()),
            index=0,
        )
    with col_lang:
        language = st.selectbox("eSpeak Accent", ["en-us", "en-gb"], index=0)

    default_text = (
        st.session_state.get("input_text", "Hello, how are you feeling today?")
        if preset_choice == "Custom (type below)"
        else sample_sentences[preset_choice]
    )

    user_text = st.text_area(
        "Enter the sentence you want to communicate:",
        value=default_text,
        height=100,
        placeholder="Type a sentence with punctuation (e.g., Hello! Can you hear me?)",
    )

    if st.button("Analyze Text & Phonemes", type="primary") or (
        "text_analysis" not in st.session_state and user_text.strip()
    ):
        st.session_state["input_text"] = user_text
        st.session_state["text_analysis"] = process_text(user_text, language=language)
        st.session_state.pop("predicted_excitation", None)
        st.session_state.pop("prediction_signature", None)
        st.session_state.pop("generated_excitation", None)

    analysis: TextAnalysisResult | None = st.session_state.get("text_analysis")
    if analysis is None:
        st.info("Enter a sentence above and click **Analyze Text & Phonemes**.")
        return

    for warning in analysis.warnings:
        st.warning(warning)

    if not analysis.is_valid:
        return

    st.subheader("1. Phonetic Summary & Preserved Punctuation")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Words", analysis.word_count)
    m2.metric("Est. Syllables", analysis.syllable_count)
    m3.metric("Phonemes", analysis.phoneme_count)
    m4.metric("Vowels", analysis.vowel_count)
    m5.metric("Consonants", analysis.consonant_count)
    m6.metric("Punctuation", len(analysis.preserved_punctuation))

    st.markdown("**Full Sentence IPA Sequence (punctuation preserved):**")
    st.code(analysis.sentence_ipa or "(none)", language=None)
    st.caption(
        f"Phonemization backend: `{analysis.backend_used}` | Language: `{analysis.language}`"
    )

    st.subheader("2. Vowel vs. Consonant Articulatory Breakdown")
    class_rows = [
        {
            "Sound Class": cls_name.title(),
            "Count": analysis.category_counts.get(cls_name, 0),
            "Oral Articulation Requirement": ARTICULATORY_MECHANISMS[cls_name],
        }
        for cls_name in ("vowel", "plosive", "fricative", "affricate", "nasal", "approximant", "other")
        if analysis.category_counts.get(cls_name, 0) > 0 or cls_name != "other"
    ]
    st.dataframe(pd.DataFrame(class_rows), width="stretch", hide_index=True)

    st.subheader("3. Word-by-Word Syllable & Phoneme Breakdown")
    if analysis.words:
        word_rows = [
            {
                "Original Token": w.original,
                "Clean Word": w.clean_word,
                "Punctuation": (w.leading_punctuation + " " + w.trailing_punctuation).strip() or "—",
                "Est. Syllables": " · ".join(w.syllables),
                "Syllable Count": w.syllable_count,
                "IPA Phonemes": w.ipa_string or "—",
                "Vowels": w.category_counts["vowel"],
                "Consonants": sum(
                    w.category_counts[c]
                    for c in ("plosive", "fricative", "affricate", "nasal", "approximant")
                ),
                "Status / Notes": "; ".join(w.notes) if w.notes else ("Unsupported" if w.unsupported else "OK"),
            }
            for w in analysis.words
        ]
        st.dataframe(pd.DataFrame(word_rows), width="stretch", hide_index=True)
    else:
        st.info("No words to display.")

    with st.expander("Detailed Phoneme Sequence & Heuristic Timing Weights"):
        if analysis.phoneme_sequence:
            ph_rows = [
                {
                    "#": idx + 1,
                    "IPA": ph.symbol,
                    "Base": ph.base_symbol,
                    "Class": ph.category.title(),
                    "Type": "Vowel" if ph.is_vowel else ("Consonant" if ph.is_consonant else "Other"),
                    "Stressed": "Yes" if ph.stressed else "No",
                    "Init. Duration Weight": ph.relative_duration_weight,
                    "Articulatory Mechanism": ph.articulatory_mechanism,
                }
                for idx, ph in enumerate(analysis.phoneme_sequence)
            ]
            st.dataframe(pd.DataFrame(ph_rows), width="stretch", hide_index=True)
        else:
            st.write("No phoneme tokens extracted.")


def _ensure_emotion_state() -> dict[str, EmotionParameters]:
    """Initialize emotion presets, active emotion, and timing baseline in session_state."""
    if "emotion_presets" not in st.session_state:
        st.session_state["emotion_presets"] = load_emotion_presets(EMOTION_CONFIG_PATH)
    if "selected_emotion" not in st.session_state:
        st.session_state["selected_emotion"] = "Neutral"
    if "timing_baseline" not in st.session_state:
        st.session_state["timing_baseline"] = get_default_timing_baseline()
    presets: dict[str, EmotionParameters] = st.session_state["emotion_presets"]
    st.session_state["active_emotion_params"] = presets[
        st.session_state["selected_emotion"]
    ]
    return presets


def _current_pipeline_signature(
    text: str,
    emotion_params: EmotionParameters,
    timing_baseline: AverageTimingBaseline,
    use_ml: bool,
    ml_model: ExcitationPredictorModel | None,
) -> tuple[object, ...]:
    """Build a lightweight hashable signature of upstream prediction inputs."""
    ml_tag = (
        ml_model.metrics.trained_at
        if ml_model is not None and ml_model.is_trained and ml_model.metrics is not None
        else ("trained" if ml_model is not None and ml_model.is_trained else "none")
    )
    return (
        text.strip(),
        tuple(sorted(emotion_params.to_dict().items())),
        tuple(sorted(timing_baseline.to_dict().items())),
        bool(use_ml),
        ml_tag,
    )


def _get_loaded_ml_model() -> ExcitationPredictorModel | None:
    """Return in-session or on-disk trained RandomForestRegressor if available."""
    cached = st.session_state.get("ml_model")
    if isinstance(cached, ExcitationPredictorModel) and cached.is_trained:
        return cached
    for candidate_path in (ML_MODEL_PATH, LEGACY_ML_MODEL_PATH):
        if candidate_path.exists():
            try:
                loaded = ExcitationPredictorModel.load(candidate_path)
                st.session_state["ml_model"] = loaded
                return loaded
            except Exception:
                continue
    return None


def render_emotion_and_baseline() -> None:
    """Render Emotion Selection & Configurable Average Timing Baseline."""
    st.title("Emotion & Timing Baseline")
    st.caption(
        "Select an emotional tone and tune excitation rules along with the configurable "
        "average timing baseline (~105 WPM, ~570 ms/word, 150 ms short pause, 400 ms long pause)."
    )

    presets = _ensure_emotion_state()

    selected_emotion = st.radio(
        "Select Emotional Tone",
        list(SUPPORTED_EMOTIONS),
        index=list(SUPPORTED_EMOTIONS).index(st.session_state["selected_emotion"]),
        horizontal=True,
    )
    st.session_state["selected_emotion"] = selected_emotion
    current = presets[selected_emotion]

    st.info(f"**{selected_emotion} Profile:** {current.description}")

    st.subheader("Adjust Rule Parameters for This Emotion")
    col1, col2 = st.columns(2)

    with col1:
        pitch_min, pitch_max = st.slider(
            "Pitch Range (Min – Max F0 in Hz)",
            min_value=float(MIN_F0_HZ),
            max_value=float(MAX_F0_HZ),
            value=(float(current.pitch_min_hz), float(current.pitch_max_hz)),
            step=1.0,
            key=f"pitch_range_{selected_emotion}",
        )
        base_f0 = st.slider(
            "Nominal Base F0 (Hz)",
            min_value=float(pitch_min),
            max_value=float(pitch_max),
            value=float(min(max(current.base_f0_hz, pitch_min), pitch_max)),
            step=1.0,
            key=f"base_f0_{selected_emotion}",
        )
        pitch_variation = st.slider(
            "Pitch Variation (0 = flat, 1 = wide expressive contour)",
            min_value=0.0,
            max_value=1.0,
            value=float(current.pitch_variation),
            step=0.01,
            key=f"pitch_var_{selected_emotion}",
        )
        amplitude = st.slider(
            "Safe Excitation Amplitude (0.05 – 0.85)",
            min_value=float(MIN_SAFE_AMPLITUDE),
            max_value=float(MAX_SAFE_AMPLITUDE),
            value=float(current.amplitude),
            step=0.01,
            key=f"amplitude_{selected_emotion}",
        )

    with col2:
        speaking_rate_scale = st.slider(
            "Speaking Rate Multiplier",
            min_value=float(MIN_RATE_SCALE),
            max_value=float(MAX_RATE_SCALE),
            value=float(current.speaking_rate_scale),
            step=0.01,
            key=f"rate_scale_{selected_emotion}",
        )
        syllable_duration_scale = st.slider(
            "Syllable Duration Multiplier",
            min_value=float(MIN_DURATION_SCALE),
            max_value=float(MAX_DURATION_SCALE),
            value=float(current.syllable_duration_scale),
            step=0.01,
            key=f"syl_scale_{selected_emotion}",
        )
        pause_duration_scale = st.slider(
            "Pause Duration Multiplier",
            min_value=float(MIN_DURATION_SCALE),
            max_value=float(MAX_DURATION_SCALE),
            value=float(current.pause_duration_scale),
            step=0.01,
            key=f"pause_scale_{selected_emotion}",
        )
        harmonic_brightness = st.slider(
            "Harmonic Brightness (upper-harmonic strength)",
            min_value=0.10,
            max_value=1.00,
            value=float(current.harmonic_brightness),
            step=0.01,
            key=f"brightness_{selected_emotion}",
        )
        contour_style = st.selectbox(
            "Pitch Contour Style",
            list(CONTOUR_STYLES),
            index=list(CONTOUR_STYLES).index(current.contour_style),
            key=f"contour_{selected_emotion}",
        )

    defaults = get_default_emotion_presets()[selected_emotion]
    is_customized = any(
        [
            abs(pitch_min - defaults.pitch_min_hz) > 1e-6,
            abs(pitch_max - defaults.pitch_max_hz) > 1e-6,
            abs(base_f0 - defaults.base_f0_hz) > 1e-6,
            abs(pitch_variation - defaults.pitch_variation) > 1e-6,
            abs(amplitude - defaults.amplitude) > 1e-6,
            abs(speaking_rate_scale - defaults.speaking_rate_scale) > 1e-6,
            abs(syllable_duration_scale - defaults.syllable_duration_scale) > 1e-6,
            abs(pause_duration_scale - defaults.pause_duration_scale) > 1e-6,
            abs(harmonic_brightness - defaults.harmonic_brightness) > 1e-6,
            contour_style != defaults.contour_style,
        ]
    )

    candidate = EmotionParameters(
        emotion=selected_emotion,
        base_f0_hz=base_f0,
        pitch_min_hz=pitch_min,
        pitch_max_hz=pitch_max,
        pitch_variation=pitch_variation,
        amplitude=amplitude,
        speaking_rate_scale=speaking_rate_scale,
        syllable_duration_scale=syllable_duration_scale,
        pause_duration_scale=pause_duration_scale,
        harmonic_brightness=harmonic_brightness,
        contour_style=contour_style,
        description=current.description,
        is_customized=is_customized,
    )
    validated, warnings = validate_emotion_parameters(candidate)
    for w in warnings:
        st.warning(w)

    presets[selected_emotion] = validated
    st.session_state["active_emotion_params"] = validated

    btn_col1, btn_col2, btn_col3 = st.columns(3)
    with btn_col1:
        if st.button("Save Emotion Configuration", type="primary"):
            save_emotion_presets(presets, EMOTION_CONFIG_PATH)
            st.success(f"Saved emotion settings to `{EMOTION_CONFIG_PATH.name}`.")
    with btn_col2:
        if st.button(f"Reset '{selected_emotion}' to Default"):
            presets[selected_emotion] = get_default_emotion_presets()[selected_emotion]
            st.session_state["active_emotion_params"] = presets[selected_emotion]
            save_emotion_presets(presets, EMOTION_CONFIG_PATH)
            st.rerun()
    with btn_col3:
        if st.button("Reset All Emotions to Defaults"):
            st.session_state["emotion_presets"] = get_default_emotion_presets()
            st.session_state["active_emotion_params"] = st.session_state["emotion_presets"][
                selected_emotion
            ]
            save_emotion_presets(st.session_state["emotion_presets"], EMOTION_CONFIG_PATH)
            st.rerun()

    st.divider()
    st.subheader("Average Timing Baseline (For Testing)")
    st.caption(
        "Configurable average timing defaults replacing personal calibration for testing "
        "(defaults: ~105 WPM, ~570 ms word duration, 230 ms syllable, 150 ms short pause, 400 ms long pause)."
    )
    tb_current: AverageTimingBaseline = st.session_state["timing_baseline"]
    tb_col1, tb_col2 = st.columns(2)
    with tb_col1:
        tb_wpm = st.slider(
            "Baseline Speaking Rate (WPM)",
            min_value=50.0,
            max_value=200.0,
            value=float(tb_current.wpm),
            step=1.0,
            key="tb_wpm_slider",
        )
        tb_word_ms = st.slider(
            "Average Word Duration (ms)",
            min_value=250.0,
            max_value=1200.0,
            value=float(tb_current.avg_word_duration_ms),
            step=10.0,
            key="tb_word_ms_slider",
        )
        tb_syl_ms = st.slider(
            "Average Syllable Duration (ms)",
            min_value=100.0,
            max_value=500.0,
            value=float(tb_current.avg_syllable_duration_ms),
            step=5.0,
            key="tb_syl_ms_slider",
        )
    with tb_col2:
        tb_short_ms = st.slider(
            "Short Pause Duration — commas/semicolons (ms)",
            min_value=50.0,
            max_value=500.0,
            value=float(tb_current.short_pause_ms),
            step=10.0,
            key="tb_short_ms_slider",
        )
        tb_long_ms = st.slider(
            "Long Pause Duration — sentence ends (ms)",
            min_value=120.0,
            max_value=1200.0,
            value=float(tb_current.long_pause_ms),
            step=10.0,
            key="tb_long_ms_slider",
        )
        if st.button("Reset Average Timing Baseline"):
            st.session_state["timing_baseline"] = get_default_timing_baseline()
            st.rerun()

    tb_validated, tb_warnings = validate_timing_baseline(
        AverageTimingBaseline(
            wpm=tb_wpm,
            avg_word_duration_ms=tb_word_ms,
            avg_syllable_duration_ms=tb_syl_ms,
            short_pause_ms=tb_short_ms,
            long_pause_ms=tb_long_ms,
        )
    )
    for w in tb_warnings:
        st.warning(w)
    st.session_state["timing_baseline"] = tb_validated

    st.subheader("Effective Baseline Preview (Rule-Based)")
    preview = apply_emotion_to_baseline(validated, timing_baseline=tb_validated)
    p1, p2, p3, p4, p5, p6 = st.columns(6)
    p1.metric("Base F0", f"{preview['effective_f0_hz']} Hz")
    p2.metric("Pitch Span", f"{preview['effective_pitch_range_hz']} Hz")
    p3.metric("Amplitude", f"{preview['amplitude']:.2f}")
    p4.metric(
        "Word Dur.",
        f"{preview['effective_word_duration_sec'] * 1000:.0f} ms",
    )
    p5.metric(
        "Short Pause",
        f"{preview['effective_pause_duration_sec'] * 1000:.0f} ms",
    )
    p6.metric(
        "Long Pause",
        f"{preview['effective_long_pause_duration_sec'] * 1000:.0f} ms",
    )
    st.caption(
        f"Effective speaking rate for **{selected_emotion}**: `{preview['effective_wpm']} WPM` | "
        f"Effective syllable duration: `{preview['effective_syllable_duration_sec'] * 1000:.0f} ms`."
    )

    st.subheader("All Configured Emotion Profiles")
    comparison_rows = [
        {
            "Emotion": name,
            "Base F0 (Hz)": presets[name].base_f0_hz,
            "Pitch Range (Hz)": f"{presets[name].pitch_min_hz:.0f}–{presets[name].pitch_max_hz:.0f}",
            "Pitch Var.": presets[name].pitch_variation,
            "Amplitude": presets[name].amplitude,
            "Rate Scale": presets[name].speaking_rate_scale,
            "Syllable Scale": presets[name].syllable_duration_scale,
            "Pause Scale": presets[name].pause_duration_scale,
            "Brightness": presets[name].harmonic_brightness,
            "Customized": "Yes" if presets[name].is_customized else "Default",
        }
        for name in SUPPORTED_EMOTIONS
    ]
    st.dataframe(pd.DataFrame(comparison_rows), width="stretch", hide_index=True)


def render_prediction() -> None:
    """Render Excitation Parameter Prediction (Feature Extraction + Rule/ML Pipeline)."""
    st.title("Excitation Parameter Prediction")
    st.caption(
        "Combine processed text features, selected emotional tone, and the configurable "
        "average timing baseline to predict acoustic excitation parameters."
    )

    presets = _ensure_emotion_state()
    timing_baseline: AverageTimingBaseline = st.session_state["timing_baseline"]

    # Allow quick sentence entry/override right here or reuse Text Input session state
    current_text = st.session_state.get("input_text", "Hello, how are you feeling today?")
    col_txt, col_emo = st.columns([3, 1])
    with col_txt:
        sentence_input = st.text_input(
            "Sentence to Predict Excitation For",
            value=current_text,
        )
    with col_emo:
        emotion_choice = st.selectbox(
            "Emotion",
            list(SUPPORTED_EMOTIONS),
            index=list(SUPPORTED_EMOTIONS).index(st.session_state["selected_emotion"]),
        )
        st.session_state["selected_emotion"] = emotion_choice

    active_emotion = presets[emotion_choice]
    st.session_state["active_emotion_params"] = active_emotion

    ml_model = _get_loaded_ml_model()
    mode_options = ["Auto (ML if trained, else Rule-Based)", "Rule-Based Baseline Only"]
    if ml_model is not None and ml_model.is_trained:
        mode_options.append("ML Model Only (RandomForestRegressor)")

    pred_mode = st.radio("Prediction Engine", mode_options, horizontal=True)
    use_ml = pred_mode != "Rule-Based Baseline Only"
    st.session_state["preferred_use_ml"] = use_ml
    current_sig = _current_pipeline_signature(
        sentence_input, active_emotion, timing_baseline, use_ml, ml_model
    )

    if (
        st.button("Predict Excitation Parameters", type="primary")
        or ("predicted_excitation" not in st.session_state and sentence_input.strip())
        or (
            sentence_input.strip()
            and st.session_state.get("prediction_signature") != current_sig
        )
    ):
        st.session_state["input_text"] = sentence_input
        text_res = process_text(sentence_input)
        st.session_state["text_analysis"] = text_res
        if text_res.is_valid and text_res.word_count > 0:
            fv = extract_features(text_res, active_emotion, timing_baseline)
            st.session_state["extracted_features"] = fv
            st.session_state["predicted_excitation"] = predict_excitation_parameters(
                text_analysis=text_res,
                emotion_params=active_emotion,
                timing_baseline=timing_baseline,
                ml_model=ml_model,
                use_ml=use_ml,
            )
            st.session_state["prediction_signature"] = current_sig
            st.session_state.pop("generated_excitation", None)
        else:
            st.session_state["predicted_excitation"] = None
            st.session_state.pop("prediction_signature", None)
            st.session_state.pop("generated_excitation", None)

    text_res: TextAnalysisResult | None = st.session_state.get("text_analysis")
    prediction: ExcitationParameters | None = st.session_state.get("predicted_excitation")

    if text_res is None or not text_res.is_valid or text_res.word_count == 0 or prediction is None:
        st.warning("Enter at least one pronounceable word and click **Predict Excitation Parameters**.")
        return

    if prediction.prediction_source == "random_forest_ml":
        origin_note = (
            "RAVDESS normal speech recordings"
            if prediction.training_data_origin == "ravdess_normal_speech"
            else "collected target data"
        )
        st.success(
            f"Prediction Source: **Trained Scikit-learn `RandomForestRegressor`** "
            f"(`{ML_MODEL_PATH.name}` — trained on {origin_note})."
        )
    else:
        st.info(
            f"Prediction Source: **Rule-Based Baseline** "
            f"(Emotion: `{prediction.emotion}` | Contour: `{prediction.contour_style}`)."
        )

    for w in prediction.warnings:
        st.warning(w)

    st.subheader("1. Predicted Acoustic Excitation Parameters")
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Base F0", f"{prediction.f0_hz:.1f} Hz")
    r1c2.metric("Pitch Range", f"{prediction.pitch_min_hz:.0f}–{prediction.pitch_max_hz:.0f} Hz")
    r1c3.metric("Pitch Variation", f"{prediction.pitch_variation:.2f}")
    r1c4.metric("Safe Amplitude", f"{prediction.amplitude:.3f}")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("Syllable Dur.", f"{prediction.syllable_duration_ms:.0f} ms")
    r2c2.metric("Word Dur.", f"{prediction.word_duration_ms:.0f} ms")
    r2c3.metric(
        "Pauses (Short / Long)",
        f"{prediction.short_pause_ms:.0f} / {prediction.long_pause_ms:.0f} ms",
    )
    r2c4.metric(
        "Rate / Total Dur.",
        f"{prediction.speaking_rate_wpm:.1f} WPM · {prediction.estimated_total_duration_sec:.2f} s",
    )

    st.subheader("2. Harmonic Composition Profile (Normalized Weights)")
    harm_df = pd.DataFrame(
        [
            {
                "Harmonic": f"H{idx + 1} ({(idx + 1) * prediction.f0_hz:.1f} Hz)",
                "Relative Amplitude": amp,
            }
            for idx, amp in enumerate(prediction.harmonic_amplitudes)
        ]
    )
    col_htbl, col_hchart = st.columns([1, 2])
    with col_htbl:
        st.dataframe(harm_df, width="stretch", hide_index=True)
    with col_hchart:
        st.bar_chart(harm_df.set_index("Harmonic")["Relative Amplitude"])

    st.subheader("3. Word & Pause Articulation Timing Plan")
    if prediction.timing_plan:
        plan_rows = [
            {
                "#": idx + 1,
                "Type": seg.segment_type.title(),
                "Token / Pause": seg.label,
                "Duration (ms)": seg.duration_ms,
                "Syllables": seg.syllable_count,
                "Target F0 (Hz)": seg.target_f0_hz,
                "Amplitude": seg.amplitude,
                "Phoneme Classes": ", ".join(seg.phoneme_classes) if seg.phoneme_classes else "—",
            }
            for idx, seg in enumerate(prediction.timing_plan)
        ]
        st.dataframe(pd.DataFrame(plan_rows), width="stretch", hide_index=True)

    fv = st.session_state.get("extracted_features")
    if fv is not None:
        with st.expander("Extracted Numerical Feature Vector (35 Features)"):
            st.dataframe(fv.to_dataframe().T.rename(columns={0: "Value"}), width="stretch")

    with st.expander("Hardware-Agnostic Excitation Payload (Future ESP32-Ready JSON)"):
        st.json(prediction.to_dict())


def render_model_training() -> None:
    """Render Scikit-learn RandomForestRegressor Training & Evaluation UI."""
    st.title("Machine-Learning Model Training & Evaluation")
    st.caption(
        "Train a Scikit-learn RandomForestRegressor on extracted RAVDESS acoustic features "
        "(`dataset/ravdess_features.csv`) or a real collected target CSV. When no trained "
        "model exists, the system automatically falls back to the rule-based baseline."
    )

    existing = _get_loaded_ml_model()
    if existing is not None and existing.is_trained and existing.metrics is not None:
        m = existing.metrics
        origin_label = (
            "RAVDESS normal speech recordings (not oral-articulated prosthesis experiments)"
            if existing.training_data_origin == "ravdess_normal_speech"
            else "custom collected target CSV"
        )
        st.success(
            f"Active trained model: `{ML_MODEL_PATH.name}` | Samples: **{m.sample_count}** | "
            f"Overall MAE: **{m.mae_overall:.3f}** | R²: **{m.r2_overall:.3f}**  \n"
            f"Data origin: _{origin_label}_"
        )
        if st.button("Unload / Delete Saved ML Model (Revert to Rule-Based Fallback)"):
            for p in (ML_MODEL_PATH, LEGACY_ML_MODEL_PATH):
                if p.exists():
                    p.unlink()
            st.session_state["ml_model"] = None
            st.session_state.pop("predicted_excitation", None)
            st.info("Saved ML model removed. `Auto` mode now uses the rule-based baseline.")
            st.rerun()
    else:
        st.warning(
            f"No trained ML model exists yet (`{ML_MODEL_PATH.name}` not found). "
            "`Auto` prediction currently falls back to the rule-based baseline."
        )

    st.subheader("1. Select Training Dataset")
    local_real_csv = DATASET_DIR / "real_target_data.csv"
    source_options: list[str] = []
    if RAVDESS_CSV_PATH.exists() and RAVDESS_CSV_PATH.stat().st_size > 0:
        source_options.append(f"Extracted RAVDESS CSV ({RAVDESS_CSV_PATH.name})")
    if local_real_csv.exists() and local_real_csv.stat().st_size > 0:
        source_options.append(f"Local Target CSV ({local_real_csv.name})")
    source_options.append("Upload CSV File")

    selected_source = st.radio("Dataset Source", source_options, horizontal=True)

    df_to_train: pd.DataFrame | None = None
    source_label = ""
    if selected_source.startswith("Extracted RAVDESS CSV"):
        df_to_train = pd.read_csv(RAVDESS_CSV_PATH)
        source_label = RAVDESS_CSV_PATH.name
    elif selected_source.startswith("Local Target CSV"):
        df_to_train = pd.read_csv(local_real_csv)
        source_label = local_real_csv.name
    else:
        uploaded_csv = st.file_uploader("Upload RAVDESS or Real Target CSV", type=["csv"])
        if uploaded_csv is not None:
            df_to_train = pd.read_csv(uploaded_csv)
            source_label = uploaded_csv.name

    with st.expander("Supported CSV Schemas & Empty Template"):
        template_cols = ["text", "emotion", *TARGET_COLUMNS]
        template_df = pd.DataFrame(columns=template_cols)
        st.markdown(
            "- **RAVDESS CSV (`dataset/ravdess_features.csv`):** Generated by "
            "`scripts/extract_ravdess_features.py` (`emotion`, `duration_sec`, `mean_f0`, "
            "`rms_energy`, `voiced_fraction`, `spectral_centroid_mean`, `statement_text`).\n"
            "- **Direct Target CSV:** `text`, `emotion`, and "
            + ", ".join(f"`{c}`" for c in TARGET_COLUMNS)
        )
        st.download_button(
            "Download Empty Direct-Target CSV Template",
            data=template_df.to_csv(index=False),
            file_name="excitation_target_template.csv",
            mime="text/csv",
        )

    if df_to_train is None:
        st.info(
            "Select `dataset/ravdess_features.csv` (generated via `scripts/extract_ravdess_features.py`) "
            "or upload a valid CSV to inspect and train."
        )
        return

    st.subheader("2. Dataset Preview & Training")
    is_ravdess = ExcitationPredictorModel.is_ravdess_dataframe(df_to_train)
    if is_ravdess:
        st.info(
            "**Research Disclaimer:** This dataset contains **RAVDESS normal human speech recordings**, "
            "NOT oral-articulated speech prosthesis trials. Acoustic targets (`f0_hz`, safe `amplitude`, "
            "`syllable_duration_ms`, pause estimates, and `harmonic_brightness`) are mapped from measured "
            "RAVDESS features as an initial prosodic baseline."
        )

    c_rows, c_emo = st.columns([1, 2])
    with c_rows:
        st.metric("Loaded Rows", len(df_to_train))
    with c_emo:
        if "emotion" in df_to_train.columns:
            counts = df_to_train["emotion"].value_counts().to_dict()
            st.write("**Emotion Breakdown:**", counts)

    st.dataframe(df_to_train.head(10), width="stretch", hide_index=True)

    if len(df_to_train) < MIN_TRAINING_SAMPLES:
        st.warning(
            f"Insufficient real samples ({len(df_to_train)}/{MIN_TRAINING_SAMPLES}). "
            "Training requires at least 15 rows."
        )
        return

    n_trees = st.slider("RandomForest Trees (n_estimators)", 25, 300, 100, step=25)
    if st.button("Train & Save Prosody Model (models/prosody_model.pkl)", type="primary"):
        try:
            trainer = ExcitationPredictorModel(n_estimators=n_trees)
            metrics = trainer.train_from_dataframe(
                df_to_train,
                timing_baseline=st.session_state.get("timing_baseline"),
                source_name=source_label,
            )
            trainer.save(ML_MODEL_PATH)
            st.session_state["ml_model"] = trainer
            st.session_state.pop("predicted_excitation", None)
            st.success(f"Model trained and saved to `{ML_MODEL_PATH.relative_to(BASE_DIR)}`!")

            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Total Samples", metrics.sample_count)
            mc2.metric("Overall MAE", f"{metrics.mae_overall:.4f}")
            mc3.metric("Overall RMSE", f"{metrics.rmse_overall:.4f}")
            mc4.metric("Weighted R²", f"{metrics.r2_overall:.4f}")
            target_eval = pd.DataFrame(
                [
                    {
                        "Target": t,
                        "MAE": metrics.mae_by_target[t],
                        "RMSE": metrics.rmse_by_target[t],
                    }
                    for t in TARGET_COLUMNS
                ]
            )
            st.dataframe(target_eval, width="stretch", hide_index=True)
        except Exception as exc:
            st.error(f"Training failed: {exc}")


def _ensure_current_prediction() -> ExcitationParameters:
    """Return up-to-date ExcitationParameters synced with current text/emotion/baseline."""
    presets = _ensure_emotion_state()
    text_val = st.session_state.get("input_text", "Hello, how are you feeling today?")
    emotion = presets[st.session_state["selected_emotion"]]
    tb: AverageTimingBaseline = st.session_state["timing_baseline"]
    ml_model = _get_loaded_ml_model()
    use_ml = bool(st.session_state.get("preferred_use_ml", True))
    current_sig = _current_pipeline_signature(text_val, emotion, tb, use_ml, ml_model)

    pred: ExcitationParameters | None = st.session_state.get("predicted_excitation")
    if pred is not None and st.session_state.get("prediction_signature") == current_sig:
        return pred

    text_res = st.session_state.get("text_analysis")
    if text_res is None or text_res.original_text != text_val:
        text_res = process_text(text_val)
        st.session_state["text_analysis"] = text_res

    st.session_state["extracted_features"] = extract_features(text_res, emotion, tb)
    pred = predict_excitation_parameters(
        text_res, emotion, tb, ml_model=ml_model, use_ml=use_ml
    )
    st.session_state["predicted_excitation"] = pred
    st.session_state["prediction_signature"] = current_sig
    # Clear stale waveform if it came from a previous text/emotion prediction
    existing_gen: GeneratedExcitation | None = st.session_state.get("generated_excitation")
    if existing_gen is not None and existing_gen.source_text != "Manual standalone test":
        st.session_state.pop("generated_excitation", None)
    return pred


def render_excitation_generator() -> None:
    """Render Experimental Harmonic Excitation Generator & Safe WAV/Audio Preview."""
    st.title("Experimental Harmonic Excitation Generator")
    st.caption(
        "Synthesize a software-only, continuous buzz-like harmonic signal using NumPy and SciPy."
    )

    st.warning(
        "**Experimental Signal & Safety Notice:** This is an **experimental harmonic excitation "
        "signal**, NOT a conventional synthesized voice and NOT proof that the signal produces "
        "intelligible speech through an oral cavity. Listen only at a **safe, low volume on "
        "external speakers or headphones** — **never** place standard speakers or headphones "
        "inside the mouth."
    )

    prediction = _ensure_current_prediction()

    source_mode = st.radio(
        "Parameter Source",
        ["Use Predicted Parameters", "Manual Standalone Override"],
        horizontal=True,
    )

    use_timing_plan = True
    if source_mode == "Use Predicted Parameters":
        st.info(
            f"Loaded prediction for **\"{prediction.text}\"** | Emotion: `{prediction.emotion}` | "
            f"F0: `{prediction.f0_hz} Hz` | Est. Duration: `{prediction.estimated_total_duration_sec:.2f} s`"
        )
        base_f0 = float(prediction.f0_hz)
        pitch_min = float(prediction.pitch_min_hz)
        pitch_max = float(prediction.pitch_max_hz)
        pitch_var = float(prediction.pitch_variation)
        contour_style = prediction.contour_style
        overall_amp = float(prediction.amplitude)
        harm_weights = list(prediction.harmonic_amplitudes)
        duration_sec = max(0.5, float(prediction.estimated_total_duration_sec))
        use_timing_plan = st.checkbox(
            "Follow Predicted Word & Pause Timing Plan",
            value=True,
        )
    else:
        use_timing_plan = False
        c1, c2 = st.columns(2)
        with c1:
            base_f0 = st.slider(
                "Fundamental Frequency F0 (Hz)",
                min_value=float(MIN_F0_HZ),
                max_value=float(MAX_F0_HZ),
                value=float(prediction.f0_hz),
                step=1.0,
            )
            pitch_min, pitch_max = st.slider(
                "Pitch Contour Range (Hz)",
                min_value=float(MIN_F0_HZ),
                max_value=float(MAX_F0_HZ),
                value=(float(prediction.pitch_min_hz), float(prediction.pitch_max_hz)),
                step=1.0,
            )
            pitch_var = st.slider("Pitch Variation", 0.0, 1.0, float(prediction.pitch_variation), 0.01)
            contour_style = st.selectbox(
                "Contour Style",
                list(CONTOUR_STYLES),
                index=list(CONTOUR_STYLES).index(prediction.contour_style),
            )
        with c2:
            overall_amp = st.slider(
                "Safe Overall Amplitude (0.05 – 0.85)",
                min_value=float(MIN_SAFE_AMPLITUDE),
                max_value=float(MAX_SAFE_AMPLITUDE),
                value=min(0.45, float(prediction.amplitude)),
                step=0.01,
            )
            duration_sec = st.slider(
                "Signal Duration (sec)",
                min_value=0.5,
                max_value=float(MAX_EXPERIMENTAL_DURATION_SEC),
                value=min(3.0, max(1.0, float(prediction.estimated_total_duration_sec))),
                step=0.1,
            )
        harm_weights = list(prediction.harmonic_amplitudes)

    with st.expander("Harmonic Amplitudes (H1–H6), Phases & Envelope Controls"):
        h_cols = st.columns(6)
        custom_harmonics: list[float] = []
        harm_key_prefix = (
            f"{prediction.emotion}_{prediction.prediction_source}_"
            f"{round(prediction.harmonic_brightness, 3)}"
        )
        for idx, col in enumerate(h_cols):
            default_w = harm_weights[idx] if idx < len(harm_weights) else 0.05
            with col:
                custom_harmonics.append(
                    st.slider(
                        f"H{idx + 1}",
                        min_value=0.0,
                        max_value=1.0,
                        value=float(round(default_w, 2)),
                        step=0.01,
                        key=f"harm_h{idx + 1}_{harm_key_prefix}",
                    )
                )

        env_col1, env_col2, env_col3, env_col4 = st.columns(4)
        with env_col1:
            sample_rate = st.selectbox("Sample Rate (Hz)", [16000, 22050, 44100], index=0)
        with env_col2:
            fade_in_ms = st.slider("Fade-In (ms)", 5.0, 150.0, 25.0, 5.0)
        with env_col3:
            fade_out_ms = st.slider("Fade-Out (ms)", 5.0, 200.0, 35.0, 5.0)
        with env_col4:
            phase_mode = st.selectbox("Harmonic Phases", ["Zero Phase (0 rad)", "Alternating (0 / π)"])

        harm_phases = (
            [0.0] * len(custom_harmonics)
            if phase_mode.startswith("Zero")
            else [0.0 if i % 2 == 0 else 3.14159 for i in range(len(custom_harmonics))]
        )

    if st.button("Generate Experimental Excitation Signal", type="primary"):
        if source_mode == "Use Predicted Parameters":
            # Apply any user-tweaked harmonics/fades cleanly
            generated = synthesize_harmonic_excitation(
                f0_hz=base_f0,
                harmonic_amplitudes=custom_harmonics,
                harmonic_phases=harm_phases,
                amplitude=overall_amp,
                duration_sec=duration_sec,
                sample_rate=int(sample_rate),
                fade_in_ms=float(fade_in_ms),
                fade_out_ms=float(fade_out_ms),
                pitch_min_hz=pitch_min,
                pitch_max_hz=pitch_max,
                pitch_variation=pitch_var,
                contour_style=contour_style,
                timing_plan=prediction.timing_plan if use_timing_plan else None,
                source_text=prediction.text,
                emotion=prediction.emotion,
            )
        else:
            generated = synthesize_harmonic_excitation(
                f0_hz=base_f0,
                harmonic_amplitudes=custom_harmonics,
                harmonic_phases=harm_phases,
                amplitude=overall_amp,
                duration_sec=duration_sec,
                sample_rate=int(sample_rate),
                fade_in_ms=float(fade_in_ms),
                fade_out_ms=float(fade_out_ms),
                pitch_min_hz=pitch_min,
                pitch_max_hz=pitch_max,
                pitch_variation=pitch_var,
                contour_style=contour_style,
                timing_plan=None,
                source_text="Manual standalone test",
                emotion=prediction.emotion,
            )
        st.session_state["generated_excitation"] = generated

    generated: GeneratedExcitation | None = st.session_state.get("generated_excitation")
    if generated is None:
        st.info("Click **Generate Experimental Excitation Signal** to synthesize and preview.")
        return

    for w in generated.warnings:
        st.warning(w)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Duration", f"{generated.duration_sec:.2f} s")
    m2.metric("Sample Rate", f"{generated.sample_rate} Hz")
    m3.metric("RMS Level", f"{generated.rms_level:.3f}")
    m4.metric("Safe Peak", f"{generated.peak_level:.3f}")

    st.subheader("Safe External Audio Preview & WAV Export")
    wav_bytes = generated.to_wav_bytes()
    st.audio(wav_bytes, format="audio/wav")

    dl_col, save_col = st.columns(2)
    filename = f"excitation_{generated.emotion.lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
    with dl_col:
        st.download_button(
            "Download Experimental WAV",
            data=wav_bytes,
            file_name=filename,
            mime="audio/wav",
        )
    with save_col:
        if st.button("Save WAV to recordings/"):
            saved_path = generated.save_wav(RECORDINGS_DIR / filename)
            st.success(f"Saved WAV to `{saved_path.relative_to(BASE_DIR)}`.")

    st.subheader("Quick Waveform & Spectrogram Preview")
    fig_wf = plot_waveform(generated)
    st.pyplot(fig_wf, width="stretch")
    plt.close(fig_wf)

    fig_spec = plot_spectrogram(generated)
    st.pyplot(fig_spec, width="stretch")
    plt.close(fig_spec)


def render_visualization() -> None:
    """Render Signal, Timing, Pitch Contour, Waveform & Spectrogram Visualizations."""
    st.title("Signal & Articulation Visualizations")
    st.caption(
        "Inspect input text, phoneme sequence, emotional tone, predicted pitch contour, "
        "amplitude profile, syllable/pause timing, waveform, and spectrogram."
    )

    prediction = _ensure_current_prediction()
    text_res: TextAnalysisResult | None = st.session_state.get("text_analysis")
    generated: GeneratedExcitation | None = st.session_state.get("generated_excitation")

    if generated is None:
        st.info(
            "No excitation signal generated in this session yet. Click below to generate "
            "a preview directly from your current sentence and emotion."
        )
        if st.button("Generate Excitation Preview Now", type="primary"):
            generated = generate_from_prediction(prediction, sample_rate=DEFAULT_SAMPLE_RATE)
            st.session_state["generated_excitation"] = generated
            st.rerun()
        return

    is_manual_gen = generated.source_text == "Manual standalone test"
    active_f0_vals = generated.f0_contour[generated.amplitude_envelope > 1e-4]
    display_f0 = (
        float(np.median(active_f0_vals))
        if is_manual_gen and active_f0_vals.size > 0
        else prediction.f0_hz
    )
    plot_pred_ctx = None if is_manual_gen else prediction

    st.subheader("1. Linguistic & Emotion Context")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Emotion", generated.emotion)
    c2.metric(
        "Words / Syllables",
        "Manual Test"
        if is_manual_gen
        else f"{text_res.word_count if text_res else 0} / {text_res.syllable_count if text_res else 0}",
    )
    c3.metric("Base F0", f"{display_f0:.1f} Hz")
    c4.metric("Est. Duration", f"{generated.duration_sec:.2f} s")

    st.markdown(f"**Input Source:** `{generated.source_text or prediction.text}`")
    if not is_manual_gen and text_res is not None:
        st.markdown("**Phoneme Sequence (IPA):**")
        st.code(text_res.sentence_ipa or "(none)", language=None)

    tab_pitch, tab_timing, tab_wave, tab_spec, tab_harm = st.tabs(
        [
            "Pitch Contour",
            "Amplitude & Timing",
            "Waveform",
            "Spectrogram",
            "Harmonic Spectrum",
        ]
    )

    with tab_pitch:
        fig = plot_pitch_contour(generated, plot_pred_ctx)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with tab_timing:
        fig = plot_amplitude_and_timing(generated, plot_pred_ctx)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with tab_wave:
        fig = plot_waveform(generated)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with tab_spec:
        fig = plot_spectrogram(generated)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with tab_harm:
        fig = plot_harmonic_spectrum(generated.harmonic_amplitudes, display_f0)
        st.pyplot(fig, width="stretch")
        plt.close(fig)


def main() -> None:
    """Entry point for the Streamlit application."""
    st.set_page_config(
        page_title="Emotion-Adaptive Speech Prosthesis",
        page_icon="🎙️",
        layout="wide",
    )

    env_info = check_environment()
    selected = render_sidebar(env_info)

    if selected == "Home":
        render_home(env_info)
    elif selected == "Text Input":
        render_text_input()
    elif selected == "Emotion & Timing Baseline":
        render_emotion_and_baseline()
    elif selected == "Prediction":
        render_prediction()
    elif selected == "Excitation Generator":
        render_excitation_generator()
    elif selected == "Visualization":
        render_visualization()
    elif selected == "Model Training":
        render_model_training()


if __name__ == "__main__":
    main()
