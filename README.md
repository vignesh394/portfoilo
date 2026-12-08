# Emotion-Adaptive Speech Prosthesis (Software Prototype)

An experimental final-year Electronics and Communication Engineering (ECE) research prototype for **individuals who have lost their voice box (larynx)** while retaining functional oral articulators (tongue, lips, jaw, and oral cavity).

## Project Abstract & Core Concept

Unlike a conventional text-to-speech (TTS) system that synthesizes an artificial spoken voice directly, this prototype explores generating an **externally supplied, continuous, buzz-like harmonic acoustic excitation signal** whose pitch ($F_0$ and contour), amplitude, harmonic composition, and timing are adapted to:
- The linguistic structure of the typed sentence (words, syllables, vowels vs. consonant classes, and punctuation)
- The selected emotional tone (**Neutral**, **Happy**, **Sad**, **Angry**)
- A configurable **average timing baseline** for testing (e.g., ~105 WPM, ~570 ms average word duration, 150 ms short pause, 400 ms long pause), adjustable with simple manual sliders/inputs

> **No Personal Calibration in Current Scope:** Per-user calibration screens, user profile persistence, and calibration CSV workflows are intentionally omitted in this testing prototype in favor of a configurable average timing baseline.

In a future hardware stage, these excitation parameters may be transmitted to an embedded controller (such as an ESP32) driving a small intraoral acoustic interface so the user can shape the sound into recognizable words using their tongue, lips, jaw, and oral cavity.

### Clear Separation of Responsibilities
1. **What the Software Generates:** Phonetic/articulatory timing analysis, emotion-modulated excitation parameters ($F_0$, pitch contour, amplitude, harmonic profile, syllable/word/pause durations, speaking rate), a continuous buzz-like harmonic waveform for low-volume external preview, visualizations, and WAV export.
2. **What the User Produces:** Oral cavity resonance shaping and articulatory constrictions/closures (tongue, lips, jaw) to modulate the excitation sound.
3. **What Requires Future Experimental Validation:** Physical oral-cavity acoustic coupling, consonant intelligibility (plosives, fricatives, nasals, approximants), and ESP32/transducer hardware integration.

> **Safety & Research Notice:** Audio previews and WAV exports are strictly for **safe, low-volume external speaker/headphone testing and acoustic analysis**. **Never** place ordinary speakers or headphones inside the mouth. ESP32 firmware/serial communication, microphone capture, and physical speaker control are out of scope in this software-only prototype.

## Project Structure

```text
speech_prosthesis/
├── app.py                      # Streamlit dashboard UI (7 sections)
├── modules/
│   ├── __init__.py
│   ├── text_processor.py       # Words, syllables, eSpeak NG phonemes, vowel/consonant classes
│   ├── emotion_engine.py       # Configurable rule-based emotion & average timing baseline
│   ├── feature_extractor.py    # Numerical acoustic & linguistic feature extraction
│   ├── ml_model.py             # Scikit-learn regression (real target data only) + baseline
│   ├── excitation_generator.py # Continuous buzz-like harmonic excitation & WAV export
│   └── visualization.py        # Waveforms, spectrograms, pitch contours & timing plots
├── dataset/                    # Reserved for future real collected target datasets
├── models/                     # Saved trained ML models (joblib)
├── recordings/                 # Exported experimental excitation WAV files
├── requirements.txt
└── README.md
```

## Prerequisites & Setup

- **Python 3.11 (64-bit)**
- **eSpeak NG (64-bit)** — required by `phonemizer` (`espeak` backend). On Windows, install `espeak-ng` (`C:\Program Files\eSpeak NG\libespeak-ng.dll`); if missing, `text_processor.py` falls back gracefully to an orthographic estimator with a warning.

Run the Streamlit dashboard inside the virtual environment:

```powershell
cd "c:\Users\Vignesh S\Downloads\final yr project\speech_prosthesis"
.\.venv\Scripts\streamlit.exe run app.py
```

## Phased Development Roadmap

- **Phase 1:** Project setup, dependencies, and Streamlit dashboard shell *(Completed)*
- **Phase 2:** Text & phoneme processing (`phonemizer` + eSpeak NG) *(Completed)*
- **Phase 3:** Emotion engine & configurable average timing baseline *(Completed)*
- **Phase 4:** Feature extraction *(Completed)*
- **Phase 5:** Rule-based baseline & Scikit-learn ML pipeline (real target data only) *(Completed)*
- **Phase 6:** Harmonic excitation generator & safe WAV/audio preview *(Completed)*
- **Phase 7:** Visualizations, tests & documentation *(Completed)*
