"""Module 1: Text and Phoneme Processing.

Converts typed communication text into words, estimated syllables, preserved
punctuation, and eSpeak NG IPA phonemes, distinguishing vowels from consonant
articulatory classes (plosives, fricatives, affricates, nasals, approximants)
for the Emotion-Adaptive Personalized Speech Prosthesis.
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

# IPA inventory sets (base symbols after stripping stress/length diacritics)
VOWEL_SYMBOLS: frozenset[str] = frozenset(
    {
        # Monophthongs & rhotic vowels
        "i", "ɪ", "e", "ɛ", "æ", "a", "ɑ", "ɒ", "ɔ", "o", "ʊ", "u",
        "ʌ", "ə", "ɜ", "ɚ", "ɝ", "ɐ", "ʉ", "y", "ø", "œ", "ɨ", "ɯ",
        # Common eSpeak English diphthongs and r-colored nuclei
        "eɪ", "aɪ", "ɔɪ", "aʊ", "oʊ", "əʊ", "ɪə", "ɛə", "ʊə",
        "ɑːɹ", "ɔːɹ", "ɛɹ", "ɪɹ", "ʊɹ", "ɑɹ", "ɔɹ", "ɜːɹ", "ɜɹ",
        "iː", "uː", "ɑː", "ɔː", "ɜː",
    }
)

PLOSIVE_SYMBOLS: frozenset[str] = frozenset({"p", "b", "t", "d", "k", "g", "ɡ", "ʔ", "ɾ"})
FRICATIVE_SYMBOLS: frozenset[str] = frozenset(
    {"f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h", "ɦ", "x", "ç"}
)
AFFRICATE_SYMBOLS: frozenset[str] = frozenset({"tʃ", "dʒ", "ts", "dz"})
NASAL_SYMBOLS: frozenset[str] = frozenset({"m", "n", "ŋ", "ɲ", "ɱ"})
APPROXIMANT_SYMBOLS: frozenset[str] = frozenset({"l", "ɫ", "r", "ɹ", "j", "w", "ʍ", "ʋ"})

ARTICULATORY_MECHANISMS: dict[str, str] = {
    "vowel": "Oral-cavity resonance shaping (formant modulation via tongue & jaw)",
    "plosive": "Articulatory closure and burst release (lips or tongue stop)",
    "fricative": "Turbulent airflow through a narrow oral constriction",
    "affricate": "Articulatory stop closure followed by fricative release",
    "nasal": "Nasal cavity resonance with velopharyngeal airflow",
    "approximant": "Smooth tongue/lip constriction without turbulent airflow",
    "other": "Unclassified phonetic segment (requires manual inspection)",
}

RELATIVE_DURATION_WEIGHTS: dict[str, float] = {
    "vowel": 1.30,
    "fricative": 1.00,
    "affricate": 1.05,
    "nasal": 0.95,
    "approximant": 0.90,
    "plosive": 0.75,
    "other": 0.90,
}

STRESS_AND_LENGTH_CHARS = "ˈˌːˑ"
PUNCTUATION_CHARS = set(".,!?;:\"'()[]{}-–—…")
TRACKED_PUNCTUATION = (".", ",", "?", "!", ";", ":")

_DEFAULT_WIN_ESPEAK_DLLS = (
    Path(r"C:\Program Files\eSpeak NG\libespeak-ng.dll"),
    Path(r"C:\Program Files (x86)\eSpeak NG\libespeak-ng.dll"),
)


@dataclass
class PhonemeInfo:
    """Represents a single IPA phoneme and its articulatory classification."""

    symbol: str
    base_symbol: str
    category: str
    is_vowel: bool
    is_consonant: bool
    stressed: bool
    articulatory_mechanism: str
    relative_duration_weight: float


@dataclass
class WordAnalysis:
    """Phonetic and syllable breakdown for a single word token."""

    original: str
    clean_word: str
    leading_punctuation: str
    trailing_punctuation: str
    syllable_count: int
    syllables: list[str]
    phonemes: list[PhonemeInfo]
    ipa_string: str
    category_counts: dict[str, int]
    unsupported: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class TextAnalysisResult:
    """Complete Phase 2 linguistic and phonetic analysis for an utterance."""

    original_text: str
    cleaned_text: str
    language: str
    backend_used: str
    words: list[WordAnalysis]
    preserved_punctuation: list[str]
    sentence_ipa: str
    phoneme_sequence: list[PhonemeInfo]
    word_count: int
    syllable_count: int
    phoneme_count: int
    vowel_count: int
    consonant_count: int
    category_counts: dict[str, int]
    punctuation_counts: dict[str, int]
    warnings: list[str] = field(default_factory=list)
    is_valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize analysis result into plain Python structures."""
        return asdict(self)


def _ensure_espeak_library() -> str | None:
    """Ensure PHONEMIZER_ESPEAK_LIBRARY is configured if installed in standard Windows paths."""
    existing = os.environ.get("PHONEMIZER_ESPEAK_LIBRARY")
    if existing and Path(existing).exists():
        return existing

    for dll_path in _DEFAULT_WIN_ESPEAK_DLLS:
        if dll_path.exists():
            os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = str(dll_path)
            return str(dll_path)
    return None


@lru_cache(maxsize=4)
def _get_espeak_backend(language: str = "en-us") -> Any:
    """Create and cache a phonemizer EspeakBackend instance."""
    _ensure_espeak_library()
    from phonemizer.backend import EspeakBackend

    if not EspeakBackend.is_available():
        raise RuntimeError(
            "eSpeak NG backend is not available. Ensure eSpeak NG is installed "
            "and libespeak-ng.dll / espeak-ng is discoverable."
        )
    return EspeakBackend(
        language=language,
        preserve_punctuation=True,
        with_stress=True,
        language_switch="remove-flags",
    )


def _strip_ipa_markers(symbol: str) -> tuple[str, bool]:
    """Remove stress and length markers from an IPA token and detect stress."""
    stressed = "ˈ" in symbol or "ˌ" in symbol
    cleaned = "".join(ch for ch in symbol if ch not in STRESS_AND_LENGTH_CHARS)
    # Remove stray punctuation attached to eSpeak tokens
    cleaned = cleaned.strip(".,!?;:\"'()[]{}-–—…")
    return cleaned, stressed


def classify_ipa_phoneme(symbol: str) -> PhonemeInfo:
    """Classify an IPA phoneme symbol into vowel or consonant articulatory class."""
    base_raw, stressed = _strip_ipa_markers(symbol)
    # Also inspect a version without trailing rhotic/tie markers for matching
    base = base_raw.replace("ː", "").replace("͡", "")

    if base in VOWEL_SYMBOLS or base_raw in VOWEL_SYMBOLS:
        category = "vowel"
    elif base in AFFRICATE_SYMBOLS:
        category = "affricate"
    elif base in PLOSIVE_SYMBOLS:
        category = "plosive"
    elif base in FRICATIVE_SYMBOLS:
        category = "fricative"
    elif base in NASAL_SYMBOLS:
        category = "nasal"
    elif base in APPROXIMANT_SYMBOLS:
        category = "approximant"
    elif any(ch in VOWEL_SYMBOLS for ch in base):
        # Handles composite vowel nuclei like rhotic/long combinations emitted by eSpeak
        category = "vowel"
    else:
        category = "other"

    is_vowel = category == "vowel"
    is_consonant = category in {"plosive", "fricative", "affricate", "nasal", "approximant"}

    return PhonemeInfo(
        symbol=symbol,
        base_symbol=base or symbol,
        category=category,
        is_vowel=is_vowel,
        is_consonant=is_consonant,
        stressed=stressed,
        articulatory_mechanism=ARTICULATORY_MECHANISMS[category],
        relative_duration_weight=RELATIVE_DURATION_WEIGHTS[category],
    )


def _split_token_punctuation(token: str) -> tuple[str, str, str]:
    """Separate leading and trailing punctuation from a whitespace-delimited token."""
    start = 0
    end = len(token)

    while start < end and (token[start] in PUNCTUATION_CHARS or unicodedata.category(token[start]).startswith("P")):
        start += 1
    while end > start and (token[end - 1] in PUNCTUATION_CHARS or unicodedata.category(token[end - 1]).startswith("P")):
        end -= 1

    leading = token[:start]
    core = token[start:end]
    trailing = token[end:]
    return leading, core, trailing


def _estimate_orthographic_syllable_count(word: str) -> int:
    """Estimate syllable count from spelling when IPA vowel count is unavailable."""
    alpha = re.sub(r"[^a-zA-Z]", "", word).lower()
    if not alpha:
        return 0
    if len(alpha) <= 3:
        return 1

    vowel_groups = re.findall(r"[aeiouy]+", alpha)
    count = len(vowel_groups)

    if alpha.endswith("e") and not alpha.endswith(("le", "ye", "ee")) and count > 1:
        count -= 1
    if alpha.endswith("es") and len(alpha) > 3 and not alpha.endswith(("ses", "zes", "xes", "ches", "shes")) and count > 1:
        count -= 1

    return max(1, count)


def _split_orthographic_syllables(word: str, target_count: int) -> list[str]:
    """Create readable orthographic syllable chunks aligned to target_count."""
    if not word:
        return []
    if target_count <= 1 or len(word) <= 2:
        return [word]

    # Split primarily after vowel clusters followed by consonants
    parts = re.findall(r"[^aeiouyAEIOUY]*[aeiouyAEIOUY]+[^aeiouyAEIOUY]*(?=[aeiouyAEIOUY]|$)", word)
    if not parts:
        parts = [word]

    # Merge or split gently to match target_count without breaking characters
    while len(parts) > target_count and len(parts) > 1:
        # Merge shortest adjacent pair
        idx = min(range(len(parts) - 1), key=lambda i: len(parts[i]) + len(parts[i + 1]))
        parts[idx : idx + 2] = [parts[idx] + parts[idx + 1]]

    while len(parts) < target_count:
        longest_idx = max(range(len(parts)), key=lambda i: len(parts[i]))
        chunk = parts[longest_idx]
        if len(chunk) < 2:
            break
        mid = len(chunk) // 2
        parts[longest_idx : longest_idx + 1] = [chunk[:mid], chunk[mid:]]

    return parts


def _fallback_phonemes_for_word(word: str) -> list[PhonemeInfo]:
    """Heuristic grapheme-to-class fallback when eSpeak NG cannot run."""
    alpha = re.sub(r"[^a-zA-Z]", "", word).lower()
    mapping = {
        "a": "æ", "e": "ɛ", "i": "ɪ", "o": "ɑ", "u": "ʌ", "y": "j",
        "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "c": "k", "g": "g",
        "f": "f", "v": "v", "s": "s", "z": "z", "h": "h",
        "m": "m", "n": "n", "l": "l", "r": "ɹ", "w": "w", "j": "dʒ", "q": "k", "x": "k",
    }
    return [classify_ipa_phoneme(mapping[ch]) for ch in alpha if ch in mapping]


def _empty_category_counts() -> dict[str, int]:
    return {
        "vowel": 0,
        "plosive": 0,
        "fricative": 0,
        "affricate": 0,
        "nasal": 0,
        "approximant": 0,
        "other": 0,
    }


def _parse_ipa_tokens(ipa_chunk: str) -> list[PhonemeInfo]:
    """Parse a space-delimited eSpeak IPA chunk into PhonemeInfo objects."""
    tokens = []
    for raw_tok in ipa_chunk.split():
        cleaned = raw_tok.strip(".,!?;:\"'()[]{}-–—…|")
        if not cleaned:
            continue
        tokens.append(classify_ipa_phoneme(cleaned))
    return tokens


def process_text(text: str, language: str = "en-us") -> TextAnalysisResult:
    """Process user text into words, syllables, phonemes, and articulatory classes.

    Args:
        text: Raw sentence or phrase entered by the user.
        language: eSpeak NG language code (default: ``'en-us'``).

    Returns:
        TextAnalysisResult containing word-level and sentence-level analyses,
        preserved punctuation, phoneme categories, and any non-fatal warnings.
    """
    original_text = text if isinstance(text, str) else str(text or "")
    cleaned_text = " ".join(original_text.strip().split())

    punctuation_counts = {p: original_text.count(p) for p in TRACKED_PUNCTUATION}
    preserved_punctuation = [ch for ch in original_text if ch in PUNCTUATION_CHARS]

    if not cleaned_text:
        return TextAnalysisResult(
            original_text=original_text,
            cleaned_text="",
            language=language,
            backend_used="none",
            words=[],
            preserved_punctuation=[],
            sentence_ipa="",
            phoneme_sequence=[],
            word_count=0,
            syllable_count=0,
            phoneme_count=0,
            vowel_count=0,
            consonant_count=0,
            category_counts=_empty_category_counts(),
            punctuation_counts=punctuation_counts,
            warnings=["Input text is empty. Enter a sentence to analyze."],
            is_valid=False,
        )

    warnings: list[str] = []
    raw_tokens = cleaned_text.split()
    parsed_tokens = [_split_token_punctuation(tok) for tok in raw_tokens]
    word_cores = [core for _, core, _ in parsed_tokens if core]

    if not word_cores:
        warnings.append("No pronounceable words detected; only punctuation was entered.")
        return TextAnalysisResult(
            original_text=original_text,
            cleaned_text=cleaned_text,
            language=language,
            backend_used="none",
            words=[],
            preserved_punctuation=preserved_punctuation,
            sentence_ipa=cleaned_text,
            phoneme_sequence=[],
            word_count=0,
            syllable_count=0,
            phoneme_count=0,
            vowel_count=0,
            consonant_count=0,
            category_counts=_empty_category_counts(),
            punctuation_counts=punctuation_counts,
            warnings=warnings,
            is_valid=True,
        )

    backend_used = "espeak"
    sentence_ipa = ""
    word_ipa_map: list[str] = []

    try:
        from phonemizer.separator import Separator

        backend = _get_espeak_backend(language=language)
        sep = Separator(phone=" ", word=" | ")
        # Batch phonemize sentence + individual word cores in one backend call
        inputs = [cleaned_text, *word_cores]
        outputs = backend.phonemize(inputs, separator=sep, strip=True)
        sentence_ipa = outputs[0] if outputs else ""
        word_ipa_map = outputs[1:] if len(outputs) > 1 else [""] * len(word_cores)
    except Exception as exc:
        backend_used = "fallback_orthographic"
        warnings.append(
            f"eSpeak NG phonemization unavailable ({exc}). Using heuristic orthographic fallback."
        )
        word_ipa_map = [""] * len(word_cores)

    word_analyses: list[WordAnalysis] = []
    total_categories = _empty_category_counts()
    all_phonemes: list[PhonemeInfo] = []
    core_idx = 0

    for raw_tok, (leading, core, trailing) in zip(raw_tokens, parsed_tokens):
        if not core:
            continue

        notes: list[str] = []
        unsupported = False

        if backend_used == "espeak":
            ipa_chunk = word_ipa_map[core_idx] if core_idx < len(word_ipa_map) else ""
            # Replace internal word-separator bars if eSpeak split a compound token (e.g., "C++")
            normalized_ipa = ipa_chunk.replace(" | ", " ").strip()
            phonemes = _parse_ipa_tokens(normalized_ipa)
            if not phonemes:
                unsupported = True
                notes.append("No phonemes produced by eSpeak NG for this token.")
                warnings.append(f"Unsupported or silent token skipped/approximated: '{core}'.")
                phonemes = _fallback_phonemes_for_word(core)
                normalized_ipa = " ".join(p.symbol for p in phonemes)
        else:
            unsupported = True
            phonemes = _fallback_phonemes_for_word(core)
            normalized_ipa = " ".join(p.symbol for p in phonemes)
            notes.append("Estimated via orthographic fallback.")

        core_idx += 1

        word_cats = _empty_category_counts()
        for ph in phonemes:
            word_cats[ph.category] += 1
            total_categories[ph.category] += 1
            all_phonemes.append(ph)

        vowel_nuclei = word_cats["vowel"]
        if vowel_nuclei > 0:
            syl_count = vowel_nuclei
        elif any(ch.isalpha() for ch in core):
            syl_count = _estimate_orthographic_syllable_count(core)
            notes.append("Syllable count estimated orthographically.")
        else:
            syl_count = 0

        syllables = _split_orthographic_syllables(core, syl_count) if syl_count > 0 else [core]

        word_analyses.append(
            WordAnalysis(
                original=raw_tok,
                clean_word=core,
                leading_punctuation=leading,
                trailing_punctuation=trailing,
                syllable_count=syl_count,
                syllables=syllables,
                phonemes=phonemes,
                ipa_string=normalized_ipa,
                category_counts=word_cats,
                unsupported=unsupported,
                notes=notes,
            )
        )

    if backend_used == "fallback_orthographic":
        sentence_ipa = " | ".join(w.ipa_string for w in word_analyses if w.ipa_string)

    vowel_count = total_categories["vowel"]
    consonant_count = sum(
        total_categories[k]
        for k in ("plosive", "fricative", "affricate", "nasal", "approximant")
    )

    return TextAnalysisResult(
        original_text=original_text,
        cleaned_text=cleaned_text,
        language=language,
        backend_used=backend_used,
        words=word_analyses,
        preserved_punctuation=preserved_punctuation,
        sentence_ipa=sentence_ipa,
        phoneme_sequence=all_phonemes,
        word_count=len(word_analyses),
        syllable_count=sum(w.syllable_count for w in word_analyses),
        phoneme_count=len(all_phonemes),
        vowel_count=vowel_count,
        consonant_count=consonant_count,
        category_counts=total_categories,
        punctuation_counts=punctuation_counts,
        warnings=warnings,
        is_valid=True,
    )
