"""
utils/audio_utils.py
Shared utility functions used across the pipeline.
"""

import numpy as np
import soundfile as sf


def load_wav(path: str):
    """Load a WAV file as float32, returns (audio, sample_rate)."""
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)  # downmix to mono
    return audio, sr


def audio_duration(audio: np.ndarray, sample_rate: int) -> float:
    """Return duration in seconds."""
    return len(audio) / sample_rate


def rms(audio: np.ndarray) -> float:
    """Root-mean-square energy of the signal."""
    return float(np.sqrt(np.mean(audio ** 2)))


def db_to_linear(db: float) -> float:
    return 10 ** (db / 20.0)


def linear_to_db(amplitude: float) -> float:
    if amplitude < 1e-10:
        return -100.0
    return 20 * np.log10(amplitude)


def pad_or_trim(audio: np.ndarray, target_len: int) -> np.ndarray:
    """Pad with zeros or trim to exactly target_len samples."""
    if len(audio) < target_len:
        return np.pad(audio, (0, target_len - len(audio)))
    return audio[:target_len]