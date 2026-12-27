"""
pipeline/postprocessor.py
Final quality checks and output preparation.

Steps:
  1. Compute Signal-to-Noise Ratio (SNR)
  2. Trim leading/trailing silence
  3. Normalize output loudness
  4. Save to file
"""

import numpy as np
import soundfile as sf
import librosa
from pathlib import Path

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ─────────────────────────────────────────────
#  SNR Calculation
# ─────────────────────────────────────────────

def compute_snr(original: np.ndarray, cleaned: np.ndarray) -> float:
    """
    Estimate SNR by comparing the original and cleaned signals.
    SNR = 10 * log10 (signal_power / noise_power)
    where noise ≈ original - cleaned after gain alignment.

    Returns SNR in dB.
    """
    n = min(len(original), len(cleaned))
    if n == 0:
        return float("inf")

    orig = original[:n].astype(np.float64)
    cln = cleaned[:n].astype(np.float64)

    # Match the cleaned gain to the original so the difference reflects
    # filtering, not normalization or loudness changes.
    denom = np.dot(cln, cln)
    if denom < 1e-12:
        return float("inf")
    gain = np.dot(orig, cln) / denom
    cln = cln * gain

    signal_power = np.mean(cln ** 2)
    noise_power = np.mean((orig - cln) ** 2)

    if signal_power < 1e-12:
        return float("inf")
    if noise_power < 1e-10:
        return float("inf")

    snr_db = 10 * np.log10(signal_power / noise_power)
    return float(snr_db)


# ─────────────────────────────────────────────
#  Silence trimming
# ─────────────────────────────────────────────

def trim_silence(
    audio: np.ndarray,
    top_db: float = 30.0,
) -> np.ndarray:
    """
    Remove leading and trailing silence below `top_db` dB.
    """
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed.astype(np.float32)


# ─────────────────────────────────────────────
#  Normalization
# ─────────────────────────────────────────────

def normalize_loudness(audio: np.ndarray, target_peak: float = 0.9) -> np.ndarray:
    """
    Peak-normalize to `target_peak` (0.0–1.0).
    Leaves silent audio untouched.
    """
    peak = np.max(np.abs(audio))
    if peak < 1e-9:
        return audio
    return (audio / peak * target_peak).astype(np.float32)


# ─────────────────────────────────────────────
#  Save audio
# ─────────────────────────────────────────────

def save_audio(
    audio: np.ndarray,
    filename: str,
    sample_rate: int = None,
    output_dir: str = None,
) -> str:
    """
    Save audio to a WAV or FLAC file.

    Args:
        audio       : float32 array
        filename    : output filename (e.g. "cleaned_voice.wav")
        sample_rate : Hz
        output_dir  : directory to save in (default: config.OUTPUT_DIR)

    Returns:
        Absolute path to the saved file.
    """
    sample_rate = sample_rate or config.SAMPLE_RATE
    output_dir  = Path(output_dir or config.OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_path = output_dir / filename
    sf.write(str(out_path), audio, sample_rate, subtype="PCM_16")
    print(f"[Output] Saved: {out_path.resolve()}")
    return str(out_path.resolve())


# ─────────────────────────────────────────────
#  Full post-processing chain
# ─────────────────────────────────────────────

class Postprocessor:
    """
    Validates quality and prepares the final clean audio for output.
    """

    def __init__(self):
        self.sample_rate    = config.SAMPLE_RATE
        self.snr_threshold  = config.SNR_THRESHOLD_DB
        self.do_normalize   = config.APPLY_NORMALIZATION

    def process(
        self,
        original: np.ndarray,
        cleaned: np.ndarray,
        output_filename: str = "cleaned_voice.wav",
    ) -> dict:
        """
        Args:
            original         : raw input audio (pre-filtering)
            cleaned          : noise-filtered and enhanced audio
            output_filename  : filename for the saved output

        Returns:
            dict with keys:
              'audio'      : final processed audio array (original if SNR check fails)
              'snr_db'     : measured SNR in dB
              'snr_ok'     : bool — meets threshold
              'output_path': path to saved file
        """
        # 1. SNR check and threshold enforcement
        snr_db = compute_snr(original, cleaned)
        snr_ok = snr_db >= self.snr_threshold or snr_db == float("inf")
        print(f"[Post] SNR: {snr_db:.1f} dB  "
              f"({'✓ OK' if snr_ok else '✗ Below threshold'})")

        if snr_ok:
            selected = cleaned
        else:
            print("[Post] Cleaned audio failed SNR threshold. Using original audio.")
            selected = original

        # 2. Trim silence
        audio = trim_silence(selected)

        # 3. Normalize
        if self.do_normalize:
            audio = normalize_loudness(audio)

        # 4. Save
        output_path = save_audio(audio, output_filename)

        return {
            "audio":       audio,
            "snr_db":      snr_db,
            "snr_ok":      snr_ok,
            "output_path": output_path,
        }