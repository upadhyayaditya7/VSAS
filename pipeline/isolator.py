"""
pipeline/isolator.py
Speaker voice isolation stage.

After noise suppression, this stage ensures only the target speaker's
voice remains by combining:
  1. Spectral gating — zero out frequency bins below an energy threshold
  2. Band-pass filtering — keep only the human voice frequency range
  3. Soft mask application — smooth energy-based mask over the STFT

This is a single-speaker isolation approach.
For multi-speaker separation, a source-separation model
(e.g. Conv-TasNet, SepFormer) would slot in here as a future upgrade.
"""

import numpy as np
from scipy.signal import butter, sosfilt
import librosa

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from pipeline.preprocessor import compute_stft, compute_istft


# Human voice frequency range
VOICE_LOW_HZ  = 80    # Hz — lowest fundamental
VOICE_HIGH_HZ = 3400  # Hz — upper formant / intelligibility limit


class SpeakerIsolator:
    """
    Isolates the dominant speaker's voice using spectral masking
    and band-pass filtering.
    """

    def __init__(self, sample_rate: int = None):
        self.sample_rate = sample_rate or config.SAMPLE_RATE
        self._build_bandpass()

    # ─── Band-pass filter ───────────────────────────────────────────────

    def _build_bandpass(self):
        """Pre-compute a Butterworth band-pass filter for the voice range."""
        nyq = self.sample_rate / 2.0
        low  = VOICE_LOW_HZ  / nyq
        high = VOICE_HIGH_HZ / nyq
        # Clamp to valid range (must be < 1.0)
        high = min(high, 0.99)
        self._sos = butter(5, [low, high], btype="band", output="sos")

    def _apply_bandpass(self, audio: np.ndarray) -> np.ndarray:
        return sosfilt(self._sos, audio).astype(np.float32)

    # ─── Spectral soft mask ─────────────────────────────────────────────

    def _compute_soft_mask(
        self,
        magnitude: np.ndarray,
        sensitivity: float = 1.5,
    ) -> np.ndarray:
        """
        Compute a [0, 1] soft mask based on per-bin energy relative to
        the estimated background energy.

        Args:
            magnitude   : |STFT|, shape (freq_bins, frames)
            sensitivity : higher = more aggressive gating

        Returns:
            mask : float32 array, same shape as magnitude
        """
        # Estimate noise floor per frequency bin (10th percentile)
        noise_floor = np.percentile(magnitude, 10, axis=1, keepdims=True)
        # SNR per bin
        snr = magnitude / (noise_floor + 1e-8)
        # Sigmoid-like soft gate
        mask = 1.0 / (1.0 + np.exp(-sensitivity * (snr - 1.0)))
        return mask.astype(np.float32)

    # ─── Main isolation pipeline ────────────────────────────────────────

    def isolate(self, audio: np.ndarray) -> np.ndarray:
        """
        Apply speaker isolation to a denoised audio buffer.

        Args:
            audio : float32 denoised audio, shape (num_samples,)

        Returns:
            isolated : float32 audio with non-speech energy suppressed
        """
        original_len = len(audio)

        # 1. STFT
        stft = compute_stft(audio)
        magnitude = np.abs(stft)
        phase     = np.angle(stft)

        # 2. Soft spectral mask
        mask = self._compute_soft_mask(magnitude)

        # 3. Apply mask to magnitude
        masked_magnitude = magnitude * mask

        # 4. Reconstruct complex STFT with original phase
        stft_masked = masked_magnitude * np.exp(1j * phase)

        # 5. iSTFT → time domain
        audio_masked = compute_istft(stft_masked, length=original_len)

        # 6. Band-pass to keep only voice frequencies
        audio_bandpass = self._apply_bandpass(audio_masked)

        print(f"[Isolator] Spectral mask applied. "
              f"Mean mask value: {mask.mean():.3f}")

        return audio_bandpass

    def isolate_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """
        Real-time isolation for a single audio chunk.
        Lighter version: band-pass only (no full STFT for short chunks).
        """
        return self._apply_bandpass(chunk)