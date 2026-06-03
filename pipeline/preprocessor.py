"""
pipeline/preprocessor.py
Converts raw audio into the frequency domain representation
needed by the noise filtering stage.

Steps:
  1. Normalize amplitude
  2. Apply high-pass filter (remove low-freq rumble)
  3. Frame the signal
  4. Apply Hann window per frame
  5. Compute Short-Time Fourier Transform (STFT)
"""

import numpy as np
from scipy.signal import butter, sosfilt
import librosa

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ─────────────────────────────────────────────
#  Normalization
# ─────────────────────────────────────────────

def normalize(audio: np.ndarray) -> np.ndarray:
    """
    Peak-normalize audio to [-1, 1].
    Avoids division by zero for silent signals.
    """
    peak = np.max(np.abs(audio))
    if peak < 1e-9:
        return audio
    return audio / peak


# ─────────────────────────────────────────────
#  High-pass filter
# ─────────────────────────────────────────────

def highpass_filter(
    audio: np.ndarray,
    cutoff_hz: float = None,
    sample_rate: int = None,
    order: int = 5,
) -> np.ndarray:
    """
    Remove low-frequency content (hum, handling noise, wind rumble).

    Args:
        audio      : input signal, float32
        cutoff_hz  : filter cutoff in Hz (default: config.HIGHPASS_CUTOFF_HZ)
        sample_rate: Hz (default: config.SAMPLE_RATE)
        order      : Butterworth filter order

    Returns:
        Filtered audio, same shape as input.
    """
    cutoff_hz  = cutoff_hz  or config.HIGHPASS_CUTOFF_HZ
    sample_rate = sample_rate or config.SAMPLE_RATE

    nyq = sample_rate / 2.0
    sos = butter(order, cutoff_hz / nyq, btype="high", output="sos")
    return sosfilt(sos, audio).astype(np.float32)


# ─────────────────────────────────────────────
#  Framing
# ─────────────────────────────────────────────

def frame_signal(
    audio: np.ndarray,
    frame_size: int = None,
    hop_length: int = None,
) -> np.ndarray:
    """
    Split a 1-D audio signal into overlapping frames.

    Args:
        audio      : 1-D float32 array
        frame_size : samples per frame
        hop_length : step between frames (default: frame_size // 2)

    Returns:
        frames : 2-D array of shape (num_frames, frame_size)
    """
    frame_size = frame_size or config.FRAME_SIZE
    hop_length = hop_length or config.HOP_LENGTH

    # Pad so last frame is complete
    pad_length = frame_size - (len(audio) % frame_size or frame_size)
    audio_padded = np.pad(audio, (0, pad_length), mode="reflect")

    num_frames = 1 + (len(audio_padded) - frame_size) // hop_length
    frames = np.stack([
        audio_padded[i * hop_length : i * hop_length + frame_size]
        for i in range(num_frames)
    ])
    return frames  # (num_frames, frame_size)


# ─────────────────────────────────────────────
#  Windowing
# ─────────────────────────────────────────────

def apply_window(frames: np.ndarray) -> np.ndarray:
    """
    Multiply each frame by a Hann window to reduce spectral leakage.

    Args:
        frames : 2-D array (num_frames, frame_size)

    Returns:
        windowed frames, same shape
    """
    window = np.hanning(frames.shape[1]).astype(np.float32)
    return frames * window


# ─────────────────────────────────────────────
#  STFT
# ─────────────────────────────────────────────

def compute_stft(
    audio: np.ndarray,
    n_fft: int = None,
    hop_length: int = None,
) -> np.ndarray:
    """
    Compute the Short-Time Fourier Transform.

    Returns:
        stft_matrix : complex128 array of shape (1 + n_fft//2, num_frames)
                      Each column is the frequency spectrum of one frame.
    """
    n_fft    = n_fft    or config.N_FFT
    hop_length = hop_length or config.HOP_LENGTH

    return librosa.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
        window="hann",
    )


def compute_istft(
    stft_matrix: np.ndarray,
    hop_length: int = None,
    length: int = None,
) -> np.ndarray:
    """
    Inverse STFT — reconstruct time-domain audio from STFT matrix.

    Args:
        stft_matrix : complex array (freq_bins, num_frames)
        hop_length  : must match the hop used in compute_stft
        length      : target output length (trims/pads as needed)

    Returns:
        audio : 1-D float32 array
    """
    hop_length = hop_length or config.HOP_LENGTH
    return librosa.istft(
        stft_matrix,
        hop_length=hop_length,
        window="hann",
        length=length,
    ).astype(np.float32)


# ─────────────────────────────────────────────
#  Full pre-processing pipeline
# ─────────────────────────────────────────────

class Preprocessor:
    """
    Runs the full pre-processing chain on a raw audio buffer.

    Returns both the time-domain (for VAD) and frequency-domain
    (for noise filtering) representations.
    """

    def __init__(self):
        self.sample_rate = config.SAMPLE_RATE
        self.apply_highpass = config.APPLY_HIGHPASS

    def process(self, audio: np.ndarray) -> dict:
        """
        Args:
            audio : raw float32 audio, shape (num_samples,)

        Returns:
            dict with keys:
              'audio_norm'   : normalized time-domain signal
              'audio_clean'  : after high-pass filter
              'stft'         : complex STFT matrix
              'magnitude'    : |STFT|
              'phase'        : angle(STFT)
              'original_len' : samples in the input (for reconstruction)
        """
        original_len = len(audio)

        # 1. Normalize
        audio_norm = normalize(audio)

        # 2. High-pass filter
        audio_hp = highpass_filter(audio_norm) if self.apply_highpass else audio_norm

        # 3. STFT
        stft = compute_stft(audio_hp)
        magnitude = np.abs(stft)
        phase = np.angle(stft)

        return {
            "audio_norm":   audio_norm,
            "audio_clean":  audio_hp,
            "stft":         stft,
            "magnitude":    magnitude,
            "phase":        phase,
            "original_len": original_len,
        }