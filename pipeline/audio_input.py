#audio_input.py
"""
pipeline/audio_input.py
Handles two input sources:
  - Audio files (.wav / .mp3 / .flac via librosa)
  - Microphone (real-time via sounddevice)
"""

import numpy as np
import sounddevice as sd
import librosa
import soundfile as sf
from pathlib import Path
from typing import Generator, Tuple

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ─────────────────────────────────────────────
#  File Input
# ─────────────────────────────────────────────

def load_audio_file(file_path: str) -> Tuple[np.ndarray, int]:
    """
    Load any audio file and resample to the configured sample rate.

    Returns:
        audio   : float32 numpy array, shape (num_samples,), range [-1, 1]
        sr      : actual sample rate after resampling
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    print(f"[Input] Loading file: {path.name}")

    # librosa handles .wav, .mp3, .flac, .ogg, .m4a, etc.
    audio, sr = librosa.load(
        file_path,
        sr=config.SAMPLE_RATE,   # resample to target rate
        mono=True,                # downmix to mono
        dtype=np.float32,
    )

    duration = len(audio) / sr
    print(f"[Input] Duration: {duration:.2f}s | Sample rate: {sr} Hz | Samples: {len(audio)}")
    return audio, sr


def stream_audio_file(file_path: str, chunk_size: int = None) -> Generator[np.ndarray, None, None]:
    """
    Yield fixed-size chunks from a file (simulates a real-time stream).
    Useful for testing the real-time pipeline with recorded audio.

    Args:
        file_path  : path to audio file
        chunk_size : samples per chunk (defaults to config.FRAME_SIZE)

    Yields:
        chunk : float32 numpy array of shape (chunk_size,)
    """
    chunk_size = chunk_size or config.FRAME_SIZE
    audio, _ = load_audio_file(file_path)

    for start in range(0, len(audio) - chunk_size + 1, chunk_size):
        yield audio[start : start + chunk_size]


# ─────────────────────────────────────────────
#  Microphone Input
# ─────────────────────────────────────────────

class MicrophoneStream:
    """
    Captures audio from the system microphone in real-time chunks.

    Usage:
        mic = MicrophoneStream()
        for chunk in mic.stream():
            process(chunk)

        # or as a context manager:
        with MicrophoneStream() as mic:
            for chunk in mic.stream():
                process(chunk)
    """

    def __init__(
        self,
        device: int = None,
        sample_rate: int = None,
        chunk_duration_ms: int = None,
    ):
        self.device = device or config.MIC_DEVICE_INDEX
        self.sample_rate = sample_rate or config.SAMPLE_RATE
        self.chunk_size = int(
            self.sample_rate * (chunk_duration_ms or config.MIC_BUFFER_DURATION_MS) / 1000
        )
        self._buffer = []
        self._stream = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stop()

    def _callback(self, indata: np.ndarray, frames: int, time, status):
        """sounddevice callback — called on every chunk."""
        if status:
            print(f"[Mic] Warning: {status}")
        # indata shape: (frames, channels) — flatten to 1-D
        self._buffer.append(indata[:, 0].copy())

    def start(self):
        """Open the audio input stream."""
        self._stream = sd.InputStream(
            device=self.device,
            samplerate=self.sample_rate,
            channels=config.CHANNELS,
            dtype="float32",
            blocksize=self.chunk_size,
            callback=self._callback,
        )
        self._stream.start()
        print(f"[Mic] Recording started (device={self.device or 'default'}, "
              f"{self.sample_rate} Hz, chunk={self.chunk_size} samples)")

    def stop(self):
        """Close the stream gracefully."""
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
            print("[Mic] Recording stopped.")

    def stream(self) -> Generator[np.ndarray, None, None]:
        """
        Yield audio chunks as they arrive from the microphone.
        Blocks until a chunk is ready; caller must call stop() to end.
        """
        self.start()
        try:
            while True:
                if self._buffer:
                    yield self._buffer.pop(0)
                else:
                    sd.sleep(5)   # sleep 5 ms to avoid busy-wait
        except KeyboardInterrupt:
            print("\n[Mic] Interrupted by user.")
        finally:
            self.stop()


def list_audio_devices():
    """Print all available audio input devices."""
    print("\n[Devices] Available audio input devices:")
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            print(f"  [{i}] {dev['name']}  "
                  f"(channels: {dev['max_input_channels']}, "
                  f"default sr: {int(dev['default_samplerate'])} Hz)")
    print()