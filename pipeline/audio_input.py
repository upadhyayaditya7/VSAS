"""
pipeline/audio_input.py
Production-grade real-time streaming module with phase-safe downmixing,
high-fidelity polyphase decimation resampling, and version-safe overlap state tracking.
"""

import os
import numpy as np
import soundfile as sf
import sounddevice as sd
import queue
import scipy.signal as signal
import config


def load_audio_file(file_path: str, target_sr: int = None):
    """Loads a file from disk, downmixes to mono, and resamples to target_sr if provided."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")
        
    data, sr = sf.read(file_path, dtype='float32')
    if len(data.shape) > 1:
        data = data[:, 0]  # Phase-safe mono extraction
        
    # High-fidelity polyphase resampling if a target sample rate is specified
    if target_sr is not None and sr != target_sr:
        gcd = np.gcd(target_sr, sr)
        up = target_sr // gcd
        down = sr // gcd
        data = signal.resample_poly(data, up, down)
        sr = target_sr
        
    print(f"[Input] Loading file: {file_path}")
    print(f"[Input] Duration: {len(data)/sr:.2f}s | Sample rate: {sr} Hz")
    return data, sr


def list_audio_devices():
    """Utility to query and print hardware audio entry paths available to the OS."""
    print("\n[Devices] Available audio input devices:")
    devices = sd.query_devices()
    for idx, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            print(f"  [{idx}] {dev['name']}  (channels: {dev['max_input_channels']}, default sr: {dev['samplerate']} Hz)")
    print()


class MicrophoneStream:
    """
    Manages continuous hardware mic captures, isolates multi-mic phase threats,
    and applies premium polyphase decimation filters to align hardware stream rates with DSP needs.
    """
    def __init__(self, device=None, sample_rate=None, chunk_ms=None):
        self.device = device if device is not None else getattr(config, 'MIC_DEVICE_INDEX', None)
        self.target_sr = sample_rate or config.SAMPLE_RATE
        self.chunk_ms = chunk_ms or config.MIC_BUFFER_DURATION_MS
        
        self.q = queue.Queue(maxsize=100)
        self._stream = None
        self.hardware_sr = self.target_sr
        
        # Version-safe lookback buffer to maintain phase continuity across chunk edges
        self._overlap_size = 512
        self._overlap_buffer = np.zeros(self._overlap_size, dtype=np.float32)

        # Hardware status message for the stream loop to print.
        self._pending_status = None
        self._last_callback_status = None

    def _callback(self, indata, frames, time, status):
        """Audio thread callback: copy the input block and queue it."""
        if status:
            status_text = str(status)
            if status_text != self._last_callback_status:
                self._pending_status = status_text
            self._last_callback_status = status_text
        else:
            self._last_callback_status = None

        # Copy the left channel: indata is reused by the audio library after this returns.
        mono_chunk = indata[:, 0].copy()
        self._enqueue(mono_chunk)

    def _resample_chunk(self, mono_chunk: np.ndarray) -> np.ndarray:
        """Resample a raw hardware-rate chunk to the target sample rate."""
        if self.hardware_sr == self.target_sr:
            return mono_chunk

        gcd = np.gcd(self.target_sr, self.hardware_sr)
        up = self.target_sr // gcd
        down = self.hardware_sr // gcd

        # Prepend the historical overlap buffer to avoid filter edge artifacts.
        extended_chunk = np.concatenate([self._overlap_buffer, mono_chunk])
        resampled_extended = signal.resample_poly(
            extended_chunk, up, down, window=('kaiser', 5.0)
        )

        # Drop the samples that came from the overlap history.
        overlap_target_len = int(self._overlap_size * up / down)
        resampled_chunk = resampled_extended[overlap_target_len:]

        if len(mono_chunk) >= self._overlap_size:
            self._overlap_buffer = mono_chunk[-self._overlap_size:].copy()

        return resampled_chunk.astype(np.float32)

    def _enqueue(self, chunk: np.ndarray):
        """Add a block without blocking the audio thread. Drop the oldest block if full."""
        try:
            self.q.put_nowait(chunk)
        except queue.Full:
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
            try:
                self.q.put_nowait(chunk)
            except queue.Full:
                pass

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

    def start(self):
        """Discovers best-matched system hardware channels and fires up the async stream."""
        if self._stream is not None:
            return

        try:
            device_info = sd.query_devices(self.device, 'input')
            max_channels = device_info['max_input_channels']
            self.hardware_sr = int(device_info['default_samplerate'])
        except Exception:
            print("[Mic System Warning] Requested hardware index failed. Reverting to OS Default communication device.")
            self.device = None
            try:
                device_info = sd.query_devices(self.device, 'input')
                max_channels = device_info['max_input_channels']
                self.hardware_sr = int(device_info['default_samplerate'])
            except Exception as system_fault:
                raise RuntimeError(f"Fatal: Could not initialize any audio hardware channel inputs: {system_fault}")

        channels = min(2, max_channels) if max_channels >= 2 else 1
        hardware_blocksize = int(self.hardware_sr * (self.chunk_ms / 1000.0))

        print(f"[Mic] Opening stream: device={self.device if self.device is not None else 'System Default'}, Hardware SR={self.hardware_sr} Hz")

        # Reset state history for a completely clean streaming run
        self._overlap_buffer = np.zeros(self._overlap_size, dtype=np.float32)

        self._stream = sd.InputStream(
            device=self.device,
            samplerate=self.hardware_sr,
            channels=channels,
            blocksize=hardware_blocksize,
            dtype='float32',
            callback=self._callback
        )
        self._stream.start()

    def stop(self):
        """Safely tears down background execution pipelines and releases hardware streams."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
            print("\n[Mic] Audio capture stream successfully closed.")

    def stream(self):
        """Generator loop providing thread-safe access to incoming audio blocks."""
        print("   [Debug] Entering mic.stream() generator loop...")
        
        while self._stream is not None and self._stream.active:
            status_text = self._pending_status
            if status_text is not None:
                self._pending_status = None
                print(f"\n[Mic Status] {status_text}")

            try:
                chunk = self.q.get(timeout=0.1)
            except queue.Empty:
                print("[Hardware Alert] Audio queue is empty. Awaiting hardware buffer signals...", end="\r")
                continue
            yield self._resample_chunk(chunk)
        
        print("\n[Debug] Stream active check failed or stream was shut down.")