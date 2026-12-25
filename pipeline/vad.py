"""
pipeline/vad.py
Voice Activity Detection (VAD) using WebRTC VAD.

WebRTC VAD operates on 16-bit PCM frames of exactly 10, 20, or 30 ms.
We convert our float32 audio to int16, slice it into valid frame sizes,
run the detector, and return both frame-level labels and the time
boundaries of detected speech segments.
"""

import numpy as np
import webrtcvad
import collections
from typing import List, Tuple

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ─────────────────────────────────────────────
#  Helper: float32 → int16 PCM
# ─────────────────────────────────────────────

def _to_int16(audio: np.ndarray) -> bytes:
    """Convert float32 [-1, 1] to int16 PCM bytes."""
    audio_clipped = np.clip(audio, -1.0, 1.0)
    return (audio_clipped * 32767).astype(np.int16).tobytes()


# ─────────────────────────────────────────────
#  VAD detector
# ─────────────────────────────────────────────

class VoiceActivityDetector:
    """
    Wraps webrtcvad for speech/silence classification.

    Args:
        aggressiveness : 0–3 (higher = more aggressive noise rejection,
                         but may cut quiet speech)
        sample_rate    : must be 8000, 16000, 32000, or 48000
        frame_duration_ms : must be 10, 20, or 30
    """

    VALID_FRAME_MS = {10, 20, 30}

    def __init__(
        self,
        aggressiveness: int = None,
        sample_rate: int = None,
        frame_duration_ms: int = None,
    ):
        self.sample_rate = sample_rate or config.SAMPLE_RATE
        self.frame_duration_ms = frame_duration_ms or config.FRAME_DURATION_MS
        self.aggressiveness = (
            aggressiveness if aggressiveness is not None
            else config.VAD_AGGRESSIVENESS
        )
        self.padding_ms = config.VAD_PADDING_DURATION_MS

        assert self.frame_duration_ms in self.VALID_FRAME_MS, (
            f"frame_duration_ms must be one of {self.VALID_FRAME_MS}, "
            f"got {self.frame_duration_ms}"
        )

        self.frame_size = int(self.sample_rate * self.frame_duration_ms / 1000)
        self._vad = webrtcvad.Vad(self.aggressiveness)

    def is_speech(self, frame: np.ndarray) -> bool:
        """
        Classify a single frame as speech or non-speech.

        Args:
            frame : float32 array of exactly self.frame_size samples

        Returns:
            True if speech detected, False otherwise
        """
        assert len(frame) == self.frame_size, (
            f"Frame must be {self.frame_size} samples, got {len(frame)}"
        )
        return self._vad.is_speech(_to_int16(frame), self.sample_rate)

    def get_speech_frames(
        self, audio: np.ndarray
    ) -> Tuple[List[np.ndarray], List[bool]]:
        """
        Split audio into frames and classify each as speech/silence.

        Returns:
            frames : list of float32 arrays (each self.frame_size samples)
            labels : list of bools (True = speech)
        """
        frames, labels = [], []
        for start in range(0, len(audio) - self.frame_size + 1, self.frame_size):
            frame = audio[start : start + self.frame_size]
            frames.append(frame)
            labels.append(self.is_speech(frame))
        return frames, labels

    def get_speech_segments(
        self, audio: np.ndarray
    ) -> List[Tuple[float, float]]:
        """
        Return the start and end times (in seconds) of all speech segments,
        with padding applied on each side to avoid clipping speech edges.

        Uses a ring-buffer approach: once enough consecutive speech frames
        are seen after silence, we include the preceding padding frames too.

        Returns:
            segments : list of (start_sec, end_sec) tuples
        """
        num_padding_frames = int(
            self.padding_ms / self.frame_duration_ms
        )
        ring_buffer = collections.deque(maxlen=num_padding_frames)

        frames, labels = self.get_speech_frames(audio)
        frame_sec = self.frame_duration_ms / 1000.0

        segments: List[Tuple[float, float]] = []
        in_speech = False
        voiced_frames = 0
        triggered = False
        seg_start = 0.0

        for i, (frame, is_speech) in enumerate(zip(frames, labels)):
            t = i * frame_sec

            if not triggered:
                ring_buffer.append((t, is_speech))
                voiced_frames = sum(1 for _, s in ring_buffer if s)

                if voiced_frames > 0.9 * ring_buffer.maxlen:
                    # Enough speech frames — start segment at the buffer head
                    triggered = True
                    seg_start = ring_buffer[0][0]
                    ring_buffer.clear()
            else:
                ring_buffer.append((t, is_speech))
                unvoiced_frames = sum(1 for _, s in ring_buffer if not s)

                if unvoiced_frames > 0.9 * ring_buffer.maxlen:
                    # Enough silence — close the segment
                    triggered = False
                    seg_end = t + frame_sec
                    duration_ms = (seg_end - seg_start) * 1000
                    if duration_ms >= config.MIN_SPEECH_DURATION_MS:
                        segments.append((seg_start, seg_end))
                    ring_buffer.clear()

        # Close any open segment at end of audio
        if triggered:
            seg_end = len(frames) * frame_sec
            duration_ms = (seg_end - seg_start) * 1000
            if duration_ms >= config.MIN_SPEECH_DURATION_MS:
                segments.append((seg_start, seg_end))

        return segments

    def extract_speech_audio(
        self, audio: np.ndarray
    ) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
        """
        Extract only the speech portions of an audio buffer,
        concatenated into a single array.

        Returns:
            speech_audio : concatenated speech samples
            segments     : list of (start_sec, end_sec) for reference
        """
        segments = self.get_speech_segments(audio)
        if not segments:
            print("[VAD] No speech detected.")
            return np.array([], dtype=np.float32), []

        print(f"[VAD] Detected {len(segments)} speech segment(s):")
        chunks = []
        for start_sec, end_sec in segments:
            s = int(start_sec * self.sample_rate)
            e = int(end_sec   * self.sample_rate)
            chunks.append(audio[s:e])
            print(f"       {start_sec:.2f}s → {end_sec:.2f}s  "
                  f"({(end_sec - start_sec)*1000:.0f} ms)")

        return np.concatenate(chunks), segments