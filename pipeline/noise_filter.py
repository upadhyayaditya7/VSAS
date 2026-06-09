"""
pipeline/noise_filter.py
Core noise suppression stage.
"""

import numpy as np
import noisereduce as nr
import config


class NoiseFilter:

    def __init__(
        self,
        sample_rate: int = None,
        stationary: bool = None,
        prop_decrease: float = None,
        n_std_thresh: float = None,
        freq_mask_smooth_hz: int = None,
    ):
        self.sample_rate         = sample_rate or config.SAMPLE_RATE
        self.stationary          = stationary if stationary is not None \
                                   else config.NOISE_REDUCE_STATIONARY
        self.prop_decrease       = prop_decrease or config.NOISE_PROP_DECREASE
        self.n_std_thresh        = n_std_thresh or config.NOISE_N_STD_THRESH
        self.freq_mask_smooth_hz = freq_mask_smooth_hz or config.NOISE_FREQ_MASK_SMOOTH_HZ

    def _get_noise_sample(self, audio, speech_segments):
        if not speech_segments:
            return None

        sr = self.sample_rate
        mask = np.ones(len(audio), dtype=bool)

        for start_sec, end_sec in speech_segments:
            s = int(start_sec * sr)
            e = int(end_sec   * sr)
            mask[s:e] = False

        silence_audio = audio[mask]
        if len(silence_audio) < sr * 0.1:
            print("[NoiseFilter] Insufficient silence — using auto-estimation.")
            return None

        print(f"[NoiseFilter] Noise profile from {len(silence_audio)/sr:.2f}s of silence.")
        return silence_audio

    def filter(self, audio: np.ndarray, speech_segments: list = None) -> np.ndarray:
        noise_sample = None
        if speech_segments is not None:
            noise_sample = self._get_noise_sample(audio, speech_segments)

        print(f"[NoiseFilter] Running {'stationary' if self.stationary else 'non-stationary'} "
              f"noise reduction (prop_decrease={self.prop_decrease})...")

        cleaned = nr.reduce_noise(
            y=audio,
            sr=self.sample_rate,
            y_noise=noise_sample,
            stationary=self.stationary,
            prop_decrease=self.prop_decrease,
            n_std_thresh_stationary=self.n_std_thresh,
            freq_mask_smooth_hz=self.freq_mask_smooth_hz,
            use_torch=False,
        )

        print("[NoiseFilter] Noise reduction complete.")
        return cleaned.astype(np.float32)

    def filter_chunk(self, chunk: np.ndarray) -> np.ndarray:
        original_length = len(chunk)
        # Increase target padding size to 2048 to safely buffer 40ms windows
        target_length = 2048

        if original_length < target_length:
            padded_chunk = np.pad(chunk, (0, target_length - original_length), 'constant')
        else:
            padded_chunk = chunk

        cleaned_padded = nr.reduce_noise(
            y=padded_chunk,
            sr=self.sample_rate,
            stationary=True,
            prop_decrease=self.prop_decrease,
            n_std_thresh_stationary=self.n_std_thresh,
            freq_mask_smooth_hz=self.freq_mask_smooth_hz,
            use_torch=False,
        )

        return cleaned_padded[:original_length].astype(np.float32)