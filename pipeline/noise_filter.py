"""
pipeline/noise_filter.py
Core noise suppression stage with real-time stream stability tracking.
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
        # Relax the default reduction slightly for streaming blocks to preserve vocal structure
        self.prop_decrease       = prop_decrease or config.NOISE_PROP_DECREASE
        self.n_std_thresh        = n_std_thresh or config.NOISE_N_STD_THRESH
        self.freq_mask_smooth_hz = freq_mask_smooth_hz or config.NOISE_FREQ_MASK_SMOOTH_HZ
        
        # State memory for tracking noise across block streams
        self.background_noise_profile = None

    def _get_noise_sample(self, audio, speech_segments):
        if not speech_segments:
            return None

        sr = self.sample_rate
        mask = np.ones(len(audio), dtype=bool)

        for start_sec, end_sec in speech_segments:
            s = int(start_sec * sr)
            e = int(end_sec   * sr)
            # Bound checking to prevent slice overflow errors
            s = max(0, min(s, len(audio)))
            e = max(0, min(e, len(audio)))
            mask[s:e] = False

        silence_audio = audio[mask]
        if len(silence_audio) < sr * 0.05:  # Lowered slightly to capture small silence gaps
            return None

        return silence_audio

    def filter(self, audio: np.ndarray, speech_segments: list = None) -> np.ndarray:
        """
        Processes multi-second files or larger context windows.
        Tracks and caches the noise profile to prevent frame phase-shifting.
        """
        # 1. Dynamically track and latch the ambient noise profile from silence zones
        if speech_segments is not None:
            extracted_noise = self._get_noise_sample(audio, speech_segments)
            if extracted_noise is not None:
                # Keep a rolling average of the background ambient footprint
                if self.background_noise_profile is None:
                    self.background_noise_profile = extracted_noise
                else:
                    # Blend 30% new noise profile to track moving environments smoothly
                    min_len = min(len(self.background_noise_profile), len(extracted_noise))
                    if min_len > 128:
                        self.background_noise_profile = (
                            (self.background_noise_profile[:min_len] * 0.7) + 
                            (extracted_noise[:min_len] * 0.3)
                        )

        # 2. Execute reduction with a locked or fallback profile
        # Note: We omit n_fft to let the internal engine run its native radix-2 loop safely
        cleaned = nr.reduce_noise(
            y=audio,
            sr=self.sample_rate,
            y_noise=self.background_noise_profile,
            stationary=self.stationary,
            prop_decrease=self.prop_decrease,
            n_std_thresh_stationary=self.n_std_thresh,
            freq_mask_smooth_hz=self.freq_mask_smooth_hz,
            use_torch=False,
        )

        return cleaned.astype(np.float32)

    def filter_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """
        Processes a single independent streaming block using the locked noise profile
        to completely eliminate phase shifting and block cracking.
        """
        cleaned = nr.reduce_noise(
            y=chunk,
            sr=self.sample_rate,
            y_noise=self.background_noise_profile,
            stationary=True,
            prop_decrease=self.prop_decrease,
            n_std_thresh_stationary=self.n_std_thresh,
            freq_mask_smooth_hz=self.freq_mask_smooth_hz,
            use_torch=False,
        )
        return cleaned.astype(np.float32)