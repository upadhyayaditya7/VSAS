"""
utils/visualizer.py
Visualize audio before and after processing.
Generates waveform comparisons and spectrograms.
"""

import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from pathlib import Path

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def plot_waveform_comparison(
    original: np.ndarray,
    cleaned: np.ndarray,
    sample_rate: int = None,
    title: str = "Waveform: before vs after noise filtering",
    save_path: str = None,
    show: bool = None,
):
    """
    Side-by-side waveform plot of original and cleaned audio.
    """
    sr = sample_rate or config.SAMPLE_RATE
    show = show if show is not None else config.SHOW_PLOTS

    t_orig   = np.linspace(0, len(original) / sr, len(original))
    t_clean  = np.linspace(0, len(cleaned)  / sr, len(cleaned))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5), sharex=False)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    ax1.plot(t_orig, original, linewidth=0.4, color="#4C7FBE", alpha=0.85)
    ax1.set_title("Original (with noise)", fontsize=10)
    ax1.set_ylabel("Amplitude")
    ax1.set_xlim(0, t_orig[-1])
    ax1.axhline(0, color="gray", linewidth=0.4, linestyle="--")

    ax2.plot(t_clean, cleaned, linewidth=0.4, color="#3DAA76", alpha=0.85)
    ax2.set_title("Cleaned (speaker voice only)", fontsize=10)
    ax2.set_ylabel("Amplitude")
    ax2.set_xlabel("Time (s)")
    ax2.set_xlim(0, t_clean[-1])
    ax2.axhline(0, color="gray", linewidth=0.4, linestyle="--")

    plt.tight_layout()
    _save_or_show(fig, save_path or "waveform_comparison.png", show)


def plot_spectrogram_comparison(
    original: np.ndarray,
    cleaned: np.ndarray,
    sample_rate: int = None,
    title: str = "Spectrogram: before vs after",
    save_path: str = None,
    show: bool = None,
):
    """
    Mel-spectrogram comparison (dB scale) of original and cleaned audio.
    """
    sr = sample_rate or config.SAMPLE_RATE
    show = show if show is not None else config.SHOW_PLOTS

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax, audio, label, cmap in [
        (ax1, original, "Original", "magma"),
        (ax2, cleaned,  "Cleaned",  "viridis"),
    ]:
        S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        S_db = librosa.power_to_db(S, ref=np.max)
        img = librosa.display.specshow(
            S_db, sr=sr, x_axis="time", y_axis="mel", ax=ax, cmap=cmap
        )
        ax.set_title(label, fontsize=11)
        fig.colorbar(img, ax=ax, format="%+2.0f dB")

    plt.tight_layout()
    _save_or_show(fig, save_path or "spectrogram_comparison.png", show)


def plot_vad_segments(
    audio: np.ndarray,
    segments: list,
    sample_rate: int = None,
    title: str = "Voice activity detection",
    save_path: str = None,
    show: bool = None,
):
    """
    Overlay detected speech segments on the waveform.
    """
    sr = sample_rate or config.SAMPLE_RATE
    show = show if show is not None else config.SHOW_PLOTS
    t = np.linspace(0, len(audio) / sr, len(audio))

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.set_title(title, fontsize=11)
    ax.plot(t, audio, linewidth=0.3, color="#888", alpha=0.7, label="Audio")

    for start_sec, end_sec in segments:
        ax.axvspan(start_sec, end_sec, alpha=0.25, color="#3DAA76", label="Speech")

    # Deduplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    ax.legend(seen.values(), seen.keys(), loc="upper right", fontsize=9)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, t[-1])
    plt.tight_layout()
    _save_or_show(fig, save_path or "vad_segments.png", show)


def _save_or_show(fig, filename: str, show: bool):
    if config.SAVE_PLOTS:
        out_dir = Path(config.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / filename
        fig.savefig(str(path), dpi=150, bbox_inches="tight")
        print(f"[Visualizer] Saved: {path.resolve()}")
    if show:
        plt.show()
    plt.close(fig)