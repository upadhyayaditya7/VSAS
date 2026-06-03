"""
main.py
Voice & Speech Analysis System — Noise Filtering Entry Point

Usage:
  # Process an audio file:
  python main.py --mode file --input path/to/audio.wav

  # Real-time microphone filtering (press Ctrl+C to stop):
  python main.py --mode mic

  # List available microphone devices:
  python main.py --devices
"""

import argparse
import sys
import os
import numpy as np
from pathlib import Path

# ── Pipeline imports ─────────────────────────────────────────────────────────
from pipeline.audio_input   import load_audio_file, MicrophoneStream, list_audio_devices
from pipeline.preprocessor  import Preprocessor
from pipeline.vad            import VoiceActivityDetector
from pipeline.noise_filter   import NoiseFilter
from pipeline.isolator       import SpeakerIsolator
from pipeline.postprocessor  import Postprocessor
from pipeline.stt            import SpeechToText
from utils.visualizer        import (
    plot_waveform_comparison,
    plot_spectrogram_comparison,
    plot_vad_segments,
)
import config


# ─────────────────────────────────────────────
#  File mode — process a recorded audio file
# ─────────────────────────────────────────────

def run_file_mode(input_path: str):
    print("\n" + "═" * 58)
    print("  VOICE & SPEECH ANALYSIS — File Mode")
    print("═" * 58)

    output_filename = Path(input_path).stem + "_cleaned.wav"

    # 1. Load audio
    audio, sr = load_audio_file(input_path)
    original = audio.copy()

    # 2. Pre-process
    preprocessor = Preprocessor()
    pre = preprocessor.process(audio)
    audio = pre["audio_clean"]

    # 3. Voice Activity Detection
    vad = VoiceActivityDetector()
    speech_audio, segments = vad.extract_speech_audio(audio)

    if config.SHOW_PLOTS or config.SAVE_PLOTS:
        plot_vad_segments(audio, segments)

    # 4. Noise filtering
    noise_filter = NoiseFilter()
    filtered = noise_filter.filter(audio, speech_segments=segments)

    # 5. Speaker isolation
    isolator = SpeakerIsolator()
    isolated = isolator.isolate(filtered)

    # 6. Post-processing, SNR check, save
    postprocessor = Postprocessor()
    result = postprocessor.process(
        original=original,
        cleaned=isolated,
        output_filename=output_filename,
    )

    # 7. Speech to Text
    stt = SpeechToText(model_size="base")
    transcript = stt.transcribe(result["output_path"], language="en")
    stt.save_transcript(
        transcript,
        filename=Path(input_path).stem + "_transcript.txt"
    )

    # 8. Visualize
    if config.SHOW_PLOTS or config.SAVE_PLOTS:
        plot_waveform_comparison(original, result["audio"])
        plot_spectrogram_comparison(original, result["audio"])

    print("\n" + "─" * 58)
    print(f"  ✓ Done.  SNR: {result['snr_db']:.1f} dB")
    print(f"  Output : {result['output_path']}")
    print("─" * 58 + "\n")
    return result


# ─────────────────────────────────────────────
#  Mic mode — real-time processing
# ─────────────────────────────────────────────

def run_mic_mode():
    print("\n" + "═" * 58)
    print("  VOICE & SPEECH ANALYSIS — Real-time Mic Mode")
    print("  Press Ctrl+C to stop recording.")
    print("═" * 58)

    noise_filter = NoiseFilter(stationary=True)
    isolator     = SpeakerIsolator()
    postprocessor = Postprocessor()

    all_chunks: list[np.ndarray] = []
    chunk_count = 0

    with MicrophoneStream() as mic:
        for chunk in mic.stream():
            chunk_count += 1

            # Filter noise per chunk
            filtered = noise_filter.filter_chunk(chunk)

            # Isolate speaker (band-pass only for low latency)
            isolated = isolator.isolate_chunk(filtered)

            all_chunks.append(isolated)

            # Log every ~1 second
            if chunk_count % (1000 // config.MIC_BUFFER_DURATION_MS) == 0:
                rms = float(np.sqrt(np.mean(isolated ** 2)))
                print(f"  [Mic] Chunk {chunk_count:>5} | RMS: {rms:.4f}", end="\r")

    # Concatenate all processed chunks and save
    if all_chunks:
        full_audio = np.concatenate(all_chunks)
        result = postprocessor.process(
            original=full_audio,
            cleaned=full_audio,
            output_filename="mic_recording_cleaned.wav",
        )
        print(f"\n\n  ✓ Saved: {result['output_path']}\n")


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Voice & Speech Analysis System — Noise Filtering Module",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode", choices=["file", "mic"], default="file",
        help="Processing mode: 'file' or 'mic'",
    )
    parser.add_argument(
        "--input", "-i", type=str, default=None,
        help="Path to input audio file (required for --mode file)",
    )
    parser.add_argument(
        "--devices", action="store_true",
        help="List available audio input devices and exit",
    )

    args = parser.parse_args()

    if args.devices:
        list_audio_devices()
        sys.exit(0)

    if args.mode == "file":
        if not args.input:
            parser.error("--input is required when using --mode file")
        run_file_mode(args.input)

    elif args.mode == "mic":
        run_mic_mode()


if __name__ == "__main__":
    main()