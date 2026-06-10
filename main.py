"""
main.py
Voice & Speech Analysis System — True Real-Time Block Processing Entry Point
"""

import argparse
import sys
import os
import numpy as np
from pathlib import Path

# Add project root to sys.path once at the absolute entry point to clean up module paths
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import config
from pipeline.audio_input   import load_audio_file, MicrophoneStream, list_audio_devices
from pipeline.preprocessor  import Preprocessor
from pipeline.vad           import VoiceActivityDetector
from pipeline.noise_filter  import NoiseFilter
from pipeline.isolator      import SpeakerIsolator
from pipeline.postprocessor import Postprocessor
from pipeline.stt           import SpeechToText
from utils.visualizer       import (
    plot_waveform_comparison,
    plot_spectrogram_comparison,
    plot_vad_segments,
)


class DummyWriter:
    """Safely swallows write calls to prevent background terminal spam."""
    def write(self, x): pass
    def flush(self): pass


def run_file_mode(input_path: str):
    print("\n" + "═" * 58)
    print("   VOICE & SPEECH ANALYSIS — File Mode")
    print("═" * 58)

    output_filename = Path(input_path).stem + "_cleaned.wav"

    audio, sr = load_audio_file(input_path)
    original = audio.copy()

    preprocessor = Preprocessor()
    pre = preprocessor.process(audio)
    audio = pre["audio_clean"]

    vad = VoiceActivityDetector()
    speech_audio, segments = vad.extract_speech_audio(audio)

    if config.SHOW_PLOTS or config.SAVE_PLOTS:
        plot_vad_segments(audio, segments)

    noise_filter = NoiseFilter()
    
    # Safety Fallback for File Mode
    if segments and len(segments) > 0:
        filtered = noise_filter.filter(audio, speech_segments=segments)
    else:
        print("   [Warning] No clear voice boundaries found by VAD. Applying global filter fallback...")
        default_segment = (0, len(audio) / config.SAMPLE_RATE)
        filtered = noise_filter.filter(audio, speech_segments=[default_segment])

    isolator = SpeakerIsolator()
    isolated = isolator.isolate(filtered)

    postprocessor = Postprocessor()
    result = postprocessor.process(
        original=original,
        cleaned=isolated,
        output_filename=output_filename,
    )

    stt = SpeechToText(model_size="base")
    transcript = stt.transcribe(result["output_path"], language="en")
    stt.save_transcript(
        transcript,
        filename=Path(input_path).stem + "_transcript.txt"
    )

    if config.SHOW_PLOTS or config.SAVE_PLOTS:
        plot_waveform_comparison(original, result["audio"])
        plot_spectrogram_comparison(original, result["audio"])

    print("\n" + "─" * 58)
    print(f"   ✓ Done.  SNR: {result['snr_db']:.1f} dB")
    print(f"   Output : {result['output_path']}")
    print("─" * 58 + "\n")
    return result


def run_mic_mode():
    print("\n" + "═" * 58)
    print("   VOICE & SPEECH ANALYSIS — True Real-Time Record Mode")
    print("   Recording live stream cleanly... Press Ctrl+C to save and clean.")
    print("═" * 58)

    # Initialize processing modules for post-processing
    preprocessor  = Preprocessor()
    vad           = VoiceActivityDetector()
    noise_filter  = NoiseFilter(stationary=True)
    isolator      = SpeakerIsolator()
    postprocessor = Postprocessor()

    # Storage mirrors to capture raw session data safely without processing lag
    session_raw_buffers = []
    chunk_count = 0

    try:
        with MicrophoneStream() as mic:
            for chunk in mic.stream():
                if chunk is None or len(chunk) == 0:
                    continue

                chunk_count += 1
                # Capture the raw audio pure and untouched to prevent thread lagging
                session_raw_buffers.append(chunk.copy())

                # Display simple, zero-latency high-frequency volume feedback
                if chunk_count % 4 == 0:
                    rms = float(np.sqrt(np.mean(chunk ** 2)))
                    activity_bar = "█" * min(int(rms * 250), 25)
                    print(f"\r\033[K   [Recording] Block #{chunk_count:<4} | Input RMS: {rms:.5f} {activity_bar:<25}", end="", flush=True)

    except KeyboardInterrupt:
        print("\n\n[Mic] Interrupted by user. Terminating hardware capture lines...")

    print("[Mic] Stream closed. Running high-fidelity studio filters...")
    
    if session_raw_buffers:
        # Combine all pure recorded audio chunks
        full_raw_audio = np.concatenate(session_raw_buffers)
        
        print("   [1/4] Running Preprocessor...")
        pre = preprocessor.process(full_raw_audio)
        processed_audio = pre["audio_clean"]

        print("   [2/4] Extracting Voice Activity boundaries...")
        _, segments = vad.extract_speech_audio(processed_audio)

        print("   [3/4] Applying global phase-aligned Noise Filtering...")
        if segments and len(segments) > 0:
            filtered = noise_filter.filter(processed_audio, speech_segments=segments)
        else:
            default_segment = (0, len(processed_audio) / config.SAMPLE_RATE)
            filtered = noise_filter.filter(processed_audio, speech_segments=[default_segment])

        print("   [4/4] Executing Neural Speaker Isolation...")
        full_cleaned_audio = isolator.isolate(filtered)

        # Align array lengths perfectly to prevent shape broadcasting errors
        min_len = min(len(full_raw_audio), len(full_cleaned_audio))
        full_raw_audio = full_raw_audio[:min_len]
        full_cleaned_audio = full_cleaned_audio[:min_len]

        print("[Post] Computing signal metrics and finalizing file...")
        result = postprocessor.process(
            original=full_raw_audio,
            cleaned=full_cleaned_audio,
            output_filename="mic_recording_cleaned.wav",
        )
        print(f"\n   ✓ Session Finalized. SNR: {result['snr_db']:.1f} dB")
        print(f"   Output path: {result['output_path']}\n")
    else:
        print("\n  [Error] No valid audio blocks were captured from the hardware stream.")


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