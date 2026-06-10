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
    print("   VOICE & SPEECH ANALYSIS — True Real-Time Block Mode")
    print("   Processing live streams... Press Ctrl+C to safely exit.")
    print("═" * 58)

    # Save reference to actual terminal stdout channel
    real_stdout = sys.stdout
    blackhole = DummyWriter()

    # Initialize processing modules
    noise_filter = NoiseFilter(stationary=True)
    isolator     = SpeakerIsolator()
    postprocessor = Postprocessor()
    vad           = VoiceActivityDetector()

    # Context Array Ring Buffer (last 500ms of context)
    context_samples = int(config.SAMPLE_RATE * 0.5)
    audio_history = np.zeros(context_samples, dtype=np.float32)

    # Storage mirrors to capture and save the session data when completed
    session_raw_buffers = []
    session_cleaned_buffers = []
    chunk_count = 0

    try:
        with MicrophoneStream() as mic:
            for chunk in mic.stream():
                if chunk is None or len(chunk) == 0:
                    continue

                chunk_count += 1
                session_raw_buffers.append(chunk.copy())

                # 1. Update our history window slice via an array shift
                audio_history = np.roll(audio_history, -len(chunk))
                audio_history[-len(chunk):] = chunk

                # ══════════════════════════════════════════════════════════
                # SILENCE INNER PLUGINS: Route standard prints to blackhole
                # ══════════════════════════════════════════════════════════
                sys.stdout = blackhole

                try:
                    # 2. Extract local vocal parameters
                    _, segments = vad.extract_speech_audio(audio_history)

                    # 3. Safe conditional verification context pass
                    if segments and len(segments) > 0:
                        filtered_context = noise_filter.filter(audio_history, speech_segments=segments)
                    else:
                        default_segment = (0, len(audio_history) / config.SAMPLE_RATE)
                        filtered_context = noise_filter.filter(audio_history, speech_segments=[default_segment])

                    # 4. Extract the processed newest chunk and run secondary isolation masks
                    clean_chunk = filtered_context[-len(chunk):]
                    isolated_chunk = isolator.isolate(clean_chunk)
                    
                    # 5. Clip protection
                    isolated_chunk = np.clip(isolated_chunk, -1.0, 1.0)
                    session_cleaned_buffers.append(isolated_chunk)
                    
                    rms = float(np.sqrt(np.mean(isolated_chunk ** 2)))
                finally:
                    # ══════════════════════════════════════════════════════════
                    # RESTORE TERMINAL WRITER: Bring back display output channel
                    # ══════════════════════════════════════════════════════════
                    sys.stdout = real_stdout

                # Display elegant high-frequency visual feedback on a single line
                if chunk_count % 2 == 0:
                    activity_bar = "█" * min(int(rms * 250), 25)
                    print(f"\r\033[K  [Live DSP] Block #{chunk_count:<4} | Cleaned RMS: {rms:.5f} {activity_bar:<25}", end="", flush=True)

    except KeyboardInterrupt:
        # Emergency safety restore if loop breaks abruptly during execution
        sys.stdout = real_stdout
        print("\n\n[Mic] Interrupted by user. Terminating hardware capture lines...")

    print("[Mic] Stream closed. Exporting clean session arrays...")
    if session_raw_buffers:
        full_raw_audio = np.concatenate(session_raw_buffers)
        full_cleaned_audio = np.concatenate(session_cleaned_buffers)

        # FIX: Align array lengths perfectly to prevent shape broadcasting errors
        min_len = min(len(full_raw_audio), len(full_cleaned_audio))
        full_raw_audio = full_raw_audio[:min_len]
        full_cleaned_audio = full_cleaned_audio[:min_len]

        result = postprocessor.process(
            original=full_raw_audio,
            cleaned=full_cleaned_audio,
            output_filename="mic_recording_cleaned.wav",
        )
        print(f"\n   ✓ Session Finalized. SNR: {result['snr_db']:.1f} dB")
        print(f"   Output path: {result['output_path']}\n")
    else:
        print("\n  [Error] No valid audio blocks were passed through the active stream pipeline.")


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