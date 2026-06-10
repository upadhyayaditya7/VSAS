"""
main.py
Voice & Speech Analysis System — Simplified Entry Point
"""

import argparse
import sys
import os
import numpy as np
from pathlib import Path

# Add project root to sys.path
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

def run_file_mode(input_path: str):
    print(f"\n[File Mode] Processing: {input_path}")

    # 1. Load & Preprocess
    audio, sr = load_audio_file(input_path, target_sr=config.SAMPLE_RATE)
    original = audio.copy()
    audio = Preprocessor().process(audio)["audio_clean"]
    
    # 2. Extract Speech
    vad = VoiceActivityDetector()
    _, segments = vad.extract_speech_audio(audio)
    
    # 3. Filter Noise (Using the standard filter method)
    noise_filter = NoiseFilter()
    if segments:
        filtered = noise_filter.filter(audio, speech_segments=segments)
    else:
        filtered = noise_filter.filter(audio) # Fallback to global if no VAD segments

    # 4. Isolate & Post-process
    isolated = SpeakerIsolator().isolate(filtered)
    result = Postprocessor().process(original=original, cleaned=isolated, output_filename="cleaned.wav")

    # 5. Transcribe
    stt = SpeechToText(model_size="small")
    transcript_data = stt.transcribe(result["output_path"]) # Get the full dict
    
    # Save the transcript to a file
    save_path = stt.save_transcript(transcript_data, filename="test_sample_transcript.txt")
    
    print(f"\nTranscript: {transcript_data['text']}")
    print(f"Transcript saved to: {save_path}")
    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["file", "mic"], default="file")
    parser.add_argument("--input", "-i", type=str)
    args = parser.parse_args()

    if args.mode == "file":
        if not args.input: parser.error("Input required")
        run_file_mode(args.input)
    else:
        print("Mic mode not currently active.")

if __name__ == "__main__":
    main()