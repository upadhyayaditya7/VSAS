"""
main.py
Voice & Speech Analysis System — Optimized Entry Point
"""

import argparse
import sys
import os
import numpy as np
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import config
from pipeline.audio_input   import load_audio_file, MicrophoneStream
from pipeline.preprocessor  import Preprocessor
from pipeline.vad           import VoiceActivityDetector
from pipeline.noise_filter  import NoiseFilter
from pipeline.isolator      import SpeakerIsolator
from pipeline.stt           import SpeechToText
from pipeline.postprocessor import Postprocessor

def run_file_mode(input_path: str):
    print(f"\n[File Mode] Processing: {input_path}")
    audio, sr = load_audio_file(input_path, target_sr=config.SAMPLE_RATE)
    original = audio.copy()
    audio = Preprocessor().process(audio)["audio_clean"]
    
    vad = VoiceActivityDetector()
    _, segments = vad.extract_speech_audio(audio)
    
    noise_filter = NoiseFilter()
    filtered = noise_filter.filter(audio, speech_segments=segments) if segments else noise_filter.filter(audio)

    isolated = SpeakerIsolator().isolate(filtered)
    result = Postprocessor().process(original=original, cleaned=isolated, output_filename="cleaned.wav")

    stt = SpeechToText(model_size="small")
    transcript_data = stt.transcribe(result["output_path"])
    save_path = stt.save_transcript(transcript_data, filename="test_sample_transcript.txt")
    
    print(f"\nTranscript: {transcript_data['text']}")
    print(f"Transcript saved to: {save_path}")

def run_mic_mode():
    print("\n[Mic Mode] Initializing real-time stream...")
    
    vad = VoiceActivityDetector()
    noise_filter = NoiseFilter()
    
    mic_stream = MicrophoneStream(sample_rate=config.SAMPLE_RATE)
    buffer = np.array([], dtype=np.float32)
    min_buffer_size = 4096 
    
    # State tracker to prevent console spam
    last_status = None
    
    try:
        with mic_stream as stream:
            print("Listening... (Press Ctrl+C to stop)")
            for chunk in stream.stream():
                buffer = np.concatenate([buffer, chunk])
                
                if len(buffer) >= min_buffer_size:
                    # Check for speech
                    vad_result = vad.extract_speech_audio(buffer)
                    is_speech = len(vad_result) > 0 if isinstance(vad_result, (list, np.ndarray)) else bool(vad_result)

                    # Determine current status
                    current_status = "SPEECH DETECTED" if is_speech else "Listening..."
                    
                    # Only print if the state has changed
                    if current_status != last_status:
                        print(f"\n[Mic] {current_status}")
                        last_status = current_status

                    if is_speech:
                        # Apply noise reduction and handle the filtered audio
                        filtered = noise_filter.filter(buffer)
                    
                    # Reset buffer after processing
                    buffer = np.array([], dtype=np.float32)
                    
    except KeyboardInterrupt:
        print("\n[Mic Mode] Stream closed by user.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["file", "mic"], default="file")
    parser.add_argument("--input", "-i", type=str)
    args = parser.parse_args()

    if args.mode == "file":
        if not args.input: 
            parser.error("Input required for file mode")
        run_file_mode(args.input)
    elif args.mode == "mic":
        run_mic_mode()

if __name__ == "__main__":
    main()