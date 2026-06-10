"""
pipeline/stt.py
Speech to Text using Faster-Whisper.
"""

import os
import sys
from pathlib import Path
from faster_whisper import WhisperModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class SpeechToText:
    def __init__(self, model_size: str = "small", device: str = "cpu"):
        print(f"[STT] Loading Whisper model '{model_size}'...")
        self.model = WhisperModel(model_size, device=device, compute_type="int8")
        print(f"[STT] Model ready.")

    def transcribe(self, audio_path: str) -> dict:
        print(f"[STT] Transcribing: {Path(audio_path).name}")

        # Final fix: language=None enables auto-detection, 
        # vad_filter=False stops the repetitive looping.
        segments, info = self.model.transcribe(
            audio_path,
            language=None,          
            beam_size=10,
            vad_filter=False,       
        )

        print(f"[STT] Detected language: {info.language} "
              f"(confidence: {info.language_probability:.0%})")

        full_text = ""
        segment_list = []

        print(f"\n[STT] Transcript:")
        print("─" * 50)

        for segment in segments:
            text = segment.text.strip()
            full_text += text + " "
            segment_list.append((segment.start, segment.end, text))
            print(f"  [{segment.start:5.1f}s → {segment.end:5.1f}s]  {text}")

        print("─" * 50)

        return {
            "text":    full_text.strip(),
            "segments": segment_list,
            "language": info.language,
        }

    def save_transcript(self, result: dict, filename: str = "transcript.txt") -> str:
        out_dir = Path(config.OUTPUT_DIR) / "transcripts"
        os.makedirs(out_dir, exist_ok=True)
        out_path = out_dir / filename

        with open(out_path, "w", encoding="utf-8") as f:
            f.write("VOICE & SPEECH ANALYSIS SYSTEM — Transcript\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Detected Language: {result['language']}\n\n")
            f.write("Full transcript:\n")
            f.write(result["text"] + "\n\n")
            f.write("Segment breakdown:\n\n")
            for start, end, text in result["segments"]:
                f.write(f"[{start:5.1f}s → {end:5.1f}s]  {text}\n")

        return str(out_path.resolve())