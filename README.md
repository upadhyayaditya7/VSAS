# VSAS — Voice Sentiment & Analysis System

A real-time voice analysis pipeline that captures speech, transcribes it, and performs sentiment/emotion analysis — engineered to be stable on Python 3.14+ and structured for continued development.

[![Python](https://img.shields.io/badge/python-3.14%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-active-brightgreen.svg)]()

---

## 📖 Overview

VSAS is a modular, real-time voice analysis system. It takes audio input from a live microphone or audio files, transcribes speech to text, and analyzes the sentiment and emotional tone of the spoken content.

The pipeline is designed around three core pillars:

- **Robust STT** — automatic language detection with safeguards against STT hallucination loops
- **Real-time performance** — stabilized for Python 3.14+ and future releases
- **Extensibility** — clean separation between the core `pipeline/` and supporting `utils/`

---

## ✨ Features

- 🎙️ **Live & file-based audio input** — process microphone streams or pre-recorded `.wav` / `.mp3` files
- 🗣️ **Speech-to-Text (STT)** — automatic language detection with protection against hallucination loops
- 💬 **Sentiment analysis** — analyze the emotional tone of transcribed speech
- 🧩 **Modular architecture** — `pipeline/` contains processing stages, while `utils/` provides reusable helpers
- 🧪 **Bundled sample data** — start testing immediately with included audio samples
- 🐍 **Python 3.14+ ready** — refactored and stabilized for current and future Python versions
- 🧹 **Production-grade hygiene** — clean `.gitignore` and Apache 2.0 licensing

---

## 🏗️ Architecture & Project Structure

```text
VSAS/
├── .vscode/                  # Editor configuration
├── pipeline/                 # Core processing pipeline (STT, analysis stages)
├── utils/                    # Helper utilities (I/O, audio, formatting)
├── config.py                 # Central configuration (models, paths, thresholds)
├── main.py                   # Application entry point
├── requirements.txt          # Python dependencies
├── audio_sample1.wav         # Sample: clean speech
├── audio_noisy.wav           # Sample: noisy environment (robustness test)
├── test_sample.mp3           # Sample: MP3 input
├── LICENSE                   # Apache License 2.0
└── .gitignore
```

### Pipeline Flow

```text
Audio Input
     │
     ▼
Audio Capture / Preprocessing
     │
     ▼
STT (Automatic Language Detection)
     │
     ▼
Sentiment / Emotion Analysis
     │
     ▼
Output / Results
```

The `pipeline/` package encapsulates each processing stage, while `utils/` contains reusable helpers such as audio loading, format handling, and output formatting.

---

## ✅ Requirements

- Python 3.14 or higher
- A working microphone for live-capture mode
- Optional GPU for faster model inference
- Dependencies listed in `requirements.txt`

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/upadhyayaditya7/VSAS.git
cd VSAS
```

### 2. Create and activate a virtual environment

#### Linux / macOS

```bash
python -m venv venv
source venv/bin/activate
```

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ⚙️ Configuration

All primary settings are centralized in `config.py`.

Typical configuration options include:

| Setting | Description |
|---|---|
| `AUDIO_SOURCE` | Input audio file path, or `"mic"` for live capture |
| `LANGUAGE` | STT language code; `"auto"` enables automatic detection |
| `STT_MODEL` | Speech-to-text model identifier |
| `SENTIMENT_MODEL` | Sentiment / emotion analysis model identifier |
| `SAMPLE_RATE` | Audio sampling rate |

Edit `config.py` to match your environment and input source before running the application.

> **Tip:** Use `LANGUAGE = "auto"` when processing multilingual audio. Automatic language detection has been hardened against the STT hallucination loop.

---

## ▶️ Usage

### Run with the bundled sample

```bash
python main.py
```

By default, the pipeline processes the included sample audio so you can verify the installation immediately.

### Analyze your own audio

Open `config.py` and set `AUDIO_SOURCE` to your audio file:

```python
AUDIO_SOURCE = "path/to/your_audio.wav"
```

Then run:

```bash
python main.py
```

### Live microphone mode

Set the following in `config.py`:

```python
AUDIO_SOURCE = "mic"
LANGUAGE = "auto"
```

Then run:

```bash
python main.py
```

---

## 🧪 Sample Data

| File | Purpose |
|---|---|
| `audio_sample1.wav` | Clean speech — baseline test |
| `audio_noisy.wav` | Noisy environment — robustness and accuracy test |
| `test_sample.mp3` | MP3 format support verification |

---

## 🛠️ Recent Improvements

- Fixed the STT hallucination loop and enabled automatic language detection
- Stabilized the real-time pipeline for Python 3.14+ and future releases
- Restructured the core pipeline and architecture for future development
- Hardened `.gitignore` for production cleanliness
- Added Apache License 2.0

---

## 🧭 Roadmap

- [ ] Add configurable output formats (JSON / CSV)
- [ ] Expand sentiment taxonomy with emotion-level classification
- [ ] Add batch-processing mode for directories
- [ ] Provide a Docker image for reproducible deployment
- [ ] Add automated tests and CI workflow

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository.
2. Create a feature branch:

```bash
git checkout -b feature/your-feature
```

3. Commit your changes:

```bash
git commit -m "Add your feature"
```

4. Push the branch:

```bash
git push origin feature/your-feature
```

5. Open a Pull Request.

Please open an issue first to discuss significant changes.

---

## 📄 License

Licensed under the Apache License 2.0. See the `LICENSE` file for details.

---

## 👤 Author

**Aditya Upadhyay** — [@upadhyayaditya7](https://github.com/upadhyayaditya7)

---

⭐ If you find VSAS useful, consider giving the repository a star!
