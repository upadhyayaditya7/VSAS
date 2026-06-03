#config.py
# ─────────────────────────────────────────────
#  Voice & Speech Analysis System — Configuration
# ─────────────────────────────────────────────

# Audio
SAMPLE_RATE = 16000          # Hz — 16 kHz is standard for speech
CHANNELS = 1                 # Mono
BIT_DEPTH = 16               # bits per sample

# Framing (pre-processing)
FRAME_DURATION_MS = 30       # ms per frame (10, 20, or 30 supported by VAD)
FRAME_SIZE = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000)  # samples per frame
HOP_LENGTH = FRAME_SIZE // 2
N_FFT = 512                  # FFT window size

# Voice Activity Detection
VAD_AGGRESSIVENESS = 2       # 0 (least aggressive) → 3 (most aggressive)
VAD_PADDING_DURATION_MS = 300  # ms of padding around speech segments

# Noise Filtering
NOISE_REDUCE_STATIONARY = True   # True = stationary noise, False = non-stationary
NOISE_PROP_DECREASE = 0.85       # How aggressively to reduce noise (0.0–1.0)
NOISE_N_STD_THRESH = 1.5         # Threshold multiplier for noise floor
NOISE_FREQ_MASK_SMOOTH_HZ = 500  # Frequency smoothing for the mask

# Speaker Isolation
SPEAKER_ISOLATION_ENABLED = True
MIN_SPEECH_DURATION_MS = 250     # Ignore speech segments shorter than this

# Post-processing
SNR_THRESHOLD_DB = 10.0      # Minimum acceptable SNR after filtering
APPLY_HIGHPASS = True        # Remove low-freq rumble
HIGHPASS_CUTOFF_HZ = 80      # Hz
APPLY_NORMALIZATION = True   # Normalize output loudness

# Microphone input
MIC_DEVICE_INDEX = None      # None = system default
MIC_BUFFER_DURATION_MS = 30  # Processing chunk size

# Output
OUTPUT_DIR = "output"
OUTPUT_FORMAT = "wav"        # wav or flac

# Visualizer
SHOW_PLOTS = True
SAVE_PLOTS = True