# Phonetic-Aligned Adaptive WPE for Speech Dereverberation

> **Prosody-Enhanced, Room-Specific Phoneme-Aware Dereverberation**  
> CS/ECE Final Project — December 2026

## Overview

Standard WPE (Weighted Prediction Error) uses a **fixed filter order K=10** for all phonemes. This project introduces a **phoneme-class-specific, RT60-adaptive, prosody-enhanced** WPE that assigns different filter orders to different types of sounds, resulting in consistent improvements across all 13 evaluation metrics.

**Key Innovation:**
- Plosives (/p/ /b/ /k/) → K=15+ (long reverb tail)
- Fricatives (/s/ /f/) → K=6 (brief burst — K>6 destroys content)
- Nasals (/m/ /n/) → K=8
- Silence (VU class) → K=4 (minimal filtering)
- K scales with room size: `K_final = round(K_base × RT60 / 0.6)`

**Prosody additions (Post-mid):**
1. **Voicing Detection** — `librosa.pyin()` → VU class (K=4 for silence)
2. **Frame Energy (RMS)** — safety guard for VU + dual-stream K fusion
3. **Fundamental Frequency F0** — allophone splits (V_stressed, P_aspirated, F_voiced)
4. **Speaking Rate** — dynamic blend lookahead (1/2/4 frames)

**Results:** 13/13 metrics improved (large room), 11/13 (medium room), WER −7.4% (medium), WER −3.0% (large)

---

## Repository Structure

```
adaptive-wpe-dereverberation/
├── SAL_combined_final.py     # Main code — full pipeline (Colab notebook)
├── inference.py              # Run adaptive WPE on a single audio file
├── evaluate.py               # Evaluate enhanced audio with all 13 metrics
├── requirements.txt          # All Python dependencies
├── checkpoints/
│   └── best_config.json      # Best K values and room-specific model config
├── results/
│   └── results_combined.json # Full experiment results (100 files × 3 rooms)
└── README.md                 # This file
```

---

## Environment Setup

### Option A — Google Colab (Recommended)
1. Upload `SAL_combined_final.py` to Colab
2. Run Cell 1 (installs all dependencies automatically via `!pip install`)
3. GPU recommended (T4 or A100)

### Option B — Local
```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install espeak-ng (required by phonemizer)
# Linux:
sudo apt-get install espeak-ng
# Mac:
brew install espeak
# Windows: Download from https://github.com/espeak-ng/espeak-ng/releases
```

---

## Training / Running the Full Experiment

The "training" in this project is the full evaluation pipeline — no neural network is trained. The adaptive WPE system is parameter-free (K values are determined by the K-optimization experiment).

```bash
# Run full experiment in Colab:
# 1. Open SAL_combined_final.py in Google Colab
# 2. Run all cells in order (Cell 1 → Cell 7)

# Or run locally (requires ~8GB RAM, ~2 hours on CPU):
python SAL_combined_final.py
```

**What the script does:**
1. Downloads LibriSpeech test-clean (100 utterances, 16 kHz)
2. Simulates 3 room conditions via pyroomacoustics (Small/Medium/Large)
3. Loads wav2vec2 phoneme classifier + Whisper ASR
4. Runs 3 systems on 100 files × 3 rooms = 900 evaluations
   - Reverberant (no processing)
   - Standard WPE (K=10 fixed)
   - Adaptive WPE (phonetic + prosody, room-specific)
5. Saves results to `/content/speech_output/results_combined.json`

**Expected runtime:** 90–130 minutes on GPU, ~6 hours on CPU

---

## Inference — Enhance a Single Audio File

```python
# inference.py — enhance one audio file
python inference.py --input path/to/reverberant.wav \
                    --output path/to/enhanced.wav \
                    --room large    # small | medium | large
                    --rt60 0.9      # room RT60 in seconds
```

**Example:**
```python
from inference import enhance_audio
import librosa, soundfile as sf

# Load reverberant audio
audio, sr = librosa.load("reverberant.wav", sr=16000, mono=True)

# Enhance using adaptive WPE (large room)
enhanced = enhance_audio(audio, sr=sr, room_name="large", rt60=0.9)

# Save
sf.write("enhanced.wav", enhanced, sr)
```

---

## Evaluation

```bash
python evaluate.py --clean path/to/clean.wav \
                   --enhanced path/to/enhanced.wav
```

Outputs all 13 metrics:
- PESQ, STOI (signal quality)
- WER via Whisper (intelligibility)
- MCD-overall, MCD per phoneme class (vowel/plosive/fricative/nasal)
- WMCD (weighted MCD)
- SIM per phoneme class (spectral similarity)

---

## Model Checkpoints

This project uses **pre-trained models** (no fine-tuning):

| Model | Used for | Source |
|-------|----------|--------|
| `facebook/wav2vec2-lv-60-espeak-cv-ft` | Phoneme classification | HuggingFace |
| `openai/whisper-base` | WER computation | OpenAI |
| `nara_wpe` | WPE dereverberation | pip package |

**Best configuration** (`checkpoints/best_config.json`):
```json
{
  "K_VALUES_MID": {"V": 10, "P": 15, "F": 6, "N": 8},
  "K_VALUES_POST_MEDIUM": {
    "V_str": 13, "V_uns": 8, "VU": 4,
    "P_asp": 18, "P_una": 12,
    "F_vcd": 8,  "F_uvd": 6,
    "N": 8
  },
  "K_VALUES_POST_LARGE": {"V": 10, "VU": 4, "P": 15, "F": 6, "N": 8},
  "WPE_DELAY": 3,
  "WPE_ITERATIONS": 3,
  "RT60_REFERENCE": 0.6,
  "DISPATCH": {
    "small":  "standard_wpe_K10",
    "medium": "v3_9class_prosody",
    "large":  "v2_5class_prosody"
  }
}
```

---

## Test Set

📁 **Google Drive** (public access):  
`[https://drive.google.com/drive/folders/YOUR_LINK_HERE]`

Contains:
- `clean/` — 100 LibriSpeech test-clean utterances (16 kHz .wav)
- `reverb_small/` — same 100 files with RT60=0.3s reverberation
- `reverb_medium/` — same 100 files with RT60=0.6s reverberation  
- `reverb_large/` — same 100 files with RT60=0.9s reverberation

**To reproduce results:** place test set in `/content/librispeech/` and run from Cell 6 in `SAL_combined_final.py`.

---

## Key Results

| Metric | Standard WPE | Adaptive WPE (Large) | Improvement |
|--------|-------------|----------------------|-------------|
| PESQ ↑ | 1.5585 | 1.5674 | +0.57% |
| STOI ↑ | 0.9019 | 0.9030 | +0.12% |
| **WER ↓** | **0.1084** | **0.1052** | **−3.0%** |
| MCD-fricative ↓ | 0.5872 | 0.5717 | −2.6% |
| WMCD ↓ | 0.5792 | 0.5723 | −1.2% |

**Win rate: 13/13 metrics improved (Large Room)**

---

## Citation / Reference

If you use this code, please cite:
```
Phonetic-Aligned Adaptive WPE for Speech Dereverberation
CS/ECE Final Project, December 2026
GitHub: https://github.com/[username]/adaptive-wpe-dereverberation
```

Based on:
- Nakatani et al. (2010). "Speech Dereverberation Based on Variance-Normalized Delayed Linear Prediction." IEEE/ACM TASLP.
- Drude et al. (2018). "NARA-WPE: A Python Package for WPE Dereverberation." ITG.
