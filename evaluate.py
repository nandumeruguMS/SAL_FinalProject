"""
evaluate.py
===========
Evaluation script: compute all 13 metrics comparing enhanced audio
to a clean reference.

Usage
-----
python evaluate.py --clean    clean.wav \
                   --enhanced enhanced.wav

Metrics computed
----------------
  PESQ           Perceptual Evaluation of Speech Quality (wideband, higher=better)
  STOI           Short-Time Objective Intelligibility (higher=better)
  WER            Word Error Rate via Whisper ASR (lower=better)
  MCD-overall    Mean MFCC Distortion vs clean (lower=better)
  MCD-vowel      MCD on vowel frames only
  MCD-plosive    MCD on plosive frames only
  MCD-fricative  MCD on fricative frames only
  MCD-nasal      MCD on nasal frames only
  WMCD           Weighted MCD (P×1.5, F×1.3, N×1.2, V×1.0)
  SIM-v          Spectral cosine similarity on vowel frames (higher=better)
  SIM-p          Spectral cosine similarity on plosive frames
  SIM-f          Spectral cosine similarity on fricative frames
  SIM-n          Spectral cosine similarity on nasal frames
"""

import argparse
import numpy as np
import librosa
import soundfile as sf
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from pesq import pesq
from pystoi import stoi
from jiwer import wer
import whisper
import tempfile, os

# ── Constants ─────────────────────────────────────────────────
SAMPLE_RATE = 16000
N_FFT       = 512
HOP_LENGTH  = 256

# WPER weights (plosives most perceptually critical)
WPER_WEIGHTS = {"V": 1.0, "VU": 0.5, "N": 1.2, "F": 1.3, "P": 1.5}

PHONEME_CLASS_MAP = {
    "a":"V","e":"V","i":"V","o":"V","u":"V",
    "æ":"V","ə":"V","ɛ":"V","ɪ":"V","ʊ":"V","ɔ":"V","ʌ":"V","ɑ":"V",
    "p":"P","b":"P","t":"P","d":"P","k":"P","g":"P",
    "f":"F","v":"F","θ":"F","ð":"F","s":"F","z":"F","ʃ":"F","ʒ":"F","h":"F",
    "m":"N","n":"N","ŋ":"N",
    "l":"V","r":"V","w":"V","j":"V","ɹ":"V","sil":"V","sp":"V"," ":"V",
}

# ── Load models ───────────────────────────────────────────────
print("Loading models for evaluation...")
_device    = "cuda" if torch.cuda.is_available() else "cpu"
_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
_w2v       = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft").to(_device).eval()
_whisper   = whisper.load_model("base")
print(f"  wav2vec2 on {_device}, Whisper loaded")


# ── Phoneme frame classification ──────────────────────────────
def get_frame_classes(audio, n_frames):
    """
    Classify each STFT frame as V/P/F/N using wav2vec2 phoneme labels.
    Used to split MCD and SIM metrics per phoneme class.
    """
    inputs = _processor(audio, sampling_rate=SAMPLE_RATE,
                        return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = _w2v(inputs.input_values.to(_device)).logits
    ids    = torch.argmax(logits, dim=-1)
    phons  = _processor.batch_decode(ids)[0].strip().split()
    classes = []
    for p in phons:
        pc = p.strip()
        if pc in PHONEME_CLASS_MAP:        classes.append(PHONEME_CLASS_MAP[pc])
        elif pc and pc[0] in PHONEME_CLASS_MAP: classes.append(PHONEME_CLASS_MAP[pc[0]])
        else:                              classes.append("V")
    if not classes:
        return ["V"] * n_frames
    idx = np.round(np.linspace(0, len(classes)-1, n_frames)).astype(int)
    return [classes[i] for i in idx]


# ── Individual metric functions ───────────────────────────────
def compute_pesq(clean, enhanced):
    """PESQ wideband (1.0–4.5, higher is better)."""
    try:
        n = min(len(clean), len(enhanced))
        return float(pesq(SAMPLE_RATE, clean[:n], enhanced[:n], "wb"))
    except Exception as e:
        print(f"  PESQ error: {e}"); return None


def compute_stoi(clean, enhanced):
    """STOI (0–1, higher is better)."""
    try:
        n = min(len(clean), len(enhanced))
        return float(stoi(clean[:n], enhanced[:n], SAMPLE_RATE, extended=False))
    except Exception as e:
        print(f"  STOI error: {e}"); return None


def compute_wer(clean, enhanced):
    """
    Word Error Rate using Whisper ASR.
    Reference transcript comes from clean audio (no ground-truth text needed).
    Lower is better.
    """
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, clean, SAMPLE_RATE);    ref_path = f.name
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, enhanced, SAMPLE_RATE); hyp_path = f.name
        ref = _whisper.transcribe(ref_path, language="en")["text"].strip().lower()
        hyp = _whisper.transcribe(hyp_path, language="en")["text"].strip().lower()
        os.unlink(ref_path); os.unlink(hyp_path)
        if not ref or not hyp: return None
        return float(wer(ref, hyp))
    except Exception as e:
        print(f"  WER error: {e}"); return None


def get_mfcc(audio):
    """
    Extract normalized MFCCs (13 coefficients).
    Normalization per coefficient: subtract mean, divide by std.
    This makes MCD comparable across speakers.
    """
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=13,
                                  n_fft=N_FFT, hop_length=HOP_LENGTH)
    mfcc = (mfcc - mfcc.mean(axis=1, keepdims=True)) / \
           (mfcc.std(axis=1, keepdims=True) + 1e-8)
    return mfcc


def compute_mcd_overall(clean, enhanced):
    """
    Mean Absolute Error between clean and enhanced MFCCs (all frames).
    Lower = better spectral match.
    """
    try:
        mc = get_mfcc(clean); me = get_mfcc(enhanced)
        n  = min(mc.shape[1], me.shape[1])
        return float(np.mean(np.abs(mc[:, :n] - me[:, :n])))
    except: return None


def compute_mcd_class(clean, enhanced, frame_classes, target_cls):
    """
    MCD restricted to frames of a specific phoneme class.
    target_cls: 'V' | 'P' | 'F' | 'N'
    For 'V', also includes 'VU' frames (backward compatible).
    """
    try:
        mc = get_mfcc(clean); me = get_mfcc(enhanced)
        n  = min(mc.shape[1], me.shape[1], len(frame_classes))
        if target_cls == "V":
            idx = [i for i, c in enumerate(frame_classes[:n]) if c in ("V","VU")]
        else:
            idx = [i for i, c in enumerate(frame_classes[:n]) if c == target_cls]
        if not idx: return None
        dists = [float(np.mean(np.abs(mc[:, t] - me[:, t]))) for t in idx]
        return float(np.mean(dists))
    except: return None


def compute_wmcd(mcd_dict):
    """
    Weighted MCD: average MCD weighted by phoneme perceptual importance.
    Weights: P=1.5, F=1.3, N=1.2, V=1.0 (plosives most perceptually critical).
    """
    ws = wt = 0.0
    for cls, val in mcd_dict.items():
        w = WPER_WEIGHTS.get(cls, 1.0)
        if val is not None:
            ws += w * val; wt += w
    return float(ws / wt) if wt > 0 else None


def compute_sim_class(clean, enhanced, frame_classes, target_cls):
    """
    Spectral cosine similarity on frames of a specific phoneme class.
    Measures whether the spectral SHAPE is preserved (not just amplitude).
    Higher = better shape preservation (1.0 = perfect).
    """
    try:
        Sc = np.abs(librosa.stft(clean,    n_fft=N_FFT, hop_length=HOP_LENGTH))
        Se = np.abs(librosa.stft(enhanced, n_fft=N_FFT, hop_length=HOP_LENGTH))
        n  = min(Sc.shape[1], Se.shape[1], len(frame_classes))
        if target_cls == "V":
            idx = [i for i, c in enumerate(frame_classes[:n]) if c in ("V","VU")]
        else:
            idx = [i for i, c in enumerate(frame_classes[:n]) if c == target_cls]
        if not idx: return None
        sims = [float(np.dot(Sc[:, t], Se[:, t]) /
                      (np.linalg.norm(Sc[:, t]) * np.linalg.norm(Se[:, t]) + 1e-8))
                for t in idx]
        return float(np.mean(sims))
    except: return None


# ── Full evaluation ───────────────────────────────────────────
def evaluate(clean_path, enhanced_path):
    """
    Load two audio files and compute all 13 evaluation metrics.
    Returns a dict with all metric values.
    """
    # Load audio
    clean,    sr = librosa.load(clean_path,    sr=SAMPLE_RATE, mono=True)
    enhanced, _  = librosa.load(enhanced_path, sr=SAMPLE_RATE, mono=True)
    clean    = clean    / (np.max(np.abs(clean))    + 1e-8)
    enhanced = enhanced / (np.max(np.abs(enhanced)) + 1e-8)
    print(f"Clean:    {len(clean)/SAMPLE_RATE:.2f}s")
    print(f"Enhanced: {len(enhanced)/SAMPLE_RATE:.2f}s")

    # Get phoneme frame classes from clean audio
    stft_clean = librosa.stft(clean, n_fft=N_FFT, hop_length=HOP_LENGTH)
    n_frames   = stft_clean.shape[1]
    print("Getting phoneme frame classes...")
    fc = get_frame_classes(clean, n_frames)
    from collections import Counter
    print(f"  Frame distribution: {dict(Counter(fc))}")

    # Compute metrics
    results = {}

    print("Computing PESQ...")
    results["pesq"] = compute_pesq(clean, enhanced)

    print("Computing STOI...")
    results["stoi"] = compute_stoi(clean, enhanced)

    print("Computing WER (Whisper ASR — takes ~1-2 min)...")
    results["wer"]  = compute_wer(clean, enhanced)

    print("Computing MCD metrics...")
    results["mcd_overall"]  = compute_mcd_overall(clean, enhanced)
    mcd_dict = {cls: compute_mcd_class(clean, enhanced, fc, cls)
                for cls in ["V", "P", "F", "N"]}
    results["mcd_vowel"]     = mcd_dict["V"]
    results["mcd_plosive"]   = mcd_dict["P"]
    results["mcd_fricative"] = mcd_dict["F"]
    results["mcd_nasal"]     = mcd_dict["N"]
    results["wmcd"]          = compute_wmcd(mcd_dict)

    print("Computing spectral similarity...")
    for cls, key in [("V","sim_v"),("P","sim_p"),("F","sim_f"),("N","sim_n")]:
        results[key] = compute_sim_class(clean, enhanced, fc, cls)

    return results


# ── Pretty print ──────────────────────────────────────────────
def print_results(results):
    higher_better = {"pesq","stoi","sim_v","sim_p","sim_f","sim_n"}
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"{'Metric':<18} {'Value':>10}  Direction")
    print("-"*42)
    for m, v in results.items():
        direction = "(higher=better)" if m in higher_better else "(lower=better)"
        val_str   = f"{v:.4f}" if v is not None else "N/A"
        print(f"{m:<18} {val_str:>10}  {direction}")
    print("="*50)


# ── CLI ───────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate enhanced audio against clean reference — 13 metrics")
    parser.add_argument("--clean",    required=True, help="Clean reference .wav file")
    parser.add_argument("--enhanced", required=True, help="Enhanced (dereverberated) .wav file")
    parser.add_argument("--json",     default=None,
                        help="Optional: save results to a JSON file")
    args = parser.parse_args()

    print(f"\n=== Evaluation ===")
    print(f"Clean:    {args.clean}")
    print(f"Enhanced: {args.enhanced}")

    results = evaluate(args.clean, args.enhanced)
    print_results(results)

    if args.json:
        import json
        with open(args.json, "w") as f:
            json.dump({k: (float(v) if v is not None else None)
                       for k, v in results.items()}, f, indent=2)
        print(f"\nResults saved to: {args.json}")
