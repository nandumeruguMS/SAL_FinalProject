"""
inference.py
============
Inference script: enhance a single reverberant audio file using
Phonetic-Aligned Adaptive WPE (room-specific dispatch).

Usage
-----
python inference.py --input  reverberant.wav \
                    --output enhanced.wav \
                    --room   large \
                    --rt60   0.9

Supported --room values:  small | medium | large
  small  (RT60=0.3s) → Standard WPE K=10
  medium (RT60=0.6s) → V3: 9-class allophone + layer-9 wav2vec2 + dual-stream
  large  (RT60=0.9s) → V2: 5-class safe prosody + speaking rate
"""

import argparse
import os
import numpy as np
import librosa
import soundfile as sf
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from nara_wpe.wpe import wpe
from collections import Counter

# ── Constants ─────────────────────────────────────────────────
SAMPLE_RATE = 16000
N_FFT       = 512
HOP_LENGTH  = 256
WPE_DELAY   = 3
WPE_ITER    = 3

# K values for each room-specific model
K_VALUES_V2 = {"V": 10, "VU": 4, "N": 8, "F": 6, "P": 15}
K_VALUES_V3 = {
    "V_str": 13, "V_uns": 8, "VU": 4,
    "P_asp": 18, "P_una": 12,
    "F_vcd": 8,  "F_uvd": 6,
    "N": 8,
}

PHONEME_CLASS_MAP = {
    "a":"V","e":"V","i":"V","o":"V","u":"V",
    "æ":"V","ə":"V","ɛ":"V","ɪ":"V","ʊ":"V","ɔ":"V","ʌ":"V","ɑ":"V",
    "ɜ":"V","ɐ":"V","aɪ":"V","aʊ":"V","eɪ":"V","oʊ":"V","ɔɪ":"V",
    "iː":"V","uː":"V","ɑː":"V","ɔː":"V","ɜː":"V",
    "p":"P","b":"P","t":"P","d":"P","k":"P","g":"P","ʔ":"P",
    "tʃ":"P","dʒ":"P",
    "f":"F","v":"F","θ":"F","ð":"F","s":"F","z":"F",
    "ʃ":"F","ʒ":"F","h":"F","x":"F","ʁ":"F","ç":"F",
    "m":"N","n":"N","ŋ":"N","ɲ":"N",
    "l":"V","r":"V","w":"V","j":"V","ɹ":"V","ɾ":"V","ʍ":"V",
    "sil":"V","sp":"V","spn":"V"," ":"V",
    "ɚ":"V","ɫ":"V","ᵻ":"V",
}

# ── Load models once ──────────────────────────────────────────
print("Loading models...")
_device = "cuda" if torch.cuda.is_available() else "cpu"
_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
_model_v2  = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft").to(_device).eval()
print(f"  wav2vec2 loaded on {_device}")


# ── Helper: get phoneme labels ────────────────────────────────
def get_phoneme_labels(audio, use_layer9=False):
    """
    Run wav2vec2 on audio and return IPA phoneme list.
    use_layer9=True uses layer-9 hidden states (more phonetically stable,
    used for the medium-room V3 model).
    """
    inputs = _processor(audio, sampling_rate=SAMPLE_RATE,
                        return_tensors="pt", padding=True)
    with torch.no_grad():
        if use_layer9:
            outputs = _model_v2(inputs.input_values.to(_device),
                                output_hidden_states=True)
            logits  = _model_v2.lm_head(outputs.hidden_states[9])
        else:
            logits  = _model_v2(inputs.input_values.to(_device)).logits
    ids = torch.argmax(logits, dim=-1)
    return _processor.batch_decode(ids)[0].strip().split()


def phonemes_to_classes(phonemes):
    """Map IPA phoneme symbols to coarse V/P/F/N classes."""
    result = []
    for p in phonemes:
        p_clean = p.strip()
        if p_clean in PHONEME_CLASS_MAP:
            result.append(PHONEME_CLASS_MAP[p_clean])
        elif p_clean and p_clean[0] in PHONEME_CLASS_MAP:
            result.append(PHONEME_CLASS_MAP[p_clean[0]])
        else:
            result.append("V")
    return result


def align_to_frames(classes, n_frames):
    """Stretch/compress class list to match STFT frame count."""
    if not classes:
        return ["V"] * n_frames
    idx = np.round(np.linspace(0, len(classes)-1, n_frames)).astype(int)
    return [classes[i] for i in idx]


# ── Prosody helpers ───────────────────────────────────────────
def get_voicing(audio, n_frames):
    """librosa.pyin → voiced/unvoiced flag per STFT frame."""
    f0, voiced, _ = librosa.pyin(audio,
                                  fmin=librosa.note_to_hz('C2'),
                                  fmax=librosa.note_to_hz('C7'),
                                  sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    voiced = np.array(voiced, dtype=bool)
    idx = np.round(np.linspace(0, len(voiced)-1, n_frames)).astype(int)
    return voiced[idx]


def get_energy(audio, n_frames):
    """Normalized RMS energy per STFT frame (0.0–1.0)."""
    rms = librosa.feature.rms(y=audio, frame_length=N_FFT,
                               hop_length=HOP_LENGTH)[0]
    rms_norm = rms / (np.max(rms) + 1e-8)
    idx = np.round(np.linspace(0, len(rms_norm)-1, n_frames)).astype(int)
    return rms_norm[idx]


def get_f0(audio, n_frames):
    """F0 in Hz per STFT frame (0.0 = unvoiced)."""
    f0, _, _ = librosa.pyin(audio, fmin=65.0, fmax=500.0,
                             sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    f0 = np.nan_to_num(f0, nan=0.0)
    idx = np.round(np.linspace(0, len(f0)-1, n_frames)).astype(int)
    return f0[idx]


# ── Frame class computation ───────────────────────────────────
def get_frame_classes_v2(audio, n_frames):
    """
    V2 model (5-class): V / VU / P / F / N  + speaking-rate lookahead.
    Used for large room (RT60=0.9s).
    VU = V-class + unvoiced + energy < 5% (triple-condition guard).
    """
    phonemes   = get_phoneme_labels(audio, use_layer9=False)
    base_cls   = align_to_frames(phonemes_to_classes(phonemes), n_frames)
    voiced     = get_voicing(audio, n_frames)
    energy     = get_energy(audio, n_frames)

    frame_cls  = []
    for t in range(n_frames):
        if base_cls[t] == "V" and not voiced[t] and energy[t] < 0.05:
            frame_cls.append("VU")     # silence → K=4
        else:
            frame_cls.append(base_cls[t])

    # Speaking rate → blend lookahead
    dur    = len(audio) / SAMPLE_RATE
    ph_s   = len(phonemes) / max(dur, 0.1)
    lah    = 1 if ph_s > 18 else (2 if ph_s > 12 else 4)
    return frame_cls, lah


def get_frame_classes_v3(audio, n_frames):
    """
    V3 model (9-class): V_str/V_uns/VU/P_asp/P_una/F_vcd/F_uvd/N.
    Uses wav2vec2 layer-9 hidden states for phonetic stability.
    Used for medium room (RT60=0.6s).
    """
    phonemes   = get_phoneme_labels(audio, use_layer9=True)
    base_cls   = align_to_frames(phonemes_to_classes(phonemes), n_frames)
    voiced     = get_voicing(audio, n_frames)
    energy     = get_energy(audio, n_frames)
    f0         = get_f0(audio, n_frames)

    # VU guard
    coarse = []
    for t in range(n_frames):
        if base_cls[t] == "V" and not voiced[t] and energy[t] < 0.05:
            coarse.append("VU")
        else:
            coarse.append(base_cls[t])

    # Allophone splits
    refined = []
    for t in range(n_frames):
        cls = coarse[t]
        if cls == "VU":
            refined.append("VU")
        elif cls == "V":
            refined.append("V_str" if (energy[t] > 0.35 and f0[t] > 0) else "V_uns")
        elif cls == "P":
            refined.append("P_una" if (t > 0 and f0[t-1] > 0) else "P_asp")
        elif cls == "F":
            refined.append("F_vcd" if f0[t] > 0 else "F_uvd")
        else:
            refined.append(cls)

    dur   = len(audio) / SAMPLE_RATE
    ph_s  = len(phonemes) / max(dur, 0.1)
    lah   = 1 if ph_s > 18 else (2 if ph_s > 12 else 4)
    return refined, lah, energy, f0


# ── WPE runner ────────────────────────────────────────────────
def run_wpe(audio, K):
    """Run nara_wpe with given filter order K."""
    Y    = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    Y_in = np.transpose(Y[:, :, np.newaxis], (0, 2, 1))
    try:
        Z_out = wpe(Y_in, taps=K, delay=WPE_DELAY, iterations=WPE_ITER)
        Z = Z_out[:, 0, :]
    except Exception:
        Z = Y
    out = librosa.istft(Z, hop_length=HOP_LENGTH, length=len(audio))
    return (out / (np.max(np.abs(out)) + 1e-8)).astype(np.float32)


# ── Main enhancement function ─────────────────────────────────
def enhance_audio(audio, sr=SAMPLE_RATE, room_name="large", rt60=None):
    """
    Enhance a reverberant audio signal using room-specific adaptive WPE.

    Parameters
    ----------
    audio      : np.ndarray  reverberant audio (float32, 16kHz)
    sr         : int         sample rate (must be 16000)
    room_name  : str         'small' | 'medium' | 'large'
    rt60       : float       room RT60 in seconds (inferred from room_name if None)

    Returns
    -------
    enhanced : np.ndarray  dereverberated audio (float32, same length as input)
    """
    # RT60 defaults
    rt60_map = {"small": 0.3, "medium": 0.6, "large": 0.9}
    if rt60 is None:
        rt60 = rt60_map.get(room_name, 0.9)

    # Resample if needed
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

    # Normalize
    audio = audio / (np.max(np.abs(audio)) + 1e-8)

    # Small room → standard WPE K=10 (adaptive not needed)
    if room_name == "small":
        print("  Small room → Standard WPE K=10")
        return run_wpe(audio, K=10)

    # Get STFT frame count for alignment
    stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    n_frames = stft.shape[1]
    n_freq   = stft.shape[0]

    if room_name == "large":
        # V2 model: 5-class + prosody
        print("  Large room → V2 (5-class safe prosody)")
        frame_cls, blend_lah = get_frame_classes_v2(audio, n_frames)
        k_vals   = K_VALUES_V2
        energy   = None
        f0       = None

    else:  # medium
        # V3 model: 9-class + allophone + layer-9
        print("  Medium room → V3 (9-class allophone + layer-9)")
        frame_cls, blend_lah, energy, f0 = get_frame_classes_v3(audio, n_frames)
        k_vals = K_VALUES_V3

    print(f"  Frame class distribution: {dict(Counter(frame_cls))}")
    print(f"  blend_lookahead = {blend_lah} frames")

    # RT60-adaptive K scaling: K_final = round(K_base × RT60 / 0.6)
    scale = rt60 / 0.6
    k_adaptive = {cls: max(2, round(kb * scale)) for cls, kb in k_vals.items()}
    unique_ks  = sorted(set(k_adaptive.values()))
    print(f"  Unique K values: {unique_ks}")

    # Run WPE once per unique K
    wpe_outputs = {}
    for K in unique_ks:
        print(f"  Running WPE K={K}...")
        Y    = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
        Y_in = np.transpose(Y[:, :, np.newaxis], (0, 2, 1))
        try:
            Z_out = wpe(Y_in, taps=K, delay=WPE_DELAY, iterations=WPE_ITER)
            wpe_outputs[K] = Z_out[:, 0, :]
        except Exception as e:
            print(f"    WPE K={K} error: {e}")
            wpe_outputs[K] = Y

    # Build blend weights: 70/20/7/3% from optimal → next
    raw_w = [0.03, 0.07, 0.20, 0.70]
    def make_weights(ks, opt_k):
        ks_s  = sorted(ks)
        opt_i = ks_s.index(opt_k) if opt_k in ks_s else len(ks_s)-1
        w = {k: raw_w[min(abs(j-opt_i), 3)] for j, k in enumerate(ks_s)}
        total = sum(w.values())
        return {k: v/total for k, v in w.items()}

    BLEND = {cls: make_weights(unique_ks, k_adaptive[cls]) for cls in k_adaptive}

    # Dual-stream K fusion (for V3/medium room with energy + F0)
    def get_fused_k(cls, t):
        K_phon = k_adaptive[cls]
        if energy is not None and f0 is not None:
            e = float(energy[t]) if t < len(energy) else 0.5
            f = float(f0[t])     if t < len(f0)     else 0.0
            if e > 0.5 and f > 0:
                K_pros = min(K_phon + 2, 25)
            elif e < 0.08:
                K_pros = max(K_phon - 2, 2)
            else:
                K_pros = K_phon
            return max(2, round(0.75 * K_phon + 0.25 * K_pros))
        return K_phon

    # Frame-by-frame blending with speaking-rate cross-fade
    Z_blended = np.zeros_like(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH))
    for t in range(n_frames):
        cls = frame_cls[t] if t < len(frame_cls) else "V"
        fused_k   = get_fused_k(cls, t)
        nearest_k = min(unique_ks, key=lambda k: abs(k - fused_k))
        weights   = make_weights(unique_ks, nearest_k)

        # Speaking-rate boundary cross-fade
        if blend_lah > 0 and t + blend_lah < n_frames:
            future = frame_cls[t + blend_lah]
            if future != cls:
                w_next  = BLEND.get(future, weights)
                alpha   = 0.75
                weights = {k: alpha*weights[k] + (1-alpha)*w_next[k] for k in weights}

        frame = np.zeros(n_freq, dtype=complex)
        for K, w in weights.items():
            frame += w * wpe_outputs[K][:, t]
        Z_blended[:, t] = frame

    enhanced = librosa.istft(Z_blended, hop_length=HOP_LENGTH, length=len(audio))
    enhanced = enhanced / (np.max(np.abs(enhanced)) + 1e-8)
    return enhanced.astype(np.float32)


# ── CLI ───────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Adaptive WPE inference — enhance a single audio file")
    parser.add_argument("--input",  required=True, help="Input reverberant .wav file")
    parser.add_argument("--output", required=True, help="Output enhanced .wav file")
    parser.add_argument("--room",   default="large",
                        choices=["small", "medium", "large"],
                        help="Room condition (default: large)")
    parser.add_argument("--rt60",   type=float, default=None,
                        help="Room RT60 in seconds (default: inferred from --room)")
    args = parser.parse_args()

    print(f"\n=== Adaptive WPE Inference ===")
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print(f"Room:   {args.room}  RT60={args.rt60 or 'auto'}")

    # Load audio
    audio, sr = librosa.load(args.input, sr=SAMPLE_RATE, mono=True)
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
    print(f"Loaded: {len(audio)/SAMPLE_RATE:.2f}s at {sr}Hz")

    # Enhance
    enhanced = enhance_audio(audio, sr=SAMPLE_RATE,
                              room_name=args.room, rt60=args.rt60)

    # Save
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    sf.write(args.output, enhanced, SAMPLE_RATE)
    print(f"\nSaved: {args.output}")
    print("Done.")
