"""
Step 2: Extract acoustic features from HC_AH and PD_AH voice recordings.
Uses:
  - Parselmouth (Praat): F0, jitter, shimmer, HNR, formants, voice break fraction
  - OpenSmile eGeMAPSv02: 88 standardised speech features
  - Librosa: MFCCs (1-13), spectral centroid, bandwidth, rolloff, ZCR, RMS energy
"""
import os
import warnings
import traceback

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call
import opensmile
import librosa
import soundfile as sf

warnings.filterwarnings("ignore")

# ── paths ──────────────────────────────────────────────────────────────────────
HC_DIR   = os.path.join("HC_AH", "HC_AH")
PD_DIR   = os.path.join("PD_AH", "PD_AH")
DEMO_XLS = "Demographics_age_sex.xlsx"

# ── load demographics ──────────────────────────────────────────────────────────
demo = pd.read_excel(DEMO_XLS)
# Build lookup: sample_id (no .wav) -> row
demo_lookup = {row["Sample ID"]: row for _, row in demo.iterrows()}

# ── build file list ────────────────────────────────────────────────────────────
file_records = []
for fname in os.listdir(HC_DIR):
    if fname.endswith(".wav"):
        sid = fname.replace(".wav", "")
        file_records.append({"path": os.path.join(HC_DIR, fname), "sample_id": sid})
for fname in os.listdir(PD_DIR):
    if fname.endswith(".wav"):
        sid = fname.replace(".wav", "")
        file_records.append({"path": os.path.join(PD_DIR, fname), "sample_id": sid})

print(f"Found {len(file_records)} audio files total.")

# ── OpenSmile setup ────────────────────────────────────────────────────────────
smile = opensmile.Smile(
    feature_set=opensmile.FeatureSet.eGeMAPSv02,
    feature_level=opensmile.FeatureLevel.Functionals,
)

# ── Parselmouth helpers ────────────────────────────────────────────────────────
PITCH_FLOOR = 75.0
PITCH_CEIL  = 600.0

def extract_parselmouth(wav_path):
    snd = parselmouth.Sound(wav_path)
    dur = snd.duration
    feats = {}

    # ── F0 / pitch ────────────────────────────────────────────────────────────
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEIL)
    f0_vals = pitch.selected_array["frequency"]
    voiced  = f0_vals[f0_vals > 0]

    feats["praat_F0_mean"]   = float(np.mean(voiced))   if len(voiced) > 0 else np.nan
    feats["praat_F0_std"]    = float(np.std(voiced))    if len(voiced) > 0 else np.nan
    feats["praat_F0_min"]    = float(np.min(voiced))    if len(voiced) > 0 else np.nan
    feats["praat_F0_max"]    = float(np.max(voiced))    if len(voiced) > 0 else np.nan
    feats["praat_F0_range"]  = feats["praat_F0_max"] - feats["praat_F0_min"] if len(voiced) > 1 else np.nan
    feats["praat_voiced_fraction"] = len(voiced) / max(len(f0_vals), 1)

    # ── HNR (harmonics-to-noise ratio) ───────────────────────────────────────
    harm = snd.to_harmonicity()
    hnr_vals = harm.values[0]
    hnr_voiced = hnr_vals[hnr_vals > -200]
    feats["praat_HNR_mean"] = float(np.mean(hnr_voiced)) if len(hnr_voiced) > 0 else np.nan
    feats["praat_HNR_std"]  = float(np.std(hnr_voiced))  if len(hnr_voiced) > 0 else np.nan

    # ── Jitter, Shimmer & NHR — parsed from Voice Report ─────────────────────
    pp = call(snd, "To PointProcess (periodic, cc)", PITCH_FLOOR, PITCH_CEIL)

    # Default all to NaN; voice report overwrites on success
    vr_keys = [
        "praat_jitter_local", "praat_jitter_local_abs", "praat_jitter_rap",
        "praat_jitter_ppq5", "praat_jitter_ddp",
        "praat_shimmer_local", "praat_shimmer_local_dB",
        "praat_shimmer_apq3", "praat_shimmer_apq5",
        "praat_shimmer_apq11", "praat_shimmer_dda",
        "praat_NHR_mean", "praat_unvoiced_fraction",
        "praat_voice_breaks", "praat_voice_break_degree",
        "praat_num_pulses", "praat_num_periods",
        "praat_mean_period", "praat_std_period",
    ]
    for k in vr_keys:
        feats[k] = np.nan

    def _pct(s):
        # "0.414%   (2 / 370)" -> 0.00414
        return float(s.strip().split("%")[0].strip()) / 100.0

    def _val(s):
        # "31.350E-6 seconds" -> 3.135e-8  |  "0.339 dB" -> 0.339  |  "19.962 dB" -> 19.962
        return float(s.strip().split()[0])

    try:
        vr = call([snd, pitch, pp], "Voice report", 0, 0, PITCH_FLOOR, PITCH_CEIL, 1.3, 1.6, 0.03, 0.45)
        for line in vr.split("\n"):
            line = line.strip()
            if ":" not in line:
                continue
            key, _, val = line.partition(":")
            key = key.strip()
            val = val.strip()
            try:
                if key == "Jitter (local)":           feats["praat_jitter_local"]      = _pct(val)
                elif key == "Jitter (local, absolute)": feats["praat_jitter_local_abs"] = _val(val)
                elif key == "Jitter (rap)":            feats["praat_jitter_rap"]        = _pct(val)
                elif key == "Jitter (ppq5)":           feats["praat_jitter_ppq5"]       = _pct(val)
                elif key == "Jitter (ddp)":            feats["praat_jitter_ddp"]        = _pct(val)
                elif key == "Shimmer (local)":         feats["praat_shimmer_local"]     = _pct(val)
                elif key == "Shimmer (local, dB)":     feats["praat_shimmer_local_dB"]  = _val(val)
                elif key == "Shimmer (apq3)":          feats["praat_shimmer_apq3"]      = _pct(val)
                elif key == "Shimmer (apq5)":          feats["praat_shimmer_apq5"]      = _pct(val)
                elif key == "Shimmer (apq11)":         feats["praat_shimmer_apq11"]     = _pct(val)
                elif key == "Shimmer (dda)":           feats["praat_shimmer_dda"]       = _pct(val)
                elif key == "Mean noise-to-harmonics ratio": feats["praat_NHR_mean"]   = _val(val)
                elif key == "Fraction of locally unvoiced frames": feats["praat_unvoiced_fraction"] = _pct(val)
                elif key == "Number of voice breaks":  feats["praat_voice_breaks"]      = _val(val)
                elif key == "Degree of voice breaks":  feats["praat_voice_break_degree"]= _pct(val)
                elif key == "Number of pulses":        feats["praat_num_pulses"]        = _val(val)
                elif key == "Number of periods":       feats["praat_num_periods"]       = _val(val)
                elif key == "Mean period":             feats["praat_mean_period"]       = _val(val)
                elif key == "Standard deviation of period": feats["praat_std_period"]   = _val(val)
            except (ValueError, IndexError):
                pass
    except Exception:
        pass

    # ── Formants (F1–F3) ─────────────────────────────────────────────────────
    formants = call(snd, "To Formant (burg)", 0, 5, 5500, 0.025, 50)
    n_frames = call(formants, "Get number of frames")
    f1_vals, f2_vals, f3_vals = [], [], []
    for i in range(1, n_frames + 1):
        t = call(formants, "Get time from frame number", i)
        f1 = call(formants, "Get value at time", 1, t, "Hertz", "Linear")
        f2 = call(formants, "Get value at time", 2, t, "Hertz", "Linear")
        f3 = call(formants, "Get value at time", 3, t, "Hertz", "Linear")
        if not (f1 != f1): f1_vals.append(f1)  # NaN check
        if not (f2 != f2): f2_vals.append(f2)
        if not (f3 != f3): f3_vals.append(f3)

    feats["praat_F1_mean"] = float(np.mean(f1_vals)) if f1_vals else np.nan
    feats["praat_F1_std"]  = float(np.std(f1_vals))  if f1_vals else np.nan
    feats["praat_F2_mean"] = float(np.mean(f2_vals)) if f2_vals else np.nan
    feats["praat_F2_std"]  = float(np.std(f2_vals))  if f2_vals else np.nan
    feats["praat_F3_mean"] = float(np.mean(f3_vals)) if f3_vals else np.nan
    feats["praat_F3_std"]  = float(np.std(f3_vals))  if f3_vals else np.nan

    # ── Intensity ─────────────────────────────────────────────────────────────
    intensity = snd.to_intensity()
    int_vals  = intensity.values[0]
    int_valid = int_vals[np.isfinite(int_vals)]
    feats["praat_intensity_mean"] = float(np.mean(int_valid)) if len(int_valid) > 0 else np.nan
    feats["praat_intensity_std"]  = float(np.std(int_valid))  if len(int_valid) > 0 else np.nan

    return feats


def extract_librosa(wav_path):
    y, sr = librosa.load(wav_path, sr=None, mono=True)
    feats = {}

    # MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for i in range(13):
        feats[f"librosa_mfcc{i+1}_mean"] = float(np.mean(mfccs[i]))
        feats[f"librosa_mfcc{i+1}_std"]  = float(np.std(mfccs[i]))

    # Spectral features
    sc  = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    sb  = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    sr_ = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    sf_ = librosa.feature.spectral_flatness(y=y)[0]
    # n_bands=4 keeps max freq = 200*2^4=3200 Hz, safe for 8 kHz (Nyquist 4000 Hz)
    n_bands_safe = min(4, int(np.log2((sr / 2) / 200)) )
    sc_c = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=max(1, n_bands_safe))

    feats["librosa_spec_centroid_mean"]   = float(np.mean(sc))
    feats["librosa_spec_centroid_std"]    = float(np.std(sc))
    feats["librosa_spec_bandwidth_mean"]  = float(np.mean(sb))
    feats["librosa_spec_bandwidth_std"]   = float(np.std(sb))
    feats["librosa_spec_rolloff_mean"]    = float(np.mean(sr_))
    feats["librosa_spec_rolloff_std"]     = float(np.std(sr_))
    feats["librosa_spec_flatness_mean"]   = float(np.mean(sf_))
    feats["librosa_spec_flatness_std"]    = float(np.std(sf_))
    feats["librosa_spec_contrast_mean"]   = float(np.mean(sc_c))
    feats["librosa_spec_contrast_std"]    = float(np.std(sc_c))

    # Zero crossing rate & RMS energy
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    rms = librosa.feature.rms(y=y)[0]
    feats["librosa_zcr_mean"]   = float(np.mean(zcr))
    feats["librosa_zcr_std"]    = float(np.std(zcr))
    feats["librosa_rms_mean"]   = float(np.mean(rms))
    feats["librosa_rms_std"]    = float(np.std(rms))

    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    feats["librosa_chroma_mean"] = float(np.mean(chroma))
    feats["librosa_chroma_std"]  = float(np.std(chroma))

    # Mel spectrogram summary
    mel = librosa.feature.melspectrogram(y=y, sr=sr)
    mel_db = librosa.power_to_db(mel)
    feats["librosa_mel_mean"] = float(np.mean(mel_db))
    feats["librosa_mel_std"]  = float(np.std(mel_db))

    # Tonnetz
    try:
        tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
        feats["librosa_tonnetz_mean"] = float(np.mean(tonnetz))
        feats["librosa_tonnetz_std"]  = float(np.std(tonnetz))
    except Exception:
        feats["librosa_tonnetz_mean"] = np.nan
        feats["librosa_tonnetz_std"]  = np.nan

    return feats


# ── main extraction loop ───────────────────────────────────────────────────────
all_rows = []
failed   = []

for idx, rec in enumerate(file_records):
    wav_path  = rec["path"]
    sample_id = rec["sample_id"]
    print(f"[{idx+1}/{len(file_records)}] {sample_id}", end=" ... ", flush=True)

    row = {"sample_id": sample_id}

    # demographics
    if sample_id in demo_lookup:
        d = demo_lookup[sample_id]
        row["label"] = d["Label"]
        row["age"]   = d["Age"]
        row["sex"]   = d["Sex"]
    else:
        row["label"] = "unknown"
        row["age"]   = np.nan
        row["sex"]   = "unknown"

    try:
        # Parselmouth
        pfeats = extract_parselmouth(wav_path)
        row.update(pfeats)

        # OpenSmile eGeMAPSv02
        odf = smile.process_file(wav_path)
        for col in odf.columns:
            row[f"egemaps_{col}"] = float(odf[col].iloc[0])

        # Librosa
        lfeats = extract_librosa(wav_path)
        row.update(lfeats)

        print("OK")
    except Exception as e:
        print(f"FAILED: {e}")
        traceback.print_exc()
        failed.append(sample_id)

    all_rows.append(row)

# ── save raw extracted features ────────────────────────────────────────────────
raw_df = pd.DataFrame(all_rows)
raw_path = "voice_features_raw.csv"
raw_df.to_csv(raw_path, index=False)

print(f"\nExtracted {len(raw_df)} rows, {len(raw_df.columns)} columns.")
print(f"Failed files ({len(failed)}): {failed}")
print(f"Saved -> {raw_path}")
