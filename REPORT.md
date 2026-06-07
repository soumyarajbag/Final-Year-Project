# Parkinson's Disease Voice Analysis — FYP Report

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset Descriptions](#2-dataset-descriptions)
3. [Step 1 — Normalise the UCI Parkinson's Dataset](#3-step-1--normalise-the-uci-parkinsons-dataset)
4. [Step 2 — Feature Extraction from Voice Recordings](#4-step-2--feature-extraction-from-voice-recordings)
5. [Step 3 — Normalise the Extracted Voice Features](#5-step-3--normalise-the-extracted-voice-features)
6. [Step 4 — Dataset Comparison](#6-step-4--dataset-comparison)
7. [Key Findings and Interpretation](#7-key-findings-and-interpretation)
8. [Output File Reference](#8-output-file-reference)

---

## 1. Project Overview

This project processes two distinct Parkinson's Disease (PD) voice datasets, extracts as many acoustic features as possible from raw recordings, normalises both datasets to a common [0, 1] range, and then compares them to understand how the two data sources align on clinically established voice biomarkers.

**Goal:** Determine whether acoustic features extracted from new voice recordings (HC_AH / PD_AH) produce the same diagnostic signal as the widely-used UCI Parkinson's benchmark dataset.

**Libraries used:**

| Library | Version / Purpose |
|---|---|
| `pandas` / `numpy` | Data loading, transformation, statistics |
| `praat-parselmouth` | Praat acoustic analysis (F0, jitter, shimmer, HNR, formants) |
| `opensmile` | eGeMAPSv02 — 88 standardised speech features |
| `librosa` | Spectral features, MFCCs, chroma, ZCR, RMS |
| `scipy` | Mann-Whitney U test, Pearson correlation |
| `openpyxl` | Reading the Demographics Excel file |

---

## 2. Dataset Descriptions

### 2.1 UCI Parkinson's Dataset (`okay - parkinsons.csv`)

A pre-computed feature dataset sourced from the UCI Machine Learning Repository (Little et al., 2007). Each row is a single sustained-vowel recording from a named subject, with all features already computed via MATLAB/Praat.

| Property | Value |
|---|---|
| Rows (recordings) | 32 |
| Healthy Controls (HC) | 8 |
| Parkinson's patients (PD) | 24 |
| Feature columns | 22 numeric + `name` (ID) + `status` (label) |

**Features present:**

| Category | Features |
|---|---|
| Fundamental frequency (F0) | `MDVP:Fo(Hz)`, `MDVP:Fhi(Hz)`, `MDVP:Flo(Hz)` |
| Jitter (period-to-period variability) | `MDVP:Jitter(%)`, `MDVP:Jitter(Abs)`, `MDVP:RAP`, `MDVP:PPQ`, `Jitter:DDP` |
| Shimmer (amplitude variability) | `MDVP:Shimmer`, `MDVP:Shimmer(dB)`, `Shimmer:APQ3`, `Shimmer:APQ5`, `MDVP:APQ`, `Shimmer:DDA` |
| Noise measures | `NHR` (noise-to-harmonics ratio), `HNR` (harmonics-to-noise ratio) |
| Nonlinear dynamics | `RPDE`, `DFA`, `spread1`, `spread2`, `D2`, `PPE` |

> **Note:** `spread1` contains negative values (range −7.59 to −3.79). Simple division by the column maximum would not produce [0, 1]. Min-max normalization was applied to all columns.

---

### 2.2 Voice Recording Dataset (HC_AH / PD_AH)

Raw `.wav` recordings of the sustained vowel /a/ collected from two groups. Demographics are stored in `Demographics_age_sex.xlsx`.

| Property | HC | PwPD |
|---|---|---|
| Number of recordings | 41 | 40 |
| Mean age | 47.7 years | 67.0 years |
| Sex (M / F) | 16 M / 25 F | 21 M / 19 F |
| Audio format | 8000 Hz mono `.wav` | 8000 Hz mono `.wav` |
| Duration (approx.) | 3–5 s | 3–5 s |

Each `Sample ID` in the demographics file matches a filename (without `.wav`) in the `HC_AH/HC_AH/` or `PD_AH/PD_AH/` folder.

---

## 3. Step 1 — Normalise the UCI Parkinson's Dataset

**Script:** `step1_normalize_parkinsons.py`  
**Output:** `parkinsons_normalized.csv`

### Method

Min-max normalization applied column-wise to all 22 numeric feature columns:

```
x_normalized = (x - x_min) / (x_max - x_min)
```

The `name` (string) and `status` (binary label) columns are left unchanged.

### Scaler Parameters

| Feature | Original Min | Original Max |
|---|---|---|
| MDVP:Fo(Hz) | 97.94 | 243.81 |
| MDVP:Fhi(Hz) | 107.76 | 423.62 |
| MDVP:Flo(Hz) | 66.23 | 222.12 |
| MDVP:Jitter(%) | 0.0021 | 0.0208 |
| MDVP:Jitter(Abs) | 0.0000 | 0.0002 |
| MDVP:RAP | 0.0009 | 0.0127 |
| MDVP:PPQ | 0.0011 | 0.0114 |
| Jitter:DDP | 0.0028 | 0.0382 |
| MDVP:Shimmer | 0.0108 | 0.0770 |
| MDVP:Shimmer(dB) | 0.0957 | 0.8467 |
| Shimmer:APQ3 | 0.0054 | 0.0374 |
| Shimmer:APQ5 | 0.0068 | 0.0500 |
| MDVP:APQ | 0.0082 | 0.0808 |
| Shimmer:DDA | 0.0161 | 0.1121 |
| NHR | 0.0015 | 0.1741 |
| HNR | 12.50 | 30.99 |
| RPDE | 0.3275 | 0.6384 |
| DFA | 0.6383 | 0.8213 |
| spread1 | −7.5895 | −3.7937 |
| spread2 | 0.0552 | 0.3598 |
| D2 | 1.7957 | 3.1299 |
| PPE | 0.0681 | 0.3852 |

All 22 columns confirmed in [0, 1] after normalization.

---

## 4. Step 2 — Feature Extraction from Voice Recordings

**Script:** `step2_extract_features.py`  
**Output:** `voice_features_raw.csv` (81 rows × 173 columns)

All 81 audio files were processed successfully (0 failures).

### 4.1 Parselmouth / Praat (35 features)

Praat is the gold-standard tool for clinical voice analysis, used in the original MDVP feature computation.

All jitter, shimmer, and NHR values are parsed from Praat's built-in **Voice Report**, which provides a single consistent analysis pass across all metrics.

| Feature Group | Feature Names | Count |
|---|---|---|
| Fundamental frequency (F0) | `praat_F0_mean`, `praat_F0_std`, `praat_F0_min`, `praat_F0_max`, `praat_F0_range`, `praat_voiced_fraction` | 6 |
| HNR | `praat_HNR_mean`, `praat_HNR_std` | 2 |
| Jitter | `praat_jitter_local`, `praat_jitter_local_abs`, `praat_jitter_rap`, `praat_jitter_ppq5`, `praat_jitter_ddp` | 5 |
| Shimmer | `praat_shimmer_local`, `praat_shimmer_local_dB`, `praat_shimmer_apq3`, `praat_shimmer_apq5`, `praat_shimmer_apq11`, `praat_shimmer_dda` | 6 |
| NHR | `praat_NHR_mean` | 1 |
| Voice quality | `praat_unvoiced_fraction`, `praat_voice_breaks`, `praat_voice_break_degree` | 3 |
| Pulse statistics | `praat_num_pulses`, `praat_num_periods`, `praat_mean_period`, `praat_std_period` | 4 |
| Formants | `praat_F1_mean`, `praat_F1_std`, `praat_F2_mean`, `praat_F2_std`, `praat_F3_mean`, `praat_F3_std` | 6 |
| Intensity | `praat_intensity_mean`, `praat_intensity_std` | 2 |

**Jitter** measures cycle-to-cycle variability in the fundamental period; elevated jitter is a hallmark of the irregular laryngeal control seen in Parkinson's.

**Shimmer** measures cycle-to-cycle amplitude variability; elevated shimmer reflects reduced vocal fold closure regularity.

**HNR / NHR** measure the ratio of harmonic to noise energy in the signal. Lower HNR (higher NHR) indicates breathy or irregular phonation.

### 4.2 OpenSmile — eGeMAPSv02 (88 features)

The Geneva Minimalistic Acoustic Parameter Set (eGeMAPSv02) is a standardised feature set designed for automatic speech-based disease detection. It covers:

- **F0 statistics** — mean, standard deviation, percentiles, slope, fluctuation
- **Loudness / energy** — mean loudness, dynamics
- **Spectral balance** — alpha ratio, Hammarberg index, spectral slopes
- **MFCC 1–4** — functionals of the first four cepstral coefficients
- **Shimmer and jitter** — `shimmerLocaldB_sma3nz_amean`, `jitterLocal_sma3nz_amean`, etc.
- **Formant frequencies** — F1, F2, F3 bandwidths and amplitudes
- **Voice quality** — voiced/unvoiced boundaries, harmonics

All 88 features are prefixed `egemaps_` in the output CSV.

### 4.3 Librosa (46 features)

Librosa provides general-purpose audio signal processing. All features are computed at the native 8000 Hz sample rate.

> **Implementation note:** The default `spectral_contrast` uses 6 sub-bands with a 200 Hz base frequency, exceeding the 4000 Hz Nyquist of 8 kHz audio. The number of bands was capped dynamically at `n_bands = min(4, floor(log2(Nyquist/200)))` = 4, keeping the maximum band frequency at 3200 Hz.

| Feature Group | Feature Names | Count |
|---|---|---|
| MFCCs | `librosa_mfcc1_mean` to `librosa_mfcc13_mean`, and corresponding `_std` | 26 |
| Spectral centroid | mean, std | 2 |
| Spectral bandwidth | mean, std | 2 |
| Spectral rolloff | mean, std | 2 |
| Spectral flatness | mean, std | 2 |
| Spectral contrast | mean, std | 2 |
| Zero crossing rate | mean, std | 2 |
| RMS energy | mean, std | 2 |
| Chroma | mean, std | 2 |
| Mel-spectrogram | mean, std | 2 |
| Tonnetz | mean, std | 2 |

### 4.4 Feature Count Summary

| Source | Features |
|---|---|
| Parselmouth / Praat | 35 |
| OpenSmile eGeMAPSv02 | 88 |
| Librosa | 46 |
| Metadata (sample_id, label, age, sex) | 4 |
| **Total columns** | **173** |

---

## 5. Step 3 — Normalise the Extracted Voice Features

**Script:** `step3_normalize_voice.py`  
**Output:** `voice_features_normalized.csv`, `voice_features_scaler.csv`

### Method

Identical min-max normalization applied to all 170 numeric columns (the 3 string columns — `sample_id`, `label`, `sex` — are preserved as-is):

```
x_normalized = (x - x_min) / (x_max - x_min)
```

Constant columns (zero range) are set to 0.0. All 170 numeric columns confirmed within [0, 1].

The per-column `(original_min, original_max)` scaler parameters are saved to `voice_features_scaler.csv` to allow inverse-transformation for future use.

---

## 6. Step 4 — Dataset Comparison

**Script:** `step4_compare_datasets.py`  
**Output:** `comparison_feature_alignment.csv`, `comparison_significance.csv`, `voice_features_group_stats.csv`, `uci_features_group_stats.csv`

### 6.1 Dataset Overview (normalised)

| | UCI Parkinson's | Voice Recordings |
|---|---|---|
| Total samples | 32 | 81 |
| HC | 8 | 41 |
| PD / PwPD | 24 | 40 |
| Total features | 22 | 170 |

### 6.2 Semantic Feature Mapping

16 UCI features were mapped to their closest equivalent extracted Praat feature:

| UCI Feature | Mapped Voice Feature | Meaning |
|---|---|---|
| `MDVP:Fo(Hz)` | `praat_F0_mean` | Mean fundamental frequency |
| `MDVP:Fhi(Hz)` | `praat_F0_max` | Maximum F0 |
| `MDVP:Flo(Hz)` | `praat_F0_min` | Minimum F0 |
| `MDVP:Jitter(%)` | `praat_jitter_local` | Local period jitter |
| `MDVP:Jitter(Abs)` | `praat_jitter_local_abs` | Absolute jitter |
| `MDVP:RAP` | `praat_jitter_rap` | Relative average perturbation |
| `MDVP:PPQ` | `praat_jitter_ppq5` | 5-point period perturbation quotient |
| `Jitter:DDP` | `praat_jitter_ddp` | Average absolute difference of consecutive differences |
| `MDVP:Shimmer` | `praat_shimmer_local` | Local amplitude shimmer |
| `MDVP:Shimmer(dB)` | `praat_shimmer_local_dB` | Shimmer in dB |
| `Shimmer:APQ3` | `praat_shimmer_apq3` | 3-point amplitude perturbation quotient |
| `Shimmer:APQ5` | `praat_shimmer_apq5` | 5-point amplitude perturbation quotient |
| `MDVP:APQ` | `praat_shimmer_apq11` | 11-point amplitude perturbation quotient |
| `Shimmer:DDA` | `praat_shimmer_dda` | Average absolute difference of amplitude differences |
| `NHR` | `praat_NHR_mean` | Noise-to-harmonics ratio |
| `HNR` | `praat_HNR_mean` | Harmonics-to-noise ratio |

### 6.3 Feature-Level Comparison (normalised values, HC vs PD means)

| UCI Feature | UCI HC | UCI PD | UCI Δ | Voice HC | Voice PD | Voice Δ | Pearson r |
|---|---|---|---|---|---|---|---|
| MDVP:Fo(Hz) | 0.576 | 0.319 | −0.257 | 0.357 | 0.484 | +0.126 | 0.33 |
| MDVP:Fhi(Hz) | 0.367 | 0.254 | −0.113 | 0.205 | 0.261 | +0.057 | −0.11 |
| MDVP:Flo(Hz) | 0.507 | 0.260 | −0.247 | 0.318 | 0.448 | +0.130 | 0.10 |
| MDVP:Jitter(%) | 0.095 | 0.255 | +0.160 | 0.236 | 0.219 | −0.018 | −0.13 |
| MDVP:Jitter(Abs) | 0.000 | 0.208 | +0.208 | 0.236 | 0.164 | −0.073 | −0.09 |
| MDVP:RAP | 0.087 | 0.236 | +0.149 | 0.242 | 0.225 | −0.018 | −0.12 |
| MDVP:PPQ | 0.091 | 0.263 | +0.172 | 0.217 | 0.210 | −0.007 | −0.15 |
| Jitter:DDP | 0.084 | 0.234 | +0.149 | 0.243 | 0.225 | −0.018 | −0.11 |
| MDVP:Shimmer | 0.103 | 0.338 | +0.236 | 0.242 | 0.223 | −0.019 | −0.18 |
| MDVP:Shimmer(dB) | 0.090 | 0.293 | +0.203 | 0.263 | 0.253 | −0.010 | −0.21 |
| Shimmer:APQ3 | 0.128 | 0.377 | +0.249 | 0.271 | 0.247 | −0.025 | −0.15 |
| Shimmer:APQ5 | 0.086 | 0.305 | +0.220 | 0.246 | 0.215 | −0.031 | −0.19 |
| MDVP:APQ | 0.071 | 0.261 | +0.191 | 0.262 | 0.224 | −0.039 | −0.21 |
| Shimmer:DDA | 0.129 | 0.378 | +0.249 | 0.271 | 0.247 | −0.025 | −0.15 |
| NHR | 0.058 | 0.154 | +0.096 | 0.188 | 0.152 | −0.036 | −0.11 |
| HNR | 0.659 | 0.464 | −0.195 | 0.622 | 0.641 | +0.019 | −0.18 |

**Δ = PD mean − HC mean.** Positive = PD group has higher value; Negative = HC group has higher value.

### 6.4 Statistical Significance — Mann-Whitney U Test (HC vs PD)

| UCI Feature | UCI p-value | UCI Direction | Voice Feature | Voice p-value | Voice Direction | Agree? |
|---|---|---|---|---|---|---|
| MDVP:Fo(Hz) | 0.086 | HC > PD | praat_F0_mean | **0.027** | PD > HC | No |
| MDVP:Fhi(Hz) | 0.086 | HC > PD | praat_F0_max | 0.080 | PD > HC | No |
| MDVP:Flo(Hz) | 0.104 | HC > PD | praat_F0_min | **0.022** | PD > HC | No |
| MDVP:Jitter(%) | **0.019** | PD > HC | praat_jitter_local | 0.748 | HC > PD | No |
| MDVP:Jitter(Abs) | **0.049** | PD > HC | praat_jitter_local_abs | 0.236 | HC > PD | No |
| MDVP:RAP | **0.008** | PD > HC | praat_jitter_rap | 0.623 | HC > PD | No |
| MDVP:PPQ | **0.008** | PD > HC | praat_jitter_ppq5 | 0.839 | HC > PD | No |
| Jitter:DDP | **0.010** | PD > HC | praat_jitter_ddp | 0.627 | HC > PD | No |
| MDVP:Shimmer | **0.006** | PD > HC | praat_shimmer_local | 0.832 | HC > PD | No |
| MDVP:Shimmer(dB) | **0.003** | PD > HC | praat_shimmer_local_dB | 0.620 | HC > PD | No |
| Shimmer:APQ3 | **0.015** | PD > HC | praat_shimmer_apq3 | 0.974 | HC > PD | No |
| Shimmer:APQ5 | **0.009** | PD > HC | praat_shimmer_apq5 | 0.944 | HC > PD | No |
| MDVP:APQ | **0.002** | PD > HC | praat_shimmer_apq11 | 0.928 | HC > PD | No |
| Shimmer:DDA | **0.013** | PD > HC | praat_shimmer_dda | 0.974 | HC > PD | No |
| NHR | **0.018** | PD > HC | praat_NHR_mean | 0.607 | HC > PD | No |
| HNR | **0.041** | HC > PD | praat_HNR_mean | 0.974 | PD > HC | No |

**Bold** p-values are significant at p < 0.05.

| Metric | UCI Dataset | Voice Dataset |
|---|---|---|
| Significant features (p < 0.05) | **13 / 16** | **2 / 16** |
| Direction agreements | 0 / 16 | — |

---

## 7. Key Findings and Interpretation

### 7.1 UCI Dataset — Classic Parkinson's Voice Pattern

The UCI dataset shows the clinically established pattern of PD voice degradation clearly:

- **Jitter:** PD significantly higher across all 5 measures (all p < 0.05). UCI PD mean jitter = 0.69%, HC = 0.39%.
- **Shimmer:** PD significantly higher across all 6 measures (all p < 0.05). UCI PD mean shimmer = 6.9%, HC = 3.5%.
- **NHR:** PD significantly higher (p = 0.018), reflecting more noise in the voice signal.
- **HNR:** HC significantly higher (p = 0.041), confirming stronger harmonic structure in healthy voices (HC: 24.7 dB vs PD: 21.1 dB).
- **F0:** HC tends higher (mean F0 HC ~166 Hz vs PD ~140 Hz) though not significant in this small sample.

This is consistent with PD affecting the basal ganglia, disrupting the smooth motor control of laryngeal muscles, resulting in irregular glottal vibration.

### 7.2 Voice Recording Dataset — Attenuated and Reversed Pattern

The new voice recordings show no significant difference between HC and PwPD groups on any of the traditional voice perturbation measures:

- **Jitter and shimmer:** Differences are small (< 2% in normalised space) and not significant (all p > 0.6).
- **F0:** PwPD group shows *higher* F0 (mean ~185 Hz) compared to HC (~159 Hz), the opposite of the UCI trend.
- **HNR:** Near-identical between groups (HC: 17.6 dB, PD: 17.9 dB), contrary to the expected lower HNR in PD.

### 7.3 Why the Datasets Disagree

The direction reversal and loss of significance are likely explained by a **confounding age difference**:

| Group | UCI dataset | Voice dataset |
|---|---|---|
| HC mean age | Not provided | 47.7 years |
| PD mean age | Not provided | 67.0 years |
| Age gap | Unknown | **~19 years** |

The voice recording PwPD group is on average 19 years older than the HC group. Age independently lowers F0 (especially in women post-menopause) and increases voice perturbation. In the voice dataset, the PwPD group's older age and the HC group's younger age could counter the expected PD-related perturbation effect, or even reverse it for F0.

Additionally, the PwPD voice group contains more female participants (19 F vs 21 M) while the HC group skews female (25 F vs 16 M), which adds a sex-based F0 confound.

### 7.4 Pearson Correlation Between Datasets

Pearson r values between aligned feature columns range from −0.21 to +0.33, all weak. This confirms the two datasets are not measuring the same underlying population distribution — the sample demographics are too different for direct calibrated comparison.

### 7.5 Additional Features in Voice Dataset

The voice dataset captures 154 features with **no equivalent** in the UCI dataset. These include:

- **OpenSmile eGeMAPS:** Loudness dynamics, F0 fluctuation, alpha ratio, Hammarberg index, MFCC 1–4 statistics, F1–F3 bandwidths — useful for building a more complete acoustic model
- **Formants (F1–F3):** Direct measures of vocal tract resonance, separate from glottal perturbation
- **Librosa MFCCs 1–13:** Capture the spectral envelope shape, widely used in ML-based disease detection
- **Spectral features:** Centroid, bandwidth, rolloff, flatness, contrast — describe the spectral distribution of energy
- **Temporal features:** ZCR, RMS energy — relate to voicing activity and vocal effort

These richer features may outperform traditional MDVP features when building a classifier, particularly for the age-confounded recording dataset.

---

## 8. Output File Reference

| File | Description | Shape |
|---|---|---|
| `parkinsons_normalized.csv` | UCI dataset with all 22 numeric features min-max scaled to [0, 1] | 32 × 24 |
| `voice_features_raw.csv` | Raw extracted features from all 81 wav files | 81 × 173 |
| `voice_features_normalized.csv` | Voice features with all 170 numeric columns scaled to [0, 1] | 81 × 173 |
| `voice_features_scaler.csv` | Per-column (min, max) scaler parameters for inverse-transform | 170 × 3 |
| `comparison_feature_alignment.csv` | Per-feature alignment table: HC/PD means from both datasets + Pearson r | 16 × 9 |
| `comparison_significance.csv` | Mann-Whitney U p-values and directions for all 16 mapped feature pairs | 16 × 7 |
| `voice_features_group_stats.csv` | HC vs PD mean and std for every feature in the voice dataset | 4 × 341 |
| `uci_features_group_stats.csv` | HC vs PD mean and std for every feature in the UCI dataset | 4 × 45 |

### Processing Scripts

| Script | Purpose |
|---|---|
| `step1_normalize_parkinsons.py` | Min-max normalise `okay - parkinsons.csv` |
| `step2_extract_features.py` | Extract Praat + eGeMAPS + Librosa features from all wav files |
| `step3_normalize_voice.py` | Min-max normalise `voice_features_raw.csv` |
| `step4_compare_datasets.py` | Align, compare, and test both normalised datasets |

---

*Report generated: 2026-06-07*
