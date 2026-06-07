"""
Step 4: Compare the two normalised datasets.

Dataset A: parkinsons_normalized.csv  (UCI Parkinson's dataset, 32 samples)
Dataset B: voice_features_normalized.csv  (extracted from HC_AH / PD_AH wav files, 81 samples)

Comparisons performed:
  1. Feature overlap — which features exist in both (by semantic mapping)
  2. Group statistics (HC vs PD) per dataset on overlapping features
  3. Correlation between aligned feature pairs
  4. Inter-dataset comparison summary saved as CSVs
"""
import pandas as pd
import numpy as np
from scipy import stats

# ── load datasets ──────────────────────────────────────────────────────────────
uci = pd.read_csv("parkinsons_normalized.csv")
voi = pd.read_csv("voice_features_normalized.csv")

# Standardise label columns
uci["group"] = uci["status"].map({1: "PD", 0: "HC"})
voi["group"] = voi["label"].map({"HC": "HC", "PwPD": "PD"}).fillna(voi["label"])

print("=== DATASET OVERVIEW ===")
print(f"UCI Parkinson's  : {len(uci)} rows, {len(uci.columns)} cols | {dict(uci['group'].value_counts())}")
print(f"Voice Recordings : {len(voi)} rows, {len(voi.columns)} cols | {dict(voi['group'].value_counts())}")

# ── semantic feature mapping ───────────────────────────────────────────────────
# UCI column  ->  best matching Voice column
FEATURE_MAP = {
    "MDVP:Fo(Hz)":        "praat_F0_mean",
    "MDVP:Fhi(Hz)":       "praat_F0_max",
    "MDVP:Flo(Hz)":       "praat_F0_min",
    "MDVP:Jitter(%)":     "praat_jitter_local",
    "MDVP:Jitter(Abs)":   "praat_jitter_local_abs",
    "MDVP:RAP":           "praat_jitter_rap",
    "MDVP:PPQ":           "praat_jitter_ppq5",
    "Jitter:DDP":         "praat_jitter_ddp",
    "MDVP:Shimmer":       "praat_shimmer_local",
    "MDVP:Shimmer(dB)":   "praat_shimmer_local_dB",
    "Shimmer:APQ3":       "praat_shimmer_apq3",
    "Shimmer:APQ5":       "praat_shimmer_apq5",
    "MDVP:APQ":           "praat_shimmer_apq11",
    "Shimmer:DDA":        "praat_shimmer_dda",
    "NHR":                "praat_NHR_mean",
    "HNR":                "praat_HNR_mean",
}

# ── helper: group stats ────────────────────────────────────────────────────────
def group_stats(df, col, group_col="group"):
    result = {}
    for grp, sub in df.groupby(group_col):
        vals = sub[col].dropna()
        result[grp] = {
            "n":    len(vals),
            "mean": round(vals.mean(), 4),
            "std":  round(vals.std(),  4),
            "med":  round(vals.median(), 4),
        }
    return result


# ── 1. Per-feature comparison table ───────────────────────────────────────────
print("\n=== FEATURE-LEVEL COMPARISON (normalised values) ===")
print(f"{'UCI feature':<22} {'Voice feature':<30} {'UCI HC mean':>12} {'UCI PD mean':>12} "
      f"{'Voi HC mean':>12} {'Voi PD mean':>12} {'Pearson r':>10}")
print("-" * 115)

comparison_rows = []

for uci_col, voi_col in FEATURE_MAP.items():
    if uci_col not in uci.columns or voi_col not in voi.columns:
        continue

    u_stats = group_stats(uci, uci_col)
    v_stats = group_stats(voi, voi_col)

    u_hc_mean = u_stats.get("HC", {}).get("mean", np.nan)
    u_pd_mean = u_stats.get("PD", {}).get("mean", np.nan)
    v_hc_mean = v_stats.get("HC", {}).get("mean", np.nan)
    v_pd_mean = v_stats.get("PD", {}).get("mean", np.nan)

    # Pearson correlation between the two feature columns (pooled samples, same position ignored)
    u_vals = uci[uci_col].dropna().values
    v_vals = voi[voi_col].dropna().values
    min_n  = min(len(u_vals), len(v_vals))
    if min_n > 3:
        r, p = stats.pearsonr(u_vals[:min_n], v_vals[:min_n])
    else:
        r, p = np.nan, np.nan

    print(f"{uci_col:<22} {voi_col:<30} {u_hc_mean:>12} {u_pd_mean:>12} "
          f"{v_hc_mean:>12} {v_pd_mean:>12} {r:>10.4f}")

    comparison_rows.append({
        "uci_feature":   uci_col,
        "voice_feature": voi_col,
        "uci_HC_mean":   u_hc_mean,
        "uci_PD_mean":   u_pd_mean,
        "uci_PD_HC_diff": round(u_pd_mean - u_hc_mean, 4) if not (np.isnan(u_pd_mean) or np.isnan(u_hc_mean)) else np.nan,
        "voice_HC_mean": v_hc_mean,
        "voice_PD_mean": v_pd_mean,
        "voice_PD_HC_diff": round(v_pd_mean - v_hc_mean, 4) if not (np.isnan(v_pd_mean) or np.isnan(v_hc_mean)) else np.nan,
        "pearson_r":     round(r, 4) if not np.isnan(r) else np.nan,
    })

comp_df = pd.DataFrame(comparison_rows)
comp_df.to_csv("comparison_feature_alignment.csv", index=False)
print("\nSaved -> comparison_feature_alignment.csv")


# ── 2. Mann-Whitney U test on overlapping features (HC vs PD) ────────────────
print("\n=== STATISTICAL SIGNIFICANCE (Mann-Whitney U, HC vs PD) ===")
print(f"{'UCI feature':<22} {'UCI p-val':>12} {'Voice feature':<30} {'Voice p-val':>12} {'Direction match':>16}")
print("-" * 98)

sig_rows = []
for uci_col, voi_col in FEATURE_MAP.items():
    if uci_col not in uci.columns or voi_col not in voi.columns:
        continue

    u_hc = uci[uci["group"] == "HC"][uci_col].dropna()
    u_pd = uci[uci["group"] == "PD"][uci_col].dropna()
    v_hc = voi[voi["group"] == "HC"][voi_col].dropna()
    v_pd = voi[voi["group"] == "PD"][voi_col].dropna()

    u_p = stats.mannwhitneyu(u_hc, u_pd, alternative="two-sided").pvalue if len(u_hc) > 1 and len(u_pd) > 1 else np.nan
    v_p = stats.mannwhitneyu(v_hc, v_pd, alternative="two-sided").pvalue if len(v_hc) > 1 and len(v_pd) > 1 else np.nan

    # Direction: does PD > HC in both datasets?
    u_dir = "PD>HC" if u_pd.mean() > u_hc.mean() else "HC>PD"
    v_dir = "PD>HC" if v_pd.mean() > v_hc.mean() else "HC>PD"
    match = "YES" if u_dir == v_dir else "NO"

    print(f"{uci_col:<22} {u_p:>12.4f} {voi_col:<30} {v_p:>12.4f} {match:>16}  ({u_dir} / {v_dir})")

    sig_rows.append({
        "uci_feature":   uci_col,
        "uci_p_value":   round(u_p, 6)  if not np.isnan(u_p) else np.nan,
        "uci_direction": u_dir,
        "voice_feature": voi_col,
        "voice_p_value": round(v_p, 6)  if not np.isnan(v_p) else np.nan,
        "voice_direction": v_dir,
        "direction_match": match,
    })

sig_df = pd.DataFrame(sig_rows)
sig_df.to_csv("comparison_significance.csv", index=False)
print("\nSaved -> comparison_significance.csv")


# ── 3. Summary statistics per dataset per group ───────────────────────────────
print("\n=== VOICE DATASET — ALL FEATURES GROUP STATS ===")
voi_numeric = voi.select_dtypes(include="number").columns.tolist()
voi_grp_stats = voi.groupby("group")[voi_numeric].agg(["mean", "std"])
voi_grp_stats.to_csv("voice_features_group_stats.csv")
print("Saved -> voice_features_group_stats.csv")

uci_numeric = [c for c in uci.select_dtypes(include="number").columns if c not in ("status",)]
uci_grp_stats = uci.groupby("group")[uci_numeric].agg(["mean", "std"])
uci_grp_stats.to_csv("uci_features_group_stats.csv")
print("Saved -> uci_features_group_stats.csv")


# ── 4. Overall agreement summary ─────────────────────────────────────────────
print("\n=== SUMMARY ===")
direction_matches = sig_df["direction_match"].value_counts().to_dict()
sig_uci   = (sig_df["uci_p_value"]   < 0.05).sum()
sig_voice = (sig_df["voice_p_value"] < 0.05).sum()
print(f"Features compared : {len(sig_df)}")
print(f"Direction matches (HC/PD ordering): {direction_matches}")
print(f"UCI features significant at p<0.05: {sig_uci}/{len(sig_df)}")
print(f"Voice features significant at p<0.05: {sig_voice}/{len(sig_df)}")
print("\nDone. Output files:")
print("  parkinsons_normalized.csv")
print("  voice_features_normalized.csv")
print("  comparison_feature_alignment.csv")
print("  comparison_significance.csv")
print("  voice_features_group_stats.csv")
print("  uci_features_group_stats.csv")
