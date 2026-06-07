"""
Step 3: Normalize the extracted voice features to [0, 1] range.
Non-numeric columns (sample_id, label, sex) are preserved.
Min-max normalization is applied column-wise to all numeric features.
"""
import pandas as pd
import numpy as np

df = pd.read_csv("voice_features_raw.csv")
print(f"Loaded {len(df)} rows, {len(df.columns)} columns")

# Columns to skip normalization
skip_cols = {"sample_id", "label", "sex"}
numeric_cols = [c for c in df.select_dtypes(include="number").columns if c not in skip_cols]

df_norm = df.copy()
scaler_rows = []

for col in numeric_cols:
    col_min = df[col].min()
    col_max = df[col].max()
    rng = col_max - col_min
    if rng > 1e-12:
        df_norm[col] = (df[col] - col_min) / rng
    else:
        df_norm[col] = 0.0
    scaler_rows.append({
        "feature": col,
        "original_min": round(col_min, 6),
        "original_max": round(col_max, 6),
    })

# Verify
out_of_range = [
    c for c in numeric_cols
    if df_norm[c].min() < -1e-9 or df_norm[c].max() > 1 + 1e-9
]
if out_of_range:
    print(f"WARNING: out of range after normalization: {out_of_range}")
else:
    print(f"All {len(numeric_cols)} numeric columns normalised to [0, 1].")

out_path = "voice_features_normalized.csv"
df_norm.to_csv(out_path, index=False)
print(f"Saved -> {out_path}  ({len(df_norm)} rows x {len(df_norm.columns)} cols)")

# Save scaler parameters for reference
scaler_df = pd.DataFrame(scaler_rows)
scaler_df.to_csv("voice_features_scaler.csv", index=False)
print("Saved scaler parameters -> voice_features_scaler.csv")
