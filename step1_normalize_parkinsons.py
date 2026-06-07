"""
Step 1: Normalize okay - parkinsons.csv
Each numeric column is scaled to [0, 1] using min-max normalization.
'name' and 'status' columns are preserved as-is.
"""
import pandas as pd
import numpy as np

df = pd.read_csv("okay - parkinsons.csv")
print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
print("Original stats (spread1 has negatives — min-max used for all):\n")

# Numeric columns excluding the target label 'status'
numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != "status"]

df_norm = df.copy()
scaler_info = []

for col in numeric_cols:
    col_min = df[col].min()
    col_max = df[col].max()
    rng = col_max - col_min
    if rng > 0:
        df_norm[col] = (df[col] - col_min) / rng
    else:
        df_norm[col] = 0.0  # constant column
    scaler_info.append({
        "feature": col,
        "original_min": round(col_min, 6),
        "original_max": round(col_max, 6),
        "normalized_min": round(df_norm[col].min(), 6),
        "normalized_max": round(df_norm[col].max(), 6),
    })

info_df = pd.DataFrame(scaler_info)
print(info_df.to_string(index=False))

# Verify all normalized values are in [0, 1]
out_of_range = []
for col in numeric_cols:
    if df_norm[col].min() < -1e-9 or df_norm[col].max() > 1 + 1e-9:
        out_of_range.append(col)

if out_of_range:
    print(f"\nWARNING: columns out of range: {out_of_range}")
else:
    print("\nAll numeric columns are within [0, 1].")

out_path = "parkinsons_normalized.csv"
df_norm.to_csv(out_path, index=False)
print(f"\nSaved → {out_path}  ({len(df_norm)} rows x {len(df_norm.columns)} cols)")
