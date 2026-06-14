# Voice Dataset vs Parkinsons Reference Comparison

## Files compared

1. `parselmouth_dataset_normalized.csv` vs `parkinsons_normalized.csv`
2. `opensmile_dataset_normalized.csv` vs `parkinsons_normalized.csv`

All comparisons used the 22 shared numeric features and excluded `status` from distance/correlation calculations.

## Dataset sizes

| Dataset | Rows | Healthy/status 0 | Parkinson/status 1 |
|---|---:|---:|---:|
| Parselmouth voice | 81 | 41 | 40 |
| OpenSMILE voice | 81 | 41 | 40 |
| Parkinsons reference | 32 | 8 | 24 |

## Summary

| Comparison | Direction match | Delta correlation | HC centroid correct | PD centroid correct | Voice rows classified correctly by reference centroids |
|---|---:|---:|---|---|---:|
| Parselmouth vs reference | 3/22 = 13.64% | -0.8875 | No | Yes | 35/81 = 43.21% |
| OpenSMILE vs reference | 8/22 = 36.36% | -0.7737 | No | No | 30/81 = 37.04% |

## Interpretation

The datasets are not closely aligned with `parkinsons_normalized.csv` for Parkinson/status separation.

The strongest warning is that the PD-vs-HC direction of feature change is mostly opposite to the reference dataset. For Parselmouth, only `RPDE`, `spread2`, and `PPE` move in the same PD-vs-HC direction as the reference. For OpenSMILE, the matching features are `Jitter:DDP`, `MDVP:Shimmer`, `Shimmer:APQ3`, `Shimmer:APQ5`, `MDVP:APQ`, `Shimmer:DDA`, `spread1`, and `spread2`.

The centroid check also fails as a reference sanity test. If `parkinsons_normalized.csv` is used as the reference, many healthy voice samples are closer to the Parkinson reference centroid than the healthy reference centroid. This suggests the normalized voice datasets and the reference dataset are not on a compatible distribution for direct reference matching.

## Practical judgment

These voice datasets can still be useful for Parkinson detection work if you train and validate models within the same extracted dataset, using proper train/test splits or cross-validation.

They are not logically reliable as direct reference replacements for `parkinsons_normalized.csv` in the current form. The reference file is small, class-imbalanced, and appears to have been normalized on a different scale/process than the new voice datasets. Because of that, direct comparison or direct model transfer between these files would be risky.

## Generated outputs

- `parselmouth_vs_parkinsons_comparison.csv`
- `opensmile_vs_parkinsons_comparison.csv`
- `voice_vs_parkinsons_comparison_summary.json`
- `parselmouth_rows_classified_by_parkinsons_centroids.csv`
- `opensmile_rows_classified_by_parkinsons_centroids.csv`
