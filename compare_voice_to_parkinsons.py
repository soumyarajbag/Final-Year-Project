from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import euclidean
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, wasserstein_distance


REFERENCE = Path("parkinsons_normalized.csv")
COMPARISONS = {
    "parselmouth": Path("parselmouth_dataset_normalized.csv"),
    "opensmile": Path("opensmile_dataset_normalized.csv"),
}
STATUS_COLUMN = "status"


def cohen_d(pos: pd.Series, neg: pd.Series) -> float:
    pos = pos.astype(float).dropna()
    neg = neg.astype(float).dropna()
    if len(pos) < 2 or len(neg) < 2:
        return np.nan
    pooled = np.sqrt(((len(pos) - 1) * pos.var(ddof=1) + (len(neg) - 1) * neg.var(ddof=1)) / (len(pos) + len(neg) - 2))
    if pooled == 0:
        return 0.0
    return float((pos.mean() - neg.mean()) / pooled)


def auc_from_scores(pos: pd.Series, neg: pd.Series) -> float:
    pos = pos.astype(float).dropna()
    neg = neg.astype(float).dropna()
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    stat = mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(stat / (len(pos) * len(neg)))


def safe_corr(a: pd.Series, b: pd.Series, method: str) -> float:
    a = a.astype(float)
    b = b.astype(float)
    mask = a.notna() & b.notna()
    if mask.sum() < 2 or a[mask].nunique() < 2 or b[mask].nunique() < 2:
        return np.nan
    if method == "pearson":
        return float(pearsonr(a[mask], b[mask]).statistic)
    return float(spearmanr(a[mask], b[mask]).statistic)


def compare(source_name: str, source: pd.DataFrame, reference: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict]:
    rows = []
    for feature in features:
        src_hc = source.loc[source[STATUS_COLUMN] == 0, feature]
        src_pd = source.loc[source[STATUS_COLUMN] == 1, feature]
        ref_hc = reference.loc[reference[STATUS_COLUMN] == 0, feature]
        ref_pd = reference.loc[reference[STATUS_COLUMN] == 1, feature]

        src_delta = float(src_pd.mean() - src_hc.mean())
        ref_delta = float(ref_pd.mean() - ref_hc.mean())
        rows.append(
            {
                "feature": feature,
                "source_hc_mean": float(src_hc.mean()),
                "source_pd_mean": float(src_pd.mean()),
                "reference_hc_mean": float(ref_hc.mean()),
                "reference_pd_mean": float(ref_pd.mean()),
                "source_pd_minus_hc": src_delta,
                "reference_pd_minus_hc": ref_delta,
                "direction_match": bool(np.sign(src_delta) == np.sign(ref_delta)) if src_delta != 0 and ref_delta != 0 else False,
                "source_cohen_d": cohen_d(src_pd, src_hc),
                "reference_cohen_d": cohen_d(ref_pd, ref_hc),
                "source_auc_pd_gt_hc": auc_from_scores(src_pd, src_hc),
                "reference_auc_pd_gt_hc": auc_from_scores(ref_pd, ref_hc),
                "hc_wasserstein_distance": float(wasserstein_distance(src_hc, ref_hc)),
                "pd_wasserstein_distance": float(wasserstein_distance(src_pd, ref_pd)),
            }
        )

    detail = pd.DataFrame(rows)
    src_means = source.groupby(STATUS_COLUMN)[features].mean()
    ref_means = reference.groupby(STATUS_COLUMN)[features].mean()
    src_delta_vector = src_means.loc[1] - src_means.loc[0]
    ref_delta_vector = ref_means.loc[1] - ref_means.loc[0]

    src_hc_to_ref_hc = euclidean(src_means.loc[0], ref_means.loc[0])
    src_hc_to_ref_pd = euclidean(src_means.loc[0], ref_means.loc[1])
    src_pd_to_ref_hc = euclidean(src_means.loc[1], ref_means.loc[0])
    src_pd_to_ref_pd = euclidean(src_means.loc[1], ref_means.loc[1])

    summary = {
        "source": source_name,
        "source_rows": int(len(source)),
        "reference_rows": int(len(reference)),
        "source_status_counts": {str(k): int(v) for k, v in source[STATUS_COLUMN].value_counts().sort_index().items()},
        "reference_status_counts": {str(k): int(v) for k, v in reference[STATUS_COLUMN].value_counts().sort_index().items()},
        "shared_feature_count": len(features),
        "direction_matches": int(detail["direction_match"].sum()),
        "direction_match_rate": float(detail["direction_match"].mean()),
        "mean_abs_hc_distance_by_feature": float(detail["hc_wasserstein_distance"].mean()),
        "mean_abs_pd_distance_by_feature": float(detail["pd_wasserstein_distance"].mean()),
        "hc_mean_vector_pearson": safe_corr(src_means.loc[0], ref_means.loc[0], "pearson"),
        "pd_mean_vector_pearson": safe_corr(src_means.loc[1], ref_means.loc[1], "pearson"),
        "delta_vector_pearson": safe_corr(src_delta_vector, ref_delta_vector, "pearson"),
        "delta_vector_spearman": safe_corr(src_delta_vector, ref_delta_vector, "spearman"),
        "source_hc_distance_to_reference_hc": float(src_hc_to_ref_hc),
        "source_hc_distance_to_reference_pd": float(src_hc_to_ref_pd),
        "source_pd_distance_to_reference_hc": float(src_pd_to_ref_hc),
        "source_pd_distance_to_reference_pd": float(src_pd_to_ref_pd),
        "hc_centroid_closer_to_correct_reference_class": bool(src_hc_to_ref_hc < src_hc_to_ref_pd),
        "pd_centroid_closer_to_correct_reference_class": bool(src_pd_to_ref_pd < src_pd_to_ref_hc),
        "strong_source_features_abs_d_ge_0_5": detail.loc[detail["source_cohen_d"].abs() >= 0.5, "feature"].tolist(),
        "matching_direction_features": detail.loc[detail["direction_match"], "feature"].tolist(),
    }
    return detail, summary


def main() -> None:
    reference = pd.read_csv(REFERENCE)
    summaries = []

    for source_name, source_path in COMPARISONS.items():
        source = pd.read_csv(source_path)
        features = [
            column
            for column in source.columns
            if column != STATUS_COLUMN and column in reference.columns and pd.api.types.is_numeric_dtype(source[column])
        ]
        detail, summary = compare(source_name, source, reference, features)
        detail.to_csv(f"{source_name}_vs_parkinsons_comparison.csv", index=False)
        summaries.append(summary)

    Path("voice_vs_parkinsons_comparison_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    for summary in summaries:
        print(summary["source"])
        print("direction_match_rate", summary["direction_match_rate"])
        print("hc_centroid_correct", summary["hc_centroid_closer_to_correct_reference_class"])
        print("pd_centroid_correct", summary["pd_centroid_closer_to_correct_reference_class"])
        print("delta_vector_pearson", summary["delta_vector_pearson"])


if __name__ == "__main__":
    main()
