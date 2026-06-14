from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import opensmile
import pandas as pd
import soundfile as sf
from scipy import signal
from scipy.spatial.distance import pdist


FEATURES = [
    "MDVP:Fo(Hz)",
    "MDVP:Fhi(Hz)",
    "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)",
    "MDVP:RAP",
    "MDVP:PPQ",
    "Jitter:DDP",
    "MDVP:Shimmer",
    "MDVP:Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "MDVP:APQ",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "status",
    "RPDE",
    "DFA",
    "spread1",
    "spread2",
    "D2",
    "PPE",
]

PITCH_FLOOR = 75
PITCH_CEILING = 500


def load_praat_parselmouth():
    try:
        import parselmouth  # type: ignore

        if hasattr(parselmouth, "Sound") and hasattr(parselmouth, "praat"):
            return parselmouth
    except Exception:
        pass

    candidates = [
        Path(p) / "parselmouth.cpython-310-darwin.so"
        for p in (
            "/Library/Frameworks/Python.framework/Versions/3.10/lib/python3.10/site-packages",
            "/Users/soumyarajbag/Library/Python/3.10/lib/python/site-packages",
        )
    ]
    candidates.extend(Path("/Library/Frameworks").glob("**/site-packages/parselmouth*.so"))

    for candidate in candidates:
        if candidate.exists():
            spec = importlib.util.spec_from_file_location("parselmouth", candidate)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module

    raise ImportError("Could not load praat-parselmouth.")


pm = load_praat_parselmouth()


def audio_files() -> list[tuple[Path, int]]:
    files: list[tuple[Path, int]] = []
    for base, status in ((Path("HC_AH"), 0), (Path("PD_AH"), 1)):
        files.extend((path, status) for path in sorted(base.rglob("*.wav")))
    return files


def finite(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    return arr[np.isfinite(arr)]


def safe_float(value: float) -> float:
    try:
        value = float(value)
    except Exception:
        return math.nan
    return value if math.isfinite(value) else math.nan


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, always_2d=True)
    y = data.mean(axis=1).astype(float)
    y = y - np.mean(y)
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak
    return y, int(sr)


def semitone_to_hz(values: np.ndarray) -> np.ndarray:
    values = finite(values)
    values = values[values > 0]
    return 27.5 * np.power(2.0, values / 12.0)


def jitter_from_f0(f0: np.ndarray) -> dict[str, float]:
    f0 = finite(f0)
    f0 = f0[f0 > 0]
    if len(f0) < 6:
        return {
            "MDVP:Jitter(%)": math.nan,
            "MDVP:Jitter(Abs)": math.nan,
            "MDVP:RAP": math.nan,
            "MDVP:PPQ": math.nan,
            "Jitter:DDP": math.nan,
        }

    periods = 1.0 / f0
    mean_period = np.mean(periods)
    if mean_period <= 0:
        return {
            "MDVP:Jitter(%)": math.nan,
            "MDVP:Jitter(Abs)": math.nan,
            "MDVP:RAP": math.nan,
            "MDVP:PPQ": math.nan,
            "Jitter:DDP": math.nan,
        }

    local_abs = float(np.mean(np.abs(np.diff(periods))))
    rap = float(np.mean(np.abs(periods[1:-1] - np.convolve(periods, np.ones(3) / 3, "valid")))) / mean_period
    ppq_terms = []
    for i in range(2, len(periods) - 2):
        ppq_terms.append(abs(periods[i] - np.mean(periods[i - 2 : i + 3])))
    ppq = float(np.mean(ppq_terms)) / mean_period if ppq_terms else math.nan

    return {
        "MDVP:Jitter(%)": local_abs / mean_period,
        "MDVP:Jitter(Abs)": local_abs,
        "MDVP:RAP": rap,
        "MDVP:PPQ": ppq,
        "Jitter:DDP": 3.0 * rap if math.isfinite(rap) else math.nan,
    }


def shimmer_from_contour(values: np.ndarray, shimmer_db: float | None = None) -> dict[str, float]:
    x = finite(values)
    x = x[x > 0]
    if len(x) < 12:
        local = math.nan
        apq3 = math.nan
        apq5 = math.nan
        apq11 = math.nan
    else:
        mean_amp = np.mean(x)
        local = float(np.mean(np.abs(np.diff(x))) / mean_amp) if mean_amp > 0 else math.nan
        apq3 = float(np.mean(np.abs(x[1:-1] - np.convolve(x, np.ones(3) / 3, "valid"))) / mean_amp)
        apq5_terms = [abs(x[i] - np.mean(x[i - 2 : i + 3])) for i in range(2, len(x) - 2)]
        apq11_terms = [abs(x[i] - np.mean(x[i - 5 : i + 6])) for i in range(5, len(x) - 5)]
        apq5 = float(np.mean(apq5_terms) / mean_amp) if apq5_terms else math.nan
        apq11 = float(np.mean(apq11_terms) / mean_amp) if apq11_terms else math.nan

    if shimmer_db is None or not math.isfinite(shimmer_db):
        shimmer_db = 20.0 * math.log10(1.0 + local) if math.isfinite(local) else math.nan

    return {
        "MDVP:Shimmer": local,
        "MDVP:Shimmer(dB)": shimmer_db,
        "Shimmer:APQ3": apq3,
        "Shimmer:APQ5": apq5,
        "MDVP:APQ": apq11,
        "Shimmer:DDA": 3.0 * apq3 if math.isfinite(apq3) else math.nan,
    }


def embed(series: np.ndarray, dim: int = 2, tau: int = 1) -> np.ndarray:
    n = len(series) - (dim - 1) * tau
    if n <= dim:
        return np.empty((0, dim))
    return np.column_stack([series[i * tau : i * tau + n] for i in range(dim)])


def rpde(series: np.ndarray) -> float:
    x = finite(series)
    if len(x) < 20:
        return math.nan
    x = (x - np.mean(x)) / (np.std(x) + 1e-12)
    emb = embed(x, 2, 1)
    if len(emb) < 10:
        return math.nan
    dist = np.linalg.norm(emb[:, None, :] - emb[None, :, :], axis=2)
    nz = dist[dist > 0]
    if len(nz) == 0:
        return 0.0
    eps = np.percentile(nz, 10)
    rec = (dist <= eps) & (dist > 0)
    lengths: list[int] = []
    for offset in range(1, rec.shape[0]):
        diag = np.diagonal(rec, offset=offset)
        run = 0
        for val in diag:
            if val:
                run += 1
            elif run:
                lengths.append(run)
                run = 0
        if run:
            lengths.append(run)
    if not lengths:
        return 0.0
    counts = np.bincount(lengths)[1:].astype(float)
    probs = counts[counts > 0] / counts.sum()
    return float(-np.sum(probs * np.log(probs)) / np.log(len(probs) + 1))


def dfa(series: np.ndarray) -> float:
    x = finite(series)
    if len(x) < 32:
        return math.nan
    y = np.cumsum(x - np.mean(x))
    sizes = np.unique(np.logspace(np.log10(4), np.log10(len(x) // 4), 8).astype(int))
    flucts = []
    used_sizes = []
    for size in sizes:
        if size < 4:
            continue
        segments = len(y) // size
        if segments < 2:
            continue
        rms = []
        for i in range(segments):
            seg = y[i * size : (i + 1) * size]
            t = np.arange(size)
            coeff = np.polyfit(t, seg, 1)
            rms.append(np.sqrt(np.mean((seg - np.polyval(coeff, t)) ** 2)))
        fluct = np.mean(rms)
        if fluct > 0:
            used_sizes.append(size)
            flucts.append(fluct)
    if len(flucts) < 2:
        return math.nan
    return float(np.polyfit(np.log(used_sizes), np.log(flucts), 1)[0])


def corr_dimension(series: np.ndarray) -> float:
    x = finite(series)
    if len(x) < 30:
        return math.nan
    x = (x - np.mean(x)) / (np.std(x) + 1e-12)
    emb = embed(x, 3, 1)
    if len(emb) > 500:
        emb = emb[np.linspace(0, len(emb) - 1, 500).astype(int)]
    distances = pdist(emb)
    distances = distances[distances > 0]
    if len(distances) < 20:
        return math.nan
    radii = np.percentile(distances, np.linspace(10, 70, 10))
    corr = np.array([np.mean(distances < r) for r in radii])
    mask = (radii > 0) & (corr > 0)
    if mask.sum() < 2:
        return math.nan
    return float(np.polyfit(np.log(radii[mask]), np.log(corr[mask]), 1)[0])


def ppe_and_spreads(f0: np.ndarray) -> dict[str, float]:
    f0 = finite(f0)
    f0 = f0[f0 > 0]
    if len(f0) < 10:
        return {"spread1": math.nan, "spread2": math.nan, "PPE": math.nan}
    log_f0 = np.log(f0)
    semitone = 12.0 * np.log2(f0 / np.median(f0))
    detrended = signal.detrend(semitone)
    hist, _ = np.histogram(detrended, bins=min(20, max(5, len(detrended) // 3)), density=False)
    probs = hist[hist > 0] / hist.sum()
    entropy = float(-np.sum(probs * np.log(probs)) / np.log(len(probs) + 1))
    return {
        "spread1": float(np.std(log_f0)),
        "spread2": float(np.percentile(log_f0, 90) - np.percentile(log_f0, 10)),
        "PPE": entropy,
    }


def nonlinear_features(series: np.ndarray) -> dict[str, float]:
    return {
        "RPDE": rpde(series),
        "DFA": dfa(series),
        "D2": corr_dimension(series),
    }


def parselmouth_row(path: Path, status: int) -> dict[str, float]:
    sound = pm.Sound(str(path))
    pitch = sound.to_pitch(time_step=0.01, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
    f0 = finite(pitch.selected_array["frequency"])
    f0 = f0[f0 > 0]
    point = pm.praat.call(sound, "To PointProcess (periodic, cc)", PITCH_FLOOR, PITCH_CEILING)
    harmonicity = sound.to_harmonicity_cc(time_step=0.01, minimum_pitch=PITCH_FLOOR)
    hnr = safe_float(pm.praat.call(harmonicity, "Get mean", 0, 0))

    row = {
        "MDVP:Fo(Hz)": float(np.mean(f0)) if len(f0) else math.nan,
        "MDVP:Fhi(Hz)": float(np.max(f0)) if len(f0) else math.nan,
        "MDVP:Flo(Hz)": float(np.min(f0)) if len(f0) else math.nan,
        "MDVP:Jitter(%)": safe_float(pm.praat.call(point, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)),
        "MDVP:Jitter(Abs)": safe_float(pm.praat.call(point, "Get jitter (local, absolute)", 0, 0, 0.0001, 0.02, 1.3)),
        "MDVP:RAP": safe_float(pm.praat.call(point, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3)),
        "MDVP:PPQ": safe_float(pm.praat.call(point, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3)),
        "Jitter:DDP": safe_float(pm.praat.call(point, "Get jitter (ddp)", 0, 0, 0.0001, 0.02, 1.3)),
        "MDVP:Shimmer": safe_float(pm.praat.call([sound, point], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)),
        "MDVP:Shimmer(dB)": safe_float(pm.praat.call([sound, point], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6)),
        "Shimmer:APQ3": safe_float(pm.praat.call([sound, point], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6)),
        "Shimmer:APQ5": safe_float(pm.praat.call([sound, point], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6)),
        "MDVP:APQ": safe_float(pm.praat.call([sound, point], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6)),
        "Shimmer:DDA": safe_float(pm.praat.call([sound, point], "Get shimmer (dda)", 0, 0, 0.0001, 0.02, 1.3, 1.6)),
        "NHR": 1.0 / (10.0 ** (hnr / 10.0)) if math.isfinite(hnr) else math.nan,
        "HNR": hnr,
        "status": status,
    }
    row.update(nonlinear_features(f0))
    row.update(ppe_and_spreads(f0))
    return {feature: row.get(feature, math.nan) for feature in FEATURES}


def opensmile_row(path: Path, status: int, smile_func, smile_lld) -> dict[str, float]:
    func = smile_func.process_file(str(path)).iloc[0]
    lld = smile_lld.process_file(str(path)).reset_index(drop=True)
    f0 = semitone_to_hz(lld["F0semitoneFrom27.5Hz_sma3nz"].to_numpy())
    loudness = finite(lld["Loudness_sma3"].to_numpy())

    hnr = safe_float(func.get("HNRdBACF_sma3nz_amean", math.nan))
    shimmer_db = safe_float(func.get("shimmerLocaldB_sma3nz_amean", math.nan))
    row = {
        "MDVP:Fo(Hz)": float(np.mean(f0)) if len(f0) else math.nan,
        "MDVP:Fhi(Hz)": float(np.max(f0)) if len(f0) else math.nan,
        "MDVP:Flo(Hz)": float(np.min(f0)) if len(f0) else math.nan,
        "NHR": 1.0 / (10.0 ** (hnr / 10.0)) if math.isfinite(hnr) else math.nan,
        "HNR": hnr,
        "status": status,
    }
    row.update(jitter_from_f0(f0))
    if any(not math.isfinite(row[name]) for name in ("MDVP:Jitter(%)", "MDVP:RAP", "MDVP:PPQ")):
        local_jitter = safe_float(func.get("jitterLocal_sma3nz_amean", math.nan))
        if math.isfinite(local_jitter):
            mean_f0 = row["MDVP:Fo(Hz)"]
            row["MDVP:Jitter(%)"] = local_jitter
            row["MDVP:Jitter(Abs)"] = local_jitter / mean_f0 if math.isfinite(mean_f0) and mean_f0 > 0 else math.nan
            row["MDVP:RAP"] = local_jitter / 2.0
            row["MDVP:PPQ"] = local_jitter / 2.0
            row["Jitter:DDP"] = 3.0 * row["MDVP:RAP"]
    row.update(shimmer_from_contour(loudness, shimmer_db=shimmer_db))
    nonlinear_source = f0 if len(f0) >= 30 else loudness
    row.update(nonlinear_features(nonlinear_source))
    row.update(ppe_and_spreads(f0))
    if any(not math.isfinite(row[name]) for name in ("spread1", "spread2", "PPE")) and len(f0) > 1:
        log_f0 = np.log(f0)
        row["spread1"] = float(np.std(log_f0))
        row["spread2"] = float(np.max(log_f0) - np.min(log_f0))
        row["PPE"] = 0.0
    return {feature: row.get(feature, math.nan) for feature in FEATURES}


def main() -> None:
    files = audio_files()
    if not files:
        raise FileNotFoundError("No .wav files found under HC_AH or PD_AH.")

    smile_func = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    smile_lld = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
    )

    parselmouth_rows = []
    opensmile_rows = []
    for idx, (path, status) in enumerate(files, start=1):
        print(f"[{idx:02d}/{len(files)}] {path}")
        parselmouth_rows.append(parselmouth_row(path, status))
        opensmile_rows.append(opensmile_row(path, status, smile_func, smile_lld))

    pd.DataFrame(parselmouth_rows, columns=FEATURES).to_csv("parselmouth_dataset.csv", index=False)
    pd.DataFrame(opensmile_rows, columns=FEATURES).to_csv("opensmile_dataset.csv", index=False)
    print("Wrote parselmouth_dataset.csv and opensmile_dataset.csv")


if __name__ == "__main__":
    main()
