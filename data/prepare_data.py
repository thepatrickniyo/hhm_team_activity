"""
Data preparation script for HMM Activity Detection.

Reads KU-HAR raw sensor samples, filters to 4 target activities,
computes time-domain and frequency-domain features, and saves
train/test splits to CSV files in this directory.

KU-HAR activity mapping (from folder names):
  0  → Stand     (target: "Standing")
  5  → Lay       (target: "Still / No Movement")
  8  → Jump      (target: "Jumping")
  11 → Walk      (target: "Walking")

Raw sample layout (9003 cols per row):
  cols 0-8999  : flattened sensor window  [1500 time steps × 6 sensors]
                 sensor order: acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z
  col  9000    : activity label (0-17)
  col  9001    : subject ID
  col  9002    : sample sequence number
"""

import os
import csv
import numpy as np
import pandas as pd
from scipy import stats, fft as scipy_fft
from sklearn.model_selection import train_test_split

# ── Paths ──────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_CSV = os.path.join(
    BASE,
    "all-data",
    "Time_domain_subsamples",
    "3.Time_domain_subsamples",
    "KU-HAR_v1.0_raw_samples.csv",
)
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Target activities ──────────────────────────────────────────────────────
TARGET_ACTIVITIES = {
    0: "Standing",
    5: "Still",
    8: "Jumping",
    11: "Walking",
}
LABEL_MAP = {orig: new for new, orig in enumerate(sorted(TARGET_ACTIVITIES))}
# LABEL_MAP: {0→0, 5→1, 8→2, 11→3}  (sorted original ids → 0-based)
ACTIVITY_NAMES = [TARGET_ACTIVITIES[k] for k in sorted(TARGET_ACTIVITIES)]

N_SENSORS = 6      # acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z
N_STEPS   = 1500   # time steps per sample window
SENSOR_NAMES = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]


# ── Feature extraction ─────────────────────────────────────────────────────

def compute_features(window: np.ndarray) -> np.ndarray:
    """
    Compute time-domain and frequency-domain features from one sensor window.

    Parameters
    ----------
    window : ndarray, shape (N_STEPS, N_SENSORS)

    Returns
    -------
    features : 1-D ndarray
    """
    feats = []

    # ---- Time-domain features (per axis) -----------------------------------
    for i in range(N_SENSORS):
        sig = window[:, i]
        feats.append(np.mean(sig))           # mean
        feats.append(np.std(sig))            # standard deviation
        feats.append(np.var(sig))            # variance
        feats.append(stats.skew(sig))        # skewness
        feats.append(stats.kurtosis(sig))    # kurtosis
        feats.append(np.max(sig) - np.min(sig))  # peak-to-peak range
        feats.append(np.sqrt(np.mean(sig ** 2)))  # RMS

    # ---- Signal Magnitude Area (SMA) for accelerometer & gyroscope --------
    acc   = window[:, :3]
    gyro  = window[:, 3:]
    feats.append(np.sum(np.abs(acc))  / N_STEPS)   # acc SMA
    feats.append(np.sum(np.abs(gyro)) / N_STEPS)   # gyro SMA

    # ---- Correlation between accelerometer axes ----------------------------
    feats.append(np.corrcoef(window[:, 0], window[:, 1])[0, 1])  # acc_x vs y
    feats.append(np.corrcoef(window[:, 0], window[:, 2])[0, 1])  # acc_x vs z
    feats.append(np.corrcoef(window[:, 1], window[:, 2])[0, 1])  # acc_y vs z

    # ---- Frequency-domain features (per axis) ------------------------------
    for i in range(N_SENSORS):
        sig   = window[:, i]
        n     = len(sig)
        freqs = scipy_fft.rfftfreq(n)
        mags  = np.abs(scipy_fft.rfft(sig))

        # Dominant frequency
        feats.append(freqs[np.argmax(mags[1:]) + 1])  # skip DC

        # Spectral energy
        feats.append(np.sum(mags ** 2) / n)

        # Spectral entropy
        psd   = mags ** 2
        psd  /= (psd.sum() + 1e-12)
        feats.append(-np.sum(psd * np.log2(psd + 1e-12)))

        # Mean frequency (weighted centroid)
        feats.append(np.sum(freqs * mags) / (mags.sum() + 1e-12))

    return np.array(feats, dtype=np.float32)


FEATURE_NAMES = (
    [f"{s}_{stat}" for s in SENSOR_NAMES
     for stat in ("mean", "std", "var", "skew", "kurt", "range", "rms")]
    + ["acc_sma", "gyro_sma"]
    + ["corr_acc_xy", "corr_acc_xz", "corr_acc_yz"]
    + [f"{s}_{fd}" for s in SENSOR_NAMES
       for fd in ("dom_freq", "spec_energy", "spec_entropy", "mean_freq")]
)


# ── Main ───────────────────────────────────────────────────────────────────

def load_and_extract():
    print("Loading KU-HAR raw samples …")
    rows_X, rows_y, rows_subj = [], [], []

    with open(RAW_CSV, newline="") as f:
        reader = csv.reader(f)
        for idx, row in enumerate(reader):
            label_orig = int(float(row[-3]))
            if label_orig not in TARGET_ACTIVITIES:
                continue

            subj_id = row[-2]
            sensor_vals = np.array(row[:N_STEPS * N_SENSORS], dtype=np.float32)
            window = sensor_vals.reshape(N_STEPS, N_SENSORS)

            feats = compute_features(window)
            rows_X.append(feats)
            rows_y.append(LABEL_MAP[label_orig])
            rows_subj.append(subj_id)

            if (idx + 1) % 500 == 0:
                print(f"  processed {idx + 1} rows …")

    X = np.array(rows_X)
    y = np.array(rows_y)
    subj = np.array(rows_subj)

    print(f"\nExtracted {len(y)} samples across {len(TARGET_ACTIVITIES)} activities")
    for new_lbl, name in enumerate(ACTIVITY_NAMES):
        print(f"  {name}: {(y == new_lbl).sum()} samples")
    return X, y, subj


def save_datasets(X, y, subj):
    # Create DataFrame
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df.insert(0, "label", y)
    df.insert(1, "activity", [ACTIVITY_NAMES[l] for l in y])
    df.insert(2, "subject_id", subj)

    # Train / test split (80 / 20), stratified
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )

    train_path = os.path.join(OUT_DIR, "train_features.csv")
    test_path  = os.path.join(OUT_DIR, "test_features.csv")
    all_path   = os.path.join(OUT_DIR, "all_features.csv")

    df.to_csv(all_path,   index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path,  index=False)

    print(f"\nSaved:")
    print(f"  {all_path}   ({len(df)} rows)")
    print(f"  {train_path} ({len(train_df)} rows)")
    print(f"  {test_path}  ({len(test_df)} rows)")

    # Save metadata
    meta = {
        "activity_names": ACTIVITY_NAMES,
        "label_map_original_to_new": LABEL_MAP,
        "n_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "n_sensors": N_SENSORS,
        "n_time_steps": N_STEPS,
        "sensor_names": SENSOR_NAMES,
        "sampling_rate_hz": 100,
    }
    import json
    with open(os.path.join(OUT_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  {os.path.join(OUT_DIR, 'metadata.json')}")


if __name__ == "__main__":
    X, y, subj = load_and_extract()
    save_datasets(X, y, subj)
    print("\nData preparation complete.")
