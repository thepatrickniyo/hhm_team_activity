"""
Hidden Markov Model for Human Activity Detection
=================================================
Use case: Detecting daily human activities using smartphone sensors
to enable fitness monitoring, fall detection, and smart health tracking.

Activities (hidden states):
  0 → Standing  (KU-HAR class 0)
  1 → Still     (KU-HAR class 5 – Lay)
  2 → Jumping   (KU-HAR class 8)
  3 → Walking   (KU-HAR class 11)

Pipeline:
  1. Load pre-extracted features from data/
  2. Normalise features with StandardScaler
  3. Reduce dimensionality with PCA (retains 95% variance)
  4. Supervised initialisation of HMM parameters (π, A, μ, Σ)
  5. Refine with Baum-Welch EM algorithm
  6. Decode test sequences with Viterbi algorithm
  7. Evaluate: sensitivity, specificity, overall accuracy
  8. Visualise: transition matrix heatmap + decoded sequence plot
"""

import json
import os
import warnings

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from hmmlearn import hmm
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.join(os.path.dirname(__file__), "data")
TRAIN_CSV  = os.path.join(DATA_DIR, "train_features.csv")
TEST_CSV   = os.path.join(DATA_DIR, "test_features.csv")
META_JSON  = os.path.join(DATA_DIR, "metadata.json")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load metadata ──────────────────────────────────────────────────────────
with open(META_JSON) as f:
    meta = json.load(f)

ACTIVITY_NAMES = meta["activity_names"]   # ['Standing', 'Still', 'Jumping', 'Walking']
N_STATES       = len(ACTIVITY_NAMES)
FEATURE_NAMES  = meta["feature_names"]

print("=" * 65)
print("  Hidden Markov Model – Human Activity Detection")
print("=" * 65)
print(f"Activities : {ACTIVITY_NAMES}")
print(f"Features   : {len(FEATURE_NAMES)} time-domain + frequency-domain")


# ══════════════════════════════════════════════════════════════════════════
# 1.  Load & Preprocess Data
# ══════════════════════════════════════════════════════════════════════════

def load_data(path):
    df = pd.read_csv(path)
    X  = df[FEATURE_NAMES].values.astype(np.float64)
    y  = df["label"].values.astype(int)
    return X, y


print("\n[1] Loading data …")
X_train_raw, y_train = load_data(TRAIN_CSV)
X_test_raw,  y_test  = load_data(TEST_CSV)
print(f"    Train : {len(y_train)} samples  |  Test : {len(y_test)} samples")

# Replace any NaN / inf from FFT on silent signals
X_train_raw = np.nan_to_num(X_train_raw, nan=0.0, posinf=0.0, neginf=0.0)
X_test_raw  = np.nan_to_num(X_test_raw,  nan=0.0, posinf=0.0, neginf=0.0)

# Standardise
scaler      = StandardScaler()
X_train_sc  = scaler.fit_transform(X_train_raw)
X_test_sc   = scaler.transform(X_test_raw)

# PCA – retain 95% of variance
pca         = PCA(n_components=0.95, random_state=42)
X_train     = pca.fit_transform(X_train_sc)
X_test      = pca.transform(X_test_sc)

n_components = X_train.shape[1]
print(f"    PCA   : {len(FEATURE_NAMES)} → {n_components} components (95% variance)")


# ══════════════════════════════════════════════════════════════════════════
# 2.  Define HMM Components
# ══════════════════════════════════════════════════════════════════════════

print("\n[2] Defining HMM structure …")
print(f"    Hidden states (Z)    : {N_STATES}  →  {ACTIVITY_NAMES}")
print(f"    Observations (X)     : {n_components}-dim Gaussian emission vectors")
print(f"    Transition matrix (A): {N_STATES}×{N_STATES}  (learned by Baum-Welch)")
print(f"    Emission params  (B) : Gaussian μ, Σ per state (learned)")
print(f"    Initial probs    (π) : from empirical class frequencies")


# ══════════════════════════════════════════════════════════════════════════
# 3.  Supervised initialisation of HMM parameters
#
#     Strategy:
#       π  – empirical class frequencies in training set
#       A  – diagonal-dominant prior (stay probability 0.90,
#            equal spread to other states for remainder)
#       μ,Σ – computed from labelled data per state
#
#     After initialisation Baum-Welch (EM) is run with init_params=""
#     so these manually set values are used as the starting point.
# ══════════════════════════════════════════════════════════════════════════

print("\n[3] Supervised initialisation of HMM parameters …")

# π  – prior from class proportions
counts     = np.bincount(y_train, minlength=N_STATES).astype(float)
startprob  = counts / counts.sum()
print(f"    π (start probs): {np.round(startprob, 4)}")

# A  – self-transition 0.90, uniform spread of 0.10 over other states
SELF_PROB  = 0.90
transmat   = np.full((N_STATES, N_STATES), (1 - SELF_PROB) / (N_STATES - 1))
np.fill_diagonal(transmat, SELF_PROB)

# μ, Σ – from labelled data
means_init = np.zeros((N_STATES, n_components))
covars_init = np.zeros((N_STATES, n_components))
for s in range(N_STATES):
    mask = y_train == s
    means_init[s]  = X_train[mask].mean(axis=0)
    covars_init[s] = X_train[mask].var(axis=0) + 1e-4   # avoid zero variance


# ══════════════════════════════════════════════════════════════════════════
# 4.  Build interleaved training sequences
#
#     Rather than one long block per class, we shuffle subject-level
#     windows together to give Baum-Welch realistic transition contexts.
#     We still label each sample, so the true state path is known for
#     initialisation; Baum-Welch then refines all parameters.
# ══════════════════════════════════════════════════════════════════════════

rng = np.random.default_rng(42)

def build_interleaved_sequences(X, y, n_states, seq_len=50, n_seq=40):
    """
    Create `n_seq` sequences of length `seq_len`, each formed by
    picking a random starting activity and sampling its windows,
    then switching to another activity mid-way (like a real session).
    Returns (X_stack, lengths).
    """
    X_parts, lengths = [], []
    for _ in range(n_seq):
        seg_len = seq_len // 2
        # Two random activities per sequence
        a1, a2 = rng.choice(n_states, size=2, replace=False)
        idx1   = rng.choice(np.where(y == a1)[0], size=seg_len, replace=True)
        idx2   = rng.choice(np.where(y == a2)[0], size=seg_len, replace=True)
        seq    = np.vstack([X[idx1], X[idx2]])
        X_parts.append(seq)
        lengths.append(len(seq))
    return np.vstack(X_parts), lengths


X_seq, lengths = build_interleaved_sequences(X_train, y_train, N_STATES)
print(f"    Training sequences : {len(lengths)} interleaved sequences, "
      f"total {sum(lengths)} observations")


# ══════════════════════════════════════════════════════════════════════════
# 5.  Train with Baum-Welch starting from supervised initialisation
# ══════════════════════════════════════════════════════════════════════════

print("\n[4] Training Gaussian HMM with Baum-Welch …")
print(f"    Initial transition matrix (diagonal self={SELF_PROB}):")

model = hmm.GaussianHMM(
    n_components=N_STATES,
    covariance_type="diag",
    n_iter=200,
    tol=1e-4,
    random_state=42,
    init_params="",       # ← do NOT overwrite our supervised init
    verbose=False,
)

# Set supervised initial parameters
model.startprob_ = startprob
model.transmat_  = transmat
model.means_     = means_init
model.covars_    = covars_init

model.fit(X_seq, lengths)
print(f"    Converged : {model.monitor_.converged}")
print(f"    Log-likelihood (train) : {model.score(X_seq, lengths):.2f}")

print("\n    Learned transition matrix A:")
header = "         " + "  ".join(f"{a:>9}" for a in ACTIVITY_NAMES)
print(header)
for i, row_val in enumerate(model.transmat_):
    vals = "  ".join(f"{v:9.4f}" for v in row_val)
    print(f"    {ACTIVITY_NAMES[i]:<9} {vals}")


# ══════════════════════════════════════════════════════════════════════════
# 6.  Decode with Viterbi – build mixed test sequences
#
#     We create per-subject test sequences (25 samples each) so Viterbi
#     can exploit temporal context across activity transitions.
# ══════════════════════════════════════════════════════════════════════════

print("\n[5] Decoding test sequences with Viterbi …")

def decode_as_sequences(model, X_test, y_test, seq_len=25):
    """
    Split test set into fixed-length sequences, decode each with
    Viterbi, collect all predictions aligned to y_test order.
    """
    n       = len(y_test)
    y_pred  = np.empty(n, dtype=int)
    i       = 0
    while i < n:
        end       = min(i + seq_len, n)
        block     = X_test[i:end]
        _, decoded = model.decode(block, algorithm="viterbi")
        y_pred[i:end] = decoded
        i += seq_len
    return y_pred


y_pred = decode_as_sequences(model, X_test, y_test)


# ══════════════════════════════════════════════════════════════════════════
# 7.  Evaluate – per-state sensitivity, specificity, accuracy
# ══════════════════════════════════════════════════════════════════════════

print("\n[6] Evaluation Results")
print("=" * 65)

cm = confusion_matrix(y_test, y_pred, labels=list(range(N_STATES)))
overall_accuracy = np.sum(np.diag(cm)) / np.sum(cm)

results_rows = []
for i, name in enumerate(ACTIVITY_NAMES):
    tp = cm[i, i]
    fn = cm[i, :].sum() - tp
    fp = cm[:, i].sum() - tp
    tn = cm.sum() - tp - fn - fp

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    n_samples   = int(cm[i, :].sum())

    results_rows.append({
        "State (Activity)": name,
        "Samples"         : n_samples,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "Sensitivity"     : round(sensitivity, 4),
        "Specificity"     : round(specificity, 4),
    })
    print(f"  {name:<10}  samples={n_samples:3d}  "
          f"sensitivity={sensitivity:.4f}  specificity={specificity:.4f}")

print(f"\n  Overall Accuracy : {overall_accuracy:.4f}  "
      f"({np.sum(np.diag(cm))}/{np.sum(cm)} correct)")

results_df = pd.DataFrame(results_rows)
results_df["Overall Accuracy"] = round(overall_accuracy, 4)
results_df.to_csv(os.path.join(OUTPUT_DIR, "evaluation_results.csv"), index=False)

print("\n  Confusion Matrix (rows=true, cols=predicted):")
cm_df = pd.DataFrame(cm, index=ACTIVITY_NAMES, columns=ACTIVITY_NAMES)
print(cm_df.to_string())


# ══════════════════════════════════════════════════════════════════════════
# 8.  Learned model parameters summary
# ══════════════════════════════════════════════════════════════════════════

print("\n[7] Learned HMM Parameters Summary")
print(f"  Initial state probabilities (π):")
for i, name in enumerate(ACTIVITY_NAMES):
    print(f"    {name:<10} : {model.startprob_[i]:.4f}")

print(f"\n  Emission means μ (first 5 PCA components per state):")
for i, name in enumerate(ACTIVITY_NAMES):
    m = model.means_[i, :5]
    print(f"    {name:<10} : {np.array2string(m, precision=3, suppress_small=True)}")


# ══════════════════════════════════════════════════════════════════════════
# 9.  Visualisations
# ══════════════════════════════════════════════════════════════════════════

print("\n[8] Generating visualisations …")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ── 9a. Transition matrix heatmap ─────────────────────────────────────────

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    model.transmat_,
    annot=True, fmt=".3f", cmap="Blues",
    xticklabels=ACTIVITY_NAMES, yticklabels=ACTIVITY_NAMES,
    linewidths=0.5, ax=ax,
    cbar_kws={"label": "Transition probability"},
)
ax.set_title("HMM Transition Matrix  A[i→j]", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("To state (j)", fontsize=11)
ax.set_ylabel("From state (i)", fontsize=11)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "transition_matrix.png"), dpi=150)
plt.close()
print("    Saved: output/transition_matrix.png")

# ── 9b. Confusion matrix ──────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(6, 5))
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
sns.heatmap(
    cm_norm, annot=cm, fmt="d", cmap="Purples",
    xticklabels=ACTIVITY_NAMES, yticklabels=ACTIVITY_NAMES,
    linewidths=0.5, ax=ax, vmin=0, vmax=1,
)
ax.set_title(f"Confusion Matrix  (accuracy={overall_accuracy:.2%})",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Predicted activity", fontsize=11)
ax.set_ylabel("True activity", fontsize=11)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print("    Saved: output/confusion_matrix.png")

# ── 9c. Decoded vs true activity sequence ────────────────────────────────

N_SHOW  = min(300, len(y_test))
colors  = ["#2196F3", "#4CAF50", "#FF5722", "#9C27B0"]

fig = plt.figure(figsize=(14, 5))
gs  = gridspec.GridSpec(2, 1, hspace=0.08)
ax_true = fig.add_subplot(gs[0])
ax_pred = fig.add_subplot(gs[1], sharex=ax_true)

for ax, seq, title in [(ax_true, y_test[:N_SHOW],  "True  activity"),
                        (ax_pred, y_pred[:N_SHOW], "Viterbi decoded")]:
    for t, s in enumerate(seq):
        ax.axvspan(t, t + 1, color=colors[s], alpha=0.85)
    ax.set_yticks([0.5])
    ax.set_yticklabels([title], fontsize=11)
    ax.set_xlim(0, N_SHOW)
    ax.set_ylim(0, 1)
    for spine in ax.spines.values():
        spine.set_visible(False)

ax_pred.set_xlabel("Sample index (test set)", fontsize=11)
ax_true.set_title("Decoded Activity Sequence  (first 300 test samples)",
                  fontsize=13, fontweight="bold")
legend_patches = [
    plt.Rectangle((0, 0), 1, 1, color=colors[i], label=ACTIVITY_NAMES[i])
    for i in range(N_STATES)
]
ax_true.legend(handles=legend_patches, loc="upper right",
               ncol=N_STATES, framealpha=0.9, fontsize=9)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "decoded_sequence.png"), dpi=150)
plt.close()
print("    Saved: output/decoded_sequence.png")

# ── 9d. Sensitivity & specificity bar chart ───────────────────────────────

fig, ax = plt.subplots(figsize=(8, 4))
x        = np.arange(N_STATES)
bar_w    = 0.35
sens_arr = [r["Sensitivity"] for r in results_rows]
spec_arr = [r["Specificity"] for r in results_rows]

bars1 = ax.bar(x - bar_w / 2, sens_arr, bar_w, label="Sensitivity", color="#2196F3")
bars2 = ax.bar(x + bar_w / 2, spec_arr, bar_w, label="Specificity", color="#4CAF50")
for bar in bars1 + bars2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
            f"{h:.2f}", ha="center", va="bottom", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(ACTIVITY_NAMES, fontsize=10)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Score", fontsize=11)
ax.set_title("Per-Activity Sensitivity & Specificity", fontsize=13, fontweight="bold")
ax.axhline(overall_accuracy, color="red", linestyle="--", linewidth=1.2,
           label=f"Overall accuracy ({overall_accuracy:.2%})")
ax.legend(fontsize=9)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "sensitivity_specificity.png"), dpi=150)
plt.close()
print("    Saved: output/sensitivity_specificity.png")

# ── 9e. PCA explained variance ────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 3.5))
cumvar = np.cumsum(pca.explained_variance_ratio_)
ax.plot(cumvar, marker="o", markersize=4, linewidth=1.5, color="#FF5722")
ax.axhline(0.95, color="gray", linestyle="--", linewidth=1, label="95% threshold")
ax.fill_between(range(len(cumvar)), cumvar, alpha=0.15, color="#FF5722")
ax.set_xlabel("Number of PCA components", fontsize=11)
ax.set_ylabel("Cumulative explained variance", fontsize=11)
ax.set_title("PCA – Cumulative Explained Variance", fontsize=12, fontweight="bold")
ax.legend(fontsize=9)
ax.set_ylim(0, 1.05)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "pca_variance.png"), dpi=150)
plt.close()
print("    Saved: output/pca_variance.png")

# ── 9f. Emission distributions (PCA component 0 per state) ───────────────

fig, axes = plt.subplots(1, N_STATES, figsize=(12, 3.5), sharey=False)
for i, (name, ax) in enumerate(zip(ACTIVITY_NAMES, axes)):
    mask  = y_train == i
    vals  = X_train[mask, 0]
    ax.hist(vals, bins=30, color=colors[i], alpha=0.75, edgecolor="white", linewidth=0.4)
    ax.axvline(model.means_[i, 0], color="black", linewidth=1.5, label="HMM μ")
    ax.set_title(name, fontsize=11, fontweight="bold")
    ax.set_xlabel("PCA component 1", fontsize=9)
    if i == 0:
        ax.set_ylabel("Count", fontsize=9)
    ax.legend(fontsize=8)

fig.suptitle("Emission Distribution – PCA Component 1 per Activity",
             fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "emission_distributions.png"), dpi=150)
plt.close()
print("    Saved: output/emission_distributions.png")


# ══════════════════════════════════════════════════════════════════════════
# 10.  Final summary table
# ══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("  EVALUATION SUMMARY TABLE")
print("=" * 65)
print(f"  {'Activity':<12} {'Samples':>8} {'Sensitivity':>12} "
      f"{'Specificity':>12} {'Accuracy':>10}")
print("  " + "-" * 57)
for r in results_rows:
    print(f"  {r['State (Activity)']:<12} {r['Samples']:>8} "
          f"{r['Sensitivity']:>12.4f} {r['Specificity']:>12.4f} "
          f"{overall_accuracy:>10.4f}")
print("  " + "-" * 57)
total_samples = sum(r["Samples"] for r in results_rows)
print(f"  {'Overall':<12} {total_samples:>8} {'':>12} {'':>12} "
      f"{overall_accuracy:>10.4f}")
print("=" * 65)
print(f"\n  All outputs saved to: output/")
