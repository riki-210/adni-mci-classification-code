"""
08_feature_level_fusion.py

Pure CPU / scikit-learn -- run this AFTER 07_extract_mri_embeddings.py has
produced its output CSV (512-dim out-of-fold ResNet34 embeddings per scan).

Combines the MRI embeddings with your scan-level-matched clinical features
in two ways, both evaluated with the SAME subject-grouped folds used
throughout this project (the "Fold" column written by script 07, which
inherits the StratifiedGroupKFold(random_state=42) split every other script
uses), so results are directly comparable to:
  - Table \\ref{tab:circularity} (clinical-only RF/MLP: Macro-F1 ~0.654-0.671)
  - Table \\ref{tab:fusion} (end-to-end fusion: 0.481; votes-based late
    fusion: clinical + MRI hard votes, +0.003 Macro-F1, not significant)

Two fusion strategies:

(A) Feature concatenation -- PCA-reduce the 512-dim embedding (default 32
    components, fit train-fold-only inside the CV pipeline, no leakage),
    concatenate with the raw clinical features, train a Random Forest
    directly on the combined vector.

(B) Probability stacking -- mirrors the manuscript's existing late-fusion
    methodology (late_fusion_correct.py) exactly, but replaces the MRI
    "vote" (hard predicted label) with an embedding-based classifier's
    continuous out-of-fold class probabilities. An RF is trained on
    PCA-reduced embeddings alone to get MRI-only OOF probabilities; these
    are log-transformed and combined with the clinical RF's OOF
    probabilities via a multinomial logistic-regression stacker, fit on
    the training folds and evaluated on the held-out fold -- the same
    stacking procedure already used for Table \\ref{tab:fusion}'s
    "+ MRI ensemble votes (late fusion)" row.

Both strategies are run for the full 10-feature and reduced 7-feature
(no CDGLOBAL/CDRSB/FAQTOTAL) clinical sets, matching the manuscript's
existing circularity-robustness structure.

A subject-clustered bootstrap (2,000 resamples, same procedure as
04_subject_clustered_stats.py / late_fusion_correct.py's boot_pair) tests
each fusion variant against the clinical-only comparator.

Usage:
  python 08_feature_level_fusion.py \\
      --embeddings-csv results/mri_embeddings_resnet34.csv \\
      --clinical-csv results/adni_clinical_scanlevel_matched.csv \\
      --pca-components 32 \\
      --out-prefix results/feature_fusion
"""

import argparse
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

parser = argparse.ArgumentParser()
parser.add_argument("--embeddings-csv", required=True,
                     help="Output of 07_extract_mri_embeddings.py")
parser.add_argument("--clinical-csv", required=True,
                     help="e.g. results/adni_clinical_scanlevel_matched.csv (your script 01's output)")
parser.add_argument("--pca-components", type=int, default=32)
parser.add_argument("--n-boot", type=int, default=2000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out-prefix", type=str, default="feature_fusion")
args = parser.parse_args()

L = [0, 1, 2]
NAMES = ["CN", "EMCI", "LMCI"]
NUM = ["Age", "Education", "MMSE", "ADAS11", "ADAS13", "CDGLOBAL", "CDRSB", "FAQTOTAL", "APOE4"]
CAT = ["Sex"]
RED = [c for c in NUM if c not in ("CDGLOBAL", "CDRSB", "FAQTOTAL")]
LAB = {"CN": 0, "EMCI": 1, "LMCI": 2}


def mf1(y, p):
    return f1_score(y, p, average="macro", labels=L)


def summarize(y, pred):
    r = recall_score(y, pred, labels=L, average=None)
    return (f"MacroF1={mf1(y, pred):.4f} Acc={accuracy_score(y, pred):.4f} "
            f"Recall CN/EMCI/LMCI={r[0]:.3f}/{r[1]:.3f}/{r[2]:.3f}")


# ---------------------------------------------------------------------------
# Load and merge
# ---------------------------------------------------------------------------
emb = pd.read_csv(args.embeddings_csv)
emb_cols = [c for c in emb.columns if c.startswith("emb_")]
print(f"Loaded {len(emb)} embedding rows, {len(emb_cols)}-dim, model(s): {sorted(emb['Model'].unique())}")
if emb["Model"].nunique() > 1:
    print("WARNING: multiple models in embeddings CSV; using the first one only. "
          "Filter --embeddings-csv upstream if you extracted more than one architecture.")
    emb = emb[emb["Model"] == sorted(emb["Model"].unique())[0]].copy()

clin = pd.read_csv(args.clinical_csv)
if "ImageID_Tag" in clin.columns and "ImageID" not in clin.columns:
    clin = clin.rename(columns={"ImageID_Tag": "ImageID"})

df = emb.merge(clin, on="ImageID", how="inner", suffixes=("", "_clin"))
print(f"Merged: {len(df)} scans with both embedding and matched clinical data "
      f"(of {len(emb)} embeddings, {len(clin)} clinical rows).")
if len(df) < 0.9 * len(emb):
    print("WARNING: >10% of embeddings did not find a clinical match -- check ImageID formats align.")

y = df["True"].values
folds = df["Fold"].values
X_emb = df[emb_cols].values
subj = df["PTID"].values

assert set(np.unique(folds)) == set(range(1, folds.max() + 1)), "Fold numbering unexpected"


def clinical_pre(num_cols):
    return ColumnTransformer([
        ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ("c", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), CAT),
    ])


def rf():
    return RandomForestClassifier(n_estimators=100, random_state=args.seed)


def cv_oof_clinical(num_cols):
    """Out-of-fold clinical RF probabilities, refit per fold (matches
    late_fusion_correct.py's cv_fixed)."""
    X = df[num_cols + CAT]
    oof = np.zeros((len(y), 3))
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        pipe = Pipeline([("pre", clinical_pre(num_cols)), ("m", rf())]).fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])
    return oof


def cv_oof_embedding(pca_k):
    """Out-of-fold MRI-embedding-only RF probabilities: PCA fit train-fold-only."""
    oof = np.zeros((len(y), 3))
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        pipe = Pipeline([("pca", PCA(n_components=pca_k, random_state=args.seed)), ("m", rf())]).fit(X_emb[tr], y[tr])
        oof[te] = pipe.predict_proba(X_emb[te])
    return oof


def cv_concat_fusion(num_cols, pca_k):
    """Strategy A: concatenate PCA(embedding) with clinical features, one RF."""
    clin_X = df[num_cols + CAT]
    oof = np.zeros((len(y), 3))
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        pca = PCA(n_components=pca_k, random_state=args.seed).fit(X_emb[tr])
        emb_tr, emb_te = pca.transform(X_emb[tr]), pca.transform(X_emb[te])
        pre = clinical_pre(num_cols).fit(clin_X[tr])
        clin_tr, clin_te = pre.transform(clin_X[tr]), pre.transform(clin_X[te])
        Xtr = np.hstack([emb_tr, clin_tr])
        Xte = np.hstack([emb_te, clin_te])
        m = rf().fit(Xtr, y[tr])
        oof[te] = m.predict_proba(Xte)
    return oof


def stack_probs(prob_list):
    """Strategy B: log-transform each probability block, concatenate, fit a
    multinomial logistic-regression stacker per fold (matches
    late_fusion_correct.py's stack())."""
    Xs = np.hstack([np.log(p + 1e-3) for p in prob_list])
    pred = np.zeros(len(y), dtype=int)
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        pred[te] = LogisticRegression(max_iter=5000, C=1.0).fit(Xs[tr], y[tr]).predict(Xs[te])
    return pred


def boot_pair(pred_a, pred_b, B, seed):
    """Subject-clustered bootstrap for Macro-F1 difference (matches
    04_subject_clustered_stats.py / late_fusion_correct.py's boot_pair)."""
    subjects = np.unique(subj)
    idx_by_subj = {s: np.where(subj == s)[0] for s in subjects}
    rng = np.random.default_rng(seed)
    obs = mf1(y, pred_a) - mf1(y, pred_b)
    diffs = np.empty(B)
    for i in range(B):
        chosen = rng.choice(subjects, len(subjects), replace=True)
        rows = np.concatenate([idx_by_subj[s] for s in chosen])
        diffs[i] = mf1(y[rows], pred_a[rows]) - mf1(y[rows], pred_b[rows])
    p = min(1, max(1 / B, 2 * np.mean(diffs <= 0 if obs > 0 else diffs >= 0)))
    return obs, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), p


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
results = {}
print("\n=== Clinical-only baselines (refit within embedding-CSV folds, for apples-to-apples comparison) ===")
clin_oof = {}
for name, cols in [("full", NUM), ("reduced", RED)]:
    oof = cv_oof_clinical(cols)
    clin_oof[name] = oof
    pred = oof.argmax(1)
    results[f"Clinical_{name}"] = pred
    print(f"Clinical {name:8s} {summarize(y, pred)}")

print("\n=== MRI-embedding-only (for reference / sanity check) ===")
emb_oof = cv_oof_embedding(args.pca_components)
results["MRI_embedding_only"] = emb_oof.argmax(1)
print(f"MRI embedding (PCA-{args.pca_components}) {summarize(y, results['MRI_embedding_only'])}")

print("\n=== Strategy A: feature concatenation (PCA-embedding + clinical, single RF) ===")
for name, cols in [("full", NUM), ("reduced", RED)]:
    oof = cv_concat_fusion(cols, args.pca_components)
    pred = oof.argmax(1)
    results[f"Concat_{name}"] = pred
    print(f"Concat {name:8s} {summarize(y, pred)}")

print("\n=== Strategy B: probability stacking (clinical RF probs + MRI-embedding RF probs, logistic stacker) ===")
for name in ["full", "reduced"]:
    pred = stack_probs([clin_oof[name], emb_oof])
    results[f"Stack_{name}"] = pred
    print(f"Stack {name:8s} {summarize(y, pred)}")
    # comparator: clinical-alone through the SAME stacker (isolates the stacker's own effect)
    pred_clin_only = stack_probs([clin_oof[name]])
    results[f"Stack_{name}_clinonly"] = pred_clin_only
    print(f"  (clinical-through-stacker only: {summarize(y, pred_clin_only)})")

print("\n=== Subject-clustered bootstrap: does embedding-based fusion beat clinical alone? ===")
rows = []
comparisons = [
    ("Concat_full", "Clinical_full"),
    ("Concat_reduced", "Clinical_reduced"),
    ("Stack_full", "Stack_full_clinonly"),
    ("Stack_reduced", "Stack_reduced_clinonly"),
]
for a, b in comparisons:
    obs, lo, hi, p = boot_pair(results[a], results[b], args.n_boot, args.seed)
    sig = "significant" if p < 0.05 else "not significant"
    print(f"BOOT {a} vs {b}: diff={obs:+.4f} [{lo:+.4f}, {hi:+.4f}] p={p:.4f} ({sig})")
    rows.append({"a": a, "b": b, "diff": obs, "ci_lo": lo, "ci_hi": hi, "p": p, "n_boot": args.n_boot})

boot_df = pd.DataFrame(rows)
boot_df.to_csv(f"{args.out_prefix}_bootstrap.csv", index=False)

summary_rows = []
for name, pred in results.items():
    summary_rows.append({
        "Model": name, "MacroF1": mf1(y, pred), "Accuracy": accuracy_score(y, pred),
        "CN_Recall": recall_score(y, pred, labels=L, average=None)[0],
        "EMCI_Recall": recall_score(y, pred, labels=L, average=None)[1],
        "LMCI_Recall": recall_score(y, pred, labels=L, average=None)[2],
    })
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(f"{args.out_prefix}_summary.csv", index=False)

print(f"\nWrote {args.out_prefix}_summary.csv and {args.out_prefix}_bootstrap.csv")
print("\nDone.")
