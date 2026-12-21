"""
03_clinical_matched_baseline_and_circularity.py

Addresses two reviewer complaints at once:

  "Clinical-only results are evaluated at subject level, while imaging results
   are evaluated at scan level, limiting direct comparison."
  "Add clinical-feature exclusion experiments and a matched clinical-only neural
   baseline to assess diagnostic circularity and the contribution of imaging."

This script is pure scikit-learn/CPU (no GPU, no MRI volumes needed) and reads the
SCAN-LEVEL clinical file produced by 01_rebuild_scan_matched_clinical.py, so its
evaluation unit (scans) matches the MRI-only and fusion branches exactly, using
the identical StratifiedGroupKFold subject-level folds (RANDOM_STATE=42).

PART A -- Matched-capacity clinical-only neural baseline
  A small MLP with the SAME structure as the fusion model's post-concatenation head
  in run_fusion.py (Linear(-, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 3)), but
  fed clinical features only (no image branch). This directly answers "does fusion's
  improvement over clinical-only come from a bigger/better classifier head, or from
  the image information itself?" -- a fair architectural comparison the classical
  RF/SVM/XGBoost clinical branch cannot provide since it isn't the same model family
  as the fusion head.

PART B -- Diagnostic-circularity ablation
  Random Forest (matching Section 3.5's config) AND the matched clinical MLP from
  Part A, retrained with:
    (i)   full 10-feature set (baseline, for comparison)
    (ii)  CDGLOBAL + CDRSB removed (the two dominant Random-Forest features per
          Fig. 5, which are themselves close to the diagnostic criterion)
    (iii) CDGLOBAL + CDRSB + FAQTOTAL removed (also drops the behavioral/functional
          proxy, a stricter circularity test)
  A large Macro-F1 drop under (ii)/(iii) would mean the clinical branch's headline
  accuracy is substantially inflated by features that are themselves close to how
  the label was assigned, rather than reflecting an independent biomarker signal.

Usage:
    python 03_clinical_matched_baseline_and_circularity.py \\
        --results-folder /path/to/results \\
        --scan-clinical-csv adni_clinical_scanlevel_matched.csv \\
        --out clinical_matched_and_circularity_results.csv

Requires: adni_image_master_CN_EMCI_LMCI.csv, image_qc_levels.csv (both already
produced by run_baseline.py), and adni_clinical_scanlevel_matched.csv (produced by
01_rebuild_scan_matched_clinical.py) all in --results-folder.
"""

import argparse
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                              roc_auc_score, classification_report)
from sklearn.neural_network import MLPClassifier

RANDOM_STATE = 42
CLASS_NAMES = ["CN", "EMCI", "LMCI"]
QC_UNIQUE_LEVEL_THRESHOLD = 20

FULL_FEATURE_COLS = ["Age", "Sex", "Education", "MMSE", "ADAS11", "ADAS13", "CDGLOBAL", "CDRSB", "FAQTOTAL", "APOE4"]
FEATURE_SETS = {
    "full_10_features": FULL_FEATURE_COLS,
    "no_CDGLOBAL_CDRSB": [c for c in FULL_FEATURE_COLS if c not in ("CDGLOBAL", "CDRSB")],
    "no_CD_and_FAQ": [c for c in FULL_FEATURE_COLS if c not in ("CDGLOBAL", "CDRSB", "FAQTOTAL")],
}


def build_preprocessor(feature_cols):
    numeric = [c for c in feature_cols if c != "Sex"]
    categorical = [c for c in feature_cols if c == "Sex"]
    transformers = [("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                       ("scaler", StandardScaler())]), numeric)]
    if categorical:
        transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                               ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    return ColumnTransformer(transformers)


def evaluate_one_fold(clf_builder, feature_cols, train_df, val_df, le):
    """Fit preprocessing on TRAIN ONLY, then fit+predict the classifier. Returns
    the val predictions/probs/true labels for this fold (scan-level)."""
    preproc = build_preprocessor(feature_cols)
    X_train = preproc.fit_transform(train_df[feature_cols])
    X_val = preproc.transform(val_df[feature_cols])
    y_train = le.transform(train_df["Research_Group"])
    y_val = le.transform(val_df["Research_Group"])

    clf = clf_builder()
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    probs = clf.predict_proba(X_val)
    return y_val, preds, probs


def fold_metrics(y_true, preds, probs):
    acc = accuracy_score(y_true, preds)
    f1 = f1_score(y_true, preds, average="macro")
    prec = precision_score(y_true, preds, average="macro", zero_division=0)
    rec = recall_score(y_true, preds, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
    except ValueError:
        auc = np.nan
    report = classification_report(y_true, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    return {
        "Acc": acc, "F1": f1, "Prec": prec, "Recall": rec, "AUC": auc,
        "CN_Recall": report["CN"]["recall"], "EMCI_Recall": report["EMCI"]["recall"],
        "LMCI_Recall": report["LMCI"]["recall"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-folder", required=True)
    ap.add_argument("--scan-clinical-csv", default="adni_clinical_scanlevel_matched.csv")
    ap.add_argument("--out", default="clinical_matched_and_circularity_results.csv")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    results_folder = args.results_folder

    image_master = pd.read_csv(os.path.join(results_folder, "adni_image_master_CN_EMCI_LMCI.csv"))
    image_master["ImageID_Tag"] = "I" + image_master["ImageID"].astype(str).str.replace("I", "", regex=False).str.strip()

    qc_path = os.path.join(results_folder, "image_qc_levels.csv")
    if not os.path.exists(qc_path):
        raise FileNotFoundError(f"{qc_path} not found -- run run_baseline.py first so QC is cached.")
    qc_df = pd.read_csv(qc_path)
    image_master = image_master.merge(qc_df, on="ImageID_Tag", how="left")
    image_master = image_master[image_master["min_unique_levels"] >= QC_UNIQUE_LEVEL_THRESHOLD].copy()
    qc_pass_ids = set(image_master["ImageID_Tag"])
    print(f"QC-passing scans: {len(qc_pass_ids)}")

    scan_clinical_path = os.path.join(results_folder, args.scan_clinical_csv)
    if not os.path.exists(scan_clinical_path):
        raise FileNotFoundError(
            f"{scan_clinical_path} not found -- run 01_rebuild_scan_matched_clinical.py first."
        )
    scan_clinical = pd.read_csv(scan_clinical_path)
    scan_clinical = scan_clinical[scan_clinical["ImageID_Tag"].isin(qc_pass_ids)].copy()
    print(f"Scan-level clinical rows after intersecting with QC-passing scans: {len(scan_clinical)} "
          f"| subjects: {scan_clinical['PTID'].nunique()}")

    le = LabelEncoder().fit(CLASS_NAMES)

    subject_df = scan_clinical[["PTID", "Research_Group"]].drop_duplicates("PTID")
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=RANDOM_STATE)
    fold_indices = list(cv.split(subject_df["PTID"], subject_df["Research_Group"], groups=subject_df["PTID"]))

    def rf_builder():
        return RandomForestClassifier(n_estimators=100, criterion="gini", random_state=RANDOM_STATE)

    def mlp_builder(input_dim):
        # Matches run_fusion.py's FusionModel head: Linear(-, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 3).
        # sklearn's MLPClassifier doesn't expose dropout directly; alpha (L2) is used as the closest
        # analogue for regularization strength, noted explicitly in the manuscript if this is reported.
        return MLPClassifier(hidden_layer_sizes=(128,), activation="relu", alpha=1e-4,
                              max_iter=500, random_state=RANDOM_STATE, early_stopping=True,
                              validation_fraction=0.15)

    models = {
        "RandomForest": lambda fc: rf_builder(),
        "MatchedClinicalMLP": lambda fc: mlp_builder(len(fc)),
    }

    all_rows = []
    for feature_set_name, feature_cols in FEATURE_SETS.items():
        for model_name, builder_factory in models.items():
            print(f"\n=== {model_name} | feature set: {feature_set_name} ({len(feature_cols)} features) ===")
            for fold_i, (train_subj_idx, val_subj_idx) in enumerate(fold_indices, start=1):
                train_ptids = subject_df.iloc[train_subj_idx]["PTID"].values
                val_ptids = subject_df.iloc[val_subj_idx]["PTID"].values
                train_df = scan_clinical[scan_clinical["PTID"].isin(train_ptids)]
                val_df = scan_clinical[scan_clinical["PTID"].isin(val_ptids)]

                y_val, preds, probs = evaluate_one_fold(
                    lambda: builder_factory(feature_cols), feature_cols, train_df, val_df, le
                )
                metrics = fold_metrics(y_val, preds, probs)
                print(f"  Fold {fold_i}: MacroF1={metrics['F1']:.4f} Acc={metrics['Acc']:.4f} AUC={metrics['AUC']:.4f}")

                all_rows.append({"Model": model_name, "FeatureSet": feature_set_name, "Fold": fold_i,
                                  "N_Features": len(feature_cols), **metrics})

    results_df = pd.DataFrame(all_rows)
    out_path = os.path.join(results_folder, args.out)
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved per-fold results: {out_path}")

    summary = results_df.groupby(["Model", "FeatureSet"]).agg(
        MacroF1_Mean=("F1", "mean"), MacroF1_Std=("F1", "std"),
        Acc_Mean=("Acc", "mean"), AUC_Mean=("AUC", "mean"),
    ).reset_index()
    print("\n" + "=" * 30 + " SUMMARY " + "=" * 30)
    print(summary.to_string(index=False))

    summary_path = os.path.join(results_folder, "clinical_matched_and_circularity_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Saved summary: {summary_path}")

    # Explicit circularity read-out: Macro-F1 drop from full features to each reduced set.
    print("\n--- Diagnostic-circularity read-out (Macro-F1 drop from full 10-feature set) ---")
    for model_name in models:
        full_f1 = summary[(summary["Model"] == model_name) & (summary["FeatureSet"] == "full_10_features")]["MacroF1_Mean"].iloc[0]
        for fs in ["no_CDGLOBAL_CDRSB", "no_CD_and_FAQ"]:
            reduced_f1 = summary[(summary["Model"] == model_name) & (summary["FeatureSet"] == fs)]["MacroF1_Mean"].iloc[0]
            drop = full_f1 - reduced_f1
            print(f"  {model_name}: full={full_f1:.4f} -> {fs}={reduced_f1:.4f}  (drop={drop:+.4f}, "
                  f"{100*drop/full_f1:.1f}% relative)")


if __name__ == "__main__":
    main()
