"""
04_subject_clustered_stats.py

Addresses:
  "Statistical interpretation also requires correction: McNemar's tests on
   correct/incorrect predictions do not directly establish Macro-F1 improvements,
   and repeated scans from the same participant introduce dependence that is not
   adequately addressed."

McNemar's test (as used throughout the manuscript) treats every SCAN as an
independent Bernoulli trial and tests agreement on a 2x2 correct/incorrect table --
it doesn't test the actual headline metric (Macro-F1), and pooling folds ignores
that scans from the same subject are correlated (a model that's wrong about one of
a subject's scans is more likely to be wrong about that subject's other scans too).

This script instead computes, for pooled out-of-fold predictions:
  1. A subject-CLUSTERED bootstrap 95% CI for Macro-F1 of each model: resample
     SUBJECTS (not scans) with replacement, pool that resample's scans, recompute
     Macro-F1. This respects the within-subject correlation structure.
  2. A paired subject-clustered bootstrap test for the Macro-F1 DIFFERENCE between
     two named models (e.g. Ensemble vs VGG16, or Fusion vs ResNet34-MRI-only):
     for each bootstrap resample of subjects, compute Macro-F1 for BOTH models on
     that resample's pooled scans and take the difference; the two-sided p-value is
     the fraction of bootstrap differences that cross zero, doubled.

This directly tests the metric the paper actually reports (Macro-F1) and accounts
for subject-level clustering, complementing (not necessarily replacing) the
existing McNemar's tests.

INPUT FORMAT: a predictions CSV with columns [Model, Fold, ImageID (or ImageID_Tag),
True, Pred] -- exactly the format run_baseline.py / run_fusion.py already write
(paper1_image_predictions.csv, fusion_predictions.csv). You also need a PTID lookup
(adni_image_master_CN_EMCI_LMCI.csv has ImageID_Tag -> PTID).

Usage (single-model CI):
    python 04_subject_clustered_stats.py \\
        --predictions-csv results/paper1_image_predictions.csv \\
        --ptid-map-csv results/adni_image_master_CN_EMCI_LMCI.csv \\
        --models VGG16 ResNet34 ResNet18 CNN \\
        --n-boot 2000 --seed 42 --out results/clustered_macro_f1_ci.csv

Usage (paired comparison, e.g. two different prediction files/models):
    python 04_subject_clustered_stats.py \\
        --predictions-csv results/paper1_image_predictions.csv \\
        --predictions-csv-b results/fusion_predictions.csv \\
        --ptid-map-csv results/adni_image_master_CN_EMCI_LMCI.csv \\
        --model-a ResNet34 --model-b Fusion \\
        --n-boot 2000 --seed 42 --out results/clustered_paired_test.csv
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

CLASS_LABELS_HINT = None  # inferred from data unless --labels is passed


def load_ptid_map(ptid_map_csv):
    df = pd.read_csv(ptid_map_csv)
    df["ImageID_Tag"] = "I" + df["ImageID"].astype(str).str.replace("I", "", regex=False).str.strip()
    return df[["ImageID_Tag", "PTID"]].drop_duplicates("ImageID_Tag")


def pooled_predictions(pred_csv, model_name, ptid_map):
    df = pd.read_csv(pred_csv)
    df = df[df["Model"] == model_name].copy()
    if df.empty:
        raise ValueError(f"No rows for Model == {model_name!r} in {pred_csv}")
    id_col = "ImageID" if "ImageID" in df.columns else "ImageID_Tag"
    df = df.drop_duplicates(subset=id_col, keep="last")  # pooled out-of-fold predictions, one row per scan
    df = df.rename(columns={id_col: "ImageID_Tag"})
    df = df.merge(ptid_map, on="ImageID_Tag", how="left")
    if df["PTID"].isna().any():
        n_missing = df["PTID"].isna().sum()
        print(f"WARNING: {n_missing} scans in {model_name} predictions had no PTID match and are dropped.")
        df = df.dropna(subset=["PTID"])
    return df[["ImageID_Tag", "PTID", "True", "Pred"]]


def _build_subject_index(df):
    """Precompute, once, a {PTID -> (true_array, pred_array)} lookup plus an integer-coded
    subject array per row, so each bootstrap draw is just array concatenation instead of
    a pandas boolean filter repeated n_subjects times (which is what made the naive version
    too slow to finish -- O(n_boot * n_subjects) full-dataframe scans)."""
    subjects = df["PTID"].unique()
    subj_to_idx = {s: i for i, s in enumerate(subjects)}
    true_arr = df["True"].to_numpy()
    pred_arr = df["Pred"].to_numpy()
    row_subj_code = df["PTID"].map(subj_to_idx).to_numpy()

    # Group row positions by subject once.
    groups = [None] * len(subjects)
    order = np.argsort(row_subj_code, kind="stable")
    sorted_codes = row_subj_code[order]
    boundaries = np.searchsorted(sorted_codes, np.arange(len(subjects) + 1))
    for i in range(len(subjects)):
        groups[i] = order[boundaries[i]:boundaries[i + 1]]

    return subjects, groups, true_arr, pred_arr


def _macro_f1_from_row_indices(row_idx, true_arr, pred_arr, labels):
    if len(row_idx) == 0:
        return np.nan
    return f1_score(true_arr[row_idx], pred_arr[row_idx], average="macro", labels=labels)


def cluster_bootstrap_ci(df, n_boot, seed, labels):
    rng = np.random.RandomState(seed)
    subjects, groups, true_arr, pred_arr = _build_subject_index(df)
    n_subj = len(subjects)
    point_estimate = f1_score(df["True"], df["Pred"], average="macro", labels=labels)

    boot_f1s = np.empty(n_boot)
    subj_positions = np.arange(n_subj)
    for b in range(n_boot):
        sampled_positions = rng.choice(subj_positions, size=n_subj, replace=True)
        row_idx = np.concatenate([groups[i] for i in sampled_positions])
        boot_f1s[b] = _macro_f1_from_row_indices(row_idx, true_arr, pred_arr, labels)
    lo, hi = np.percentile(boot_f1s, [2.5, 97.5])
    return point_estimate, lo, hi, boot_f1s


def paired_cluster_bootstrap_test(df_a, df_b, n_boot, seed, labels):
    """df_a and df_b must share the same PTID universe (same subjects, same folds/
    subjects held out) -- this compares two MODELS scored on the same subjects, not
    two arbitrary datasets. Subjects present in only one of the two are dropped with
    a warning, since the paired resample must draw from a common denominator."""
    subjects_a = set(df_a["PTID"].unique())
    subjects_b = set(df_b["PTID"].unique())
    common = sorted(subjects_a & subjects_b)
    if len(common) < len(subjects_a) or len(common) < len(subjects_b):
        print(f"WARNING: {len(subjects_a - subjects_b)} subjects only in A, "
              f"{len(subjects_b - subjects_a)} only in B -- restricting the paired test to "
              f"the {len(common)} subjects common to both.")
    df_a = df_a[df_a["PTID"].isin(common)]
    df_b = df_b[df_b["PTID"].isin(common)]

    observed_diff = (f1_score(df_a["True"], df_a["Pred"], average="macro", labels=labels) -
                      f1_score(df_b["True"], df_b["Pred"], average="macro", labels=labels))

    # Build both subject indices over the SAME subject ordering so one sampled index
    # array of subject positions can be applied to both models' row groups.
    common_arr = np.array(common)
    subj_to_pos = {s: i for i, s in enumerate(common_arr)}

    def build_groups_fixed_order(df):
        true_arr = df["True"].to_numpy()
        pred_arr = df["Pred"].to_numpy()
        row_subj_code = df["PTID"].map(subj_to_pos).to_numpy()
        groups = [np.empty(0, dtype=int) for _ in range(len(common_arr))]
        order = np.argsort(row_subj_code, kind="stable")
        sorted_codes = row_subj_code[order]
        boundaries = np.searchsorted(sorted_codes, np.arange(len(common_arr) + 1))
        for i in range(len(common_arr)):
            groups[i] = order[boundaries[i]:boundaries[i + 1]]
        return groups, true_arr, pred_arr

    groups_a, true_a, pred_a = build_groups_fixed_order(df_a)
    groups_b, true_b, pred_b = build_groups_fixed_order(df_b)

    rng = np.random.RandomState(seed)
    n_subj = len(common_arr)
    subj_positions = np.arange(n_subj)

    boot_diffs = np.empty(n_boot)
    for b in range(n_boot):
        sampled_positions = rng.choice(subj_positions, size=n_subj, replace=True)
        idx_a = np.concatenate([groups_a[i] for i in sampled_positions])
        idx_b = np.concatenate([groups_b[i] for i in sampled_positions])
        f1_a = _macro_f1_from_row_indices(idx_a, true_a, pred_a, labels)
        f1_b = _macro_f1_from_row_indices(idx_b, true_b, pred_b, labels)
        boot_diffs[b] = f1_a - f1_b

    # Two-sided bootstrap p-value: fraction of bootstrap diffs on the far side of 0
    # relative to the observed diff's sign, doubled (standard percentile-bootstrap approach).
    if observed_diff >= 0:
        p_one_sided = np.mean(boot_diffs <= 0)
    else:
        p_one_sided = np.mean(boot_diffs >= 0)
    p_value = min(1.0, 2 * p_one_sided)
    if p_value == 0.0:
        # None of the n_boot resamples crossed zero -- report the bootstrap's resolution
        # limit rather than a literal (and misleading) p=0.
        p_value = 1.0 / len(boot_diffs)

    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return observed_diff, lo, hi, p_value, boot_diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-csv", required=True)
    ap.add_argument("--predictions-csv-b", default=None,
                     help="If the second model's predictions live in a different file "
                          "(e.g. fusion_predictions.csv vs paper1_image_predictions.csv). "
                          "Defaults to --predictions-csv if omitted.")
    ap.add_argument("--ptid-map-csv", required=True)
    ap.add_argument("--models", nargs="+", default=None,
                     help="Compute a subject-clustered Macro-F1 CI for each of these models "
                          "(single-model mode).")
    ap.add_argument("--model-a", default=None, help="Paired-test mode: first model name.")
    ap.add_argument("--model-b", default=None, help="Paired-test mode: second model name.")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--labels", nargs="+", type=int, default=[0, 1, 2],
                     help="Integer class labels present in True/Pred columns (default 0,1,2 = CN,EMCI,LMCI).")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ptid_map = load_ptid_map(args.ptid_map_csv)

    rows = []

    if args.models:
        print(f"Single-model mode: subject-clustered Macro-F1 CI for {args.models}")
        for model_name in args.models:
            df = pooled_predictions(args.predictions_csv, model_name, ptid_map)
            point, lo, hi, _ = cluster_bootstrap_ci(df, args.n_boot, args.seed, args.labels)
            print(f"  {model_name}: MacroF1={point:.4f}  95% cluster-bootstrap CI=[{lo:.4f}, {hi:.4f}] "
                  f"(n_scans={len(df)}, n_subjects={df['PTID'].nunique()})")
            rows.append({"Model": model_name, "MacroF1": point, "CI_low": lo, "CI_high": hi,
                         "N_scans": len(df), "N_subjects": df["PTID"].nunique(), "N_boot": args.n_boot})

    if args.model_a and args.model_b:
        pred_csv_b = args.predictions_csv_b or args.predictions_csv
        print(f"\nPaired mode: {args.model_a} (from {args.predictions_csv}) vs "
              f"{args.model_b} (from {pred_csv_b})")
        df_a = pooled_predictions(args.predictions_csv, args.model_a, ptid_map)
        df_b = pooled_predictions(pred_csv_b, args.model_b, ptid_map)
        diff, lo, hi, p_value, _ = paired_cluster_bootstrap_test(df_a, df_b, args.n_boot, args.seed, args.labels)
        significant = p_value < 0.05
        print(f"  MacroF1({args.model_a}) - MacroF1({args.model_b}) = {diff:+.4f}")
        print(f"  95% cluster-bootstrap CI of difference: [{lo:+.4f}, {hi:+.4f}]")
        print(f"  Two-sided cluster-bootstrap p-value: {p_value:.4g}  "
              f"{'SIGNIFICANT (p<0.05)' if significant else 'not significant'}")
        rows.append({"Model": f"{args.model_a}_vs_{args.model_b}", "MacroF1_diff": diff,
                     "CI_low": lo, "CI_high": hi, "p_value": p_value, "significant": significant,
                     "N_boot": args.n_boot})

    if not rows:
        raise SystemExit("Nothing to do -- pass --models for CIs, and/or --model-a/--model-b for a paired test.")

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
