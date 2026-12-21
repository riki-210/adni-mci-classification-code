"""
Hard majority-vote ensemble across the four MRI-branch architectures
(CNN, ResNet18, ResNet34, VGG16), computed directly from the predicted
labels already logged in paper1_image_predictions.csv by run_baseline.py
(the "improved" run: --disable-minority-aug --class-weight-cap-ratio 1.5).

WHY HARD-VOTE, NOT SOFT-VOTE:
run_baseline.py's append_predictions() only ever logs the argmax predicted
label per scan (columns: Model, Fold, ImageID, True, Pred) -- it does not
persist the per-class softmax probability vector, and the trained model
weights for each fold are deleted right after that fold's evaluation
completes (see the `os.remove(ckpt_path)` at the end of the B.5 loop in
run_baseline.py). That means a genuine soft-vote (probability-averaging)
ensemble is not reconstructable from artifacts on disk without a full
retrain that additionally logs probabilities. This script instead does a
majority vote over the four models' hard predictions, which needs nothing
beyond the existing CSV and zero additional cluster/GPU time.

TIE-BREAKING: with 4 voters and 3 classes, a 2-2 tie is possible (e.g.
CNN+ResNet18 vote CN, ResNet34+VGG16 vote e-MCI). Ties are broken in favor
of VGG16's vote, since VGG16 is the nominal best individual model on
Macro-F1/accuracy in the improved run (Section "Comparative Summary",
Table tab:classical in the manuscript). This is a documented, deterministic
tie-break rule, not an arbitrary one -- report it as such if this ensemble
result is used in the paper.

Usage (run from the same directory/output_folder as run_baseline.py, or
pass --predictions-csv explicitly):

    python3 ensemble_majority_vote.py \
        --predictions-csv results/run_improved/paper1_image_predictions.csv \
        --mcnemar-against results/run_improved/paper1_image_ADNI_results.csv

Outputs:
    - Per-fold and 5-fold-mean Accuracy / Macro-F1 / Precision / Recall for
      the ensemble (note: no AUC, since hard-vote has no probability output).
    - McNemar's test: ensemble vs. each of the four individual models,
      pooled across folds (same style as the existing McNemar comparisons
      in run_baseline.py).
    - Writes paper1_ensemble_majority_vote_results.csv next to the input CSV.
    - Two figures, in the SAME visual style as the existing per-model
      confusion_matrix_<Model>.png and mri_branch_comparison.png produced
      elsewhere in the pipeline, saved into --figures-dir (default:
      figures/ next to --predictions-csv):
        * confusion_matrix_Ensemble.png -- pooled-fold confusion matrix,
          matching confusion_matrix_ResNet34.png etc.
        * mri_branch_comparison_with_ensemble.png -- Accuracy/Macro-F1 bar
          chart for all four architectures plus the ensemble (AUC is
          omitted for this chart since the hard-vote ensemble has none;
          the original 4-model, 3-metric mri_branch_comparison.png is
          left untouched).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)
from statsmodels.stats.contingency_tables import mcnemar

CLASS_NAMES = ["CN", "EMCI", "LMCI"]
REAL_MODELS = ["CNN", "ResNet18", "ResNet34", "VGG16"]
TIE_BREAK_MODEL = "VGG16"


def majority_vote_row(preds_by_model: dict) -> int:
    """preds_by_model: {model_name: predicted_label_int}. Returns the
    majority-vote label, breaking any tie in favor of TIE_BREAK_MODEL's
    own prediction (deterministic, documented above)."""
    votes = list(preds_by_model.values())
    counts = pd.Series(votes).value_counts()
    top_count = counts.max()
    winners = counts[counts == top_count].index.tolist()
    if len(winners) == 1:
        return int(winners[0])
    # Tie: fall back to the designated tie-break model's own vote, if its
    # vote is among the tied winners; otherwise take the first winner
    # (stable, since value_counts() order is deterministic for a given
    # pandas version, but the tie-break model should virtually always be
    # among a 2-way tie of 4 voters).
    tb_pred = preds_by_model.get(TIE_BREAK_MODEL)
    if tb_pred in winners:
        return int(tb_pred)
    return int(winners[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-csv", required=True,
                     help="Path to paper1_image_predictions.csv from the improved run.")
    ap.add_argument("--mcnemar-against", default=None,
                     help="Optional: paper1_image_ADNI_results.csv, only used to print "
                          "individual-model means alongside the ensemble for comparison.")
    ap.add_argument("--out-csv", default=None,
                     help="Where to write per-fold ensemble results. Defaults to "
                          "paper1_ensemble_majority_vote_results.csv next to --predictions-csv.")
    ap.add_argument("--figures-dir", default=None,
                     help="Directory to write the two ensemble figures into. Defaults to "
                          "figures/ next to --predictions-csv (matching where the other "
                          "per-model confusion_matrix_*.png / mri_branch_comparison.png live).")
    ap.add_argument("--no-figures", action="store_true",
                     help="Skip figure generation (e.g. if matplotlib is unavailable on this node).")
    args = ap.parse_args()

    df = pd.read_csv(args.predictions_csv)

    # Defensive: drop any smoke-test rows, exactly as run_baseline.py does
    # before its own McNemar comparison.
    df = df[~df["Model"].astype(str).str.endswith("_QUICKTEST")].copy()

    missing = set(REAL_MODELS) - set(df["Model"].unique())
    if missing:
        print(f"ERROR: predictions CSV is missing rows for: {sorted(missing)}. "
              f"Found models: {sorted(df['Model'].unique())}. "
              f"All four models must have completed all folds before ensembling.",
              file=sys.stderr)
        sys.exit(1)

    # Pivot so each row is one (Fold, ImageID) with one column per model's Pred,
    # plus the (model-agreed) True label.
    pivot_pred = df.pivot_table(index=["Fold", "ImageID"], columns="Model",
                                 values="Pred", aggfunc="first")
    true_lookup = df.drop_duplicates(subset=["Fold", "ImageID"]).set_index(["Fold", "ImageID"])["True"]

    # Sanity check: True label must agree across all four models for a given
    # (Fold, ImageID) -- it's the same scan, so it must be. If not, something
    # is wrong upstream (e.g. a fold-split mismatch between models).
    true_check = df.pivot_table(index=["Fold", "ImageID"], columns="Model",
                                 values="True", aggfunc="first")
    if not (true_check.nunique(axis=1) == 1).all():
        bad = true_check[true_check.nunique(axis=1) != 1]
        print(f"ERROR: {len(bad)} (Fold, ImageID) rows have disagreeing True labels "
              f"across models -- likely a fold-split mismatch between architectures. "
              f"Not safe to ensemble. First few offending rows:\n{bad.head()}",
              file=sys.stderr)
        sys.exit(1)

    pivot_pred = pivot_pred.dropna(subset=REAL_MODELS)
    if len(pivot_pred) != len(true_lookup):
        print(f"WARNING: {len(true_lookup) - len(pivot_pred)} (Fold, ImageID) rows "
              f"dropped due to missing predictions from at least one model for that scan.")

    ensemble_preds = pivot_pred[REAL_MODELS].apply(
        lambda row: majority_vote_row(row.to_dict()), axis=1
    )
    true_labels = true_lookup.loc[pivot_pred.index].astype(int)
    folds = pivot_pred.index.get_level_values("Fold")

    # ---- Per-fold and 5-fold-mean ensemble metrics ----
    per_fold_rows = []
    for fold_i in sorted(folds.unique()):
        mask = folds == fold_i
        y_true = true_labels[mask].values
        y_pred = ensemble_preds[mask].values
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average="macro")
        prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
        report = classification_report(y_true, y_pred, labels=[0, 1, 2],
                                        target_names=CLASS_NAMES, output_dict=True,
                                        zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        print(f"\nFold {fold_i} ensemble (majority vote): Acc={acc:.4f} MacroF1={f1:.4f}")
        print(f"  CN recall={report['CN']['recall']:.3f}  "
              f"EMCI recall={report['EMCI']['recall']:.3f}  "
              f"LMCI recall={report['LMCI']['recall']:.3f}")
        print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())
        per_fold_rows.append({
            "Model": "Ensemble_MajorityVote", "Fold": fold_i,
            "Acc": acc, "F1": f1, "Prec": prec, "Recall": rec,
            "CN_Recall": report["CN"]["recall"],
            "EMCI_Recall": report["EMCI"]["recall"],
            "LMCI_Recall": report["LMCI"]["recall"],
        })

    ensemble_fold_df = pd.DataFrame(per_fold_rows)
    out_csv = args.out_csv or os.path.join(
        os.path.dirname(os.path.abspath(args.predictions_csv)),
        "paper1_ensemble_majority_vote_results.csv",
    )
    ensemble_fold_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 70)
    print("ENSEMBLE SUMMARY (5-fold mean, majority vote across CNN/ResNet18/ResNet34/VGG16)")
    print("=" * 70)
    summary = ensemble_fold_df.agg({
        "Acc": ["mean", "std"], "F1": ["mean", "std"],
        "Prec": ["mean"], "Recall": ["mean"],
        "CN_Recall": ["mean"], "EMCI_Recall": ["mean"], "LMCI_Recall": ["mean"],
    })
    print(summary.to_string())
    print(f"\nWrote per-fold ensemble results to: {out_csv}")
    print("NOTE: no AUC is reported for the ensemble -- majority voting on hard labels "
          "produces no probability output. If AUC is needed for the paper, a soft-vote "
          "(probability-averaging) ensemble requires re-running training with "
          "probabilities logged (see module docstring).")

    if args.mcnemar_against and os.path.exists(args.mcnemar_against):
        indiv = pd.read_csv(args.mcnemar_against)
        indiv = indiv[~indiv["Model"].astype(str).str.endswith("_QUICKTEST")]
        print("\nFor reference -- individual model means (from "
              f"{args.mcnemar_against}):")
        print(indiv[["Model", "Accuracy_Mean", "MacroF1_Mean", "AUC_Mean"]].to_string(index=False))

    # ---- McNemar's test: ensemble vs. each individual model (pooled predictions) ----
    print("\n" + "=" * 70)
    print("McNemar's test: Ensemble (majority vote) vs. each individual model")
    print("=" * 70)
    mcnemar_rows = []
    for model_name in REAL_MODELS:
        model_pred = pivot_pred[model_name].loc[pivot_pred.index]
        y_true = true_labels.values
        y_ens = ensemble_preds.values
        y_model = model_pred.values

        ens_correct = (y_ens == y_true)
        model_correct = (y_model == y_true)

        # 2x2 contingency table: [both correct, ens correct & model wrong;
        #                          ens wrong & model correct, both wrong]
        both_correct = int(np.sum(ens_correct & model_correct))
        ens_only = int(np.sum(ens_correct & ~model_correct))
        model_only = int(np.sum(~ens_correct & model_correct))
        both_wrong = int(np.sum(~ens_correct & ~model_correct))
        table = [[both_correct, ens_only], [model_only, both_wrong]]

        result = mcnemar(table, exact=False, correction=True)
        n = len(y_true)
        sig = result.pvalue < 0.05
        print(f"Ensemble vs. {model_name}: n={n}  statistic={result.statistic:.4f}  "
              f"p={result.pvalue:.4f}  significant_at_0.05={sig}")
        mcnemar_rows.append({
            "Comparison": f"Ensemble vs {model_name}", "n": n,
            "statistic": result.statistic, "p_value": result.pvalue,
            "significant_at_0.05": sig,
        })

    mcnemar_out = os.path.join(
        os.path.dirname(os.path.abspath(args.predictions_csv)),
        "paper1_ensemble_mcnemar_results.csv",
    )
    pd.DataFrame(mcnemar_rows).to_csv(mcnemar_out, index=False)
    print(f"\nWrote McNemar results to: {mcnemar_out}")

    # ---- Figures, matching the existing per-model figure style ----
    if not args.no_figures:
        figures_dir = args.figures_dir or os.path.join(
            os.path.dirname(os.path.abspath(args.predictions_csv)), "figures"
        )
        os.makedirs(figures_dir, exist_ok=True)

        # (1) Pooled-fold confusion matrix for the ensemble, same style as
        # confusion_matrix_ResNet34.png etc. (Blues heatmap, rows=True,
        # cols=Predicted, annotated counts, title "<Model> — Confusion
        # Matrix (pooled folds)").
        cm_pooled = confusion_matrix(true_labels.values, ensemble_preds.values, labels=[0, 1, 2])
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm_pooled, cmap="Blues")
        ax.set_xticks(range(3)); ax.set_xticklabels(CLASS_NAMES)
        ax.set_yticks(range(3)); ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title("Ensemble (Majority Vote) — Confusion Matrix (pooled folds)")
        vmax = cm_pooled.max()
        for i in range(3):
            for j in range(3):
                val = cm_pooled[i, j]
                color = "white" if val > vmax * 0.5 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=12)
        fig.tight_layout()
        cm_path = os.path.join(figures_dir, "confusion_matrix_Ensemble.png")
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)
        print(f"\nWrote confusion matrix figure to: {cm_path}")

        # (2) Accuracy / Macro-F1 comparison across all four architectures
        # plus the ensemble. AUC is omitted here (hard-vote ensemble has
        # none) -- this is a SEPARATE file from the original 4-model,
        # 3-metric mri_branch_comparison.png, which is left untouched.
        if args.mcnemar_against and os.path.exists(args.mcnemar_against):
            indiv = pd.read_csv(args.mcnemar_against)
            indiv = indiv[~indiv["Model"].astype(str).str.endswith("_QUICKTEST")]
            indiv = indiv.set_index("Model").reindex(REAL_MODELS)
            labels = REAL_MODELS + ["Ensemble"]
            acc_vals = list(indiv["Accuracy_Mean"].values) + [summary.loc["mean", "Acc"]]
            f1_vals = list(indiv["MacroF1_Mean"].values) + [summary.loc["mean", "F1"]]

            x = np.arange(len(labels))
            width = 0.35
            fig, ax = plt.subplots(figsize=(9, 6))
            b1 = ax.bar(x - width / 2, acc_vals, width, label="Accuracy", color="tab:blue")
            b2 = ax.bar(x + width / 2, f1_vals, width, label="Macro F1", color="tab:orange")
            ax.set_xticks(x); ax.set_xticklabels(labels)
            ax.set_ylim(0, 1.0)
            ax.set_title("MRI Branch — Accuracy / Macro-F1 by Architecture, "
                          "Including Majority-Vote Ensemble (fold mean)")
            ax.legend()
            for bars in (b1, b2):
                ax.bar_label(bars, fmt="%.2f", padding=2)
            fig.tight_layout()
            cmp_path = os.path.join(figures_dir, "mri_branch_comparison_with_ensemble.png")
            fig.savefig(cmp_path, dpi=150)
            plt.close(fig)
            print(f"Wrote ensemble comparison figure to: {cmp_path}")
        else:
            print("\nSkipped mri_branch_comparison_with_ensemble.png: pass "
                  "--mcnemar-against paper1_image_ADNI_results.csv to generate it "
                  "(needed for the four individual models' Accuracy/Macro-F1).")


if __name__ == "__main__":
    main()
