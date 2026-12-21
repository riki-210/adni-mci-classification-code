"""
One-time cleanup: removes the ResNet18 fold 1 & 2 entries that were accidentally
written using the SMOKE TEST's 2-fold split (1 epoch, wrong subject grouping)
instead of the real run's 5-fold split. These entries are invalid and must be
removed so ResNet18 folds 1 & 2 get retrained correctly with the real split.

Safe to run multiple times (no-op if already cleaned).

Usage:
    python3 clean_contaminated_results.py
"""
import os
import pandas as pd

results_folder = os.path.expanduser("~/adni_project/data/ADNI_Project/results")

targets = [
    ("paper1_image_fold_results.csv", ["Model", "Fold"]),
    ("paper1_image_predictions.csv", ["Model", "Fold"]),
]

for fname, cols in targets:
    path = os.path.join(results_folder, fname)
    if not os.path.exists(path):
        print(f"{fname}: not found, skipping.")
        continue
    df = pd.read_csv(path)
    before = len(df)
    mask = (df["Model"] == "ResNet18") & (df["Fold"].isin([1, 2]))
    removed = int(mask.sum())
    df = df[~mask]
    df.to_csv(path, index=False)
    print(f"{fname}: removed {removed} contaminated rows (ResNet18 fold 1/2), {before} -> {len(df)} rows")

# Also drop any checkpoint that might exist for ResNet18 fold 1/2 (there shouldn't be
# one, since a completed fold always deletes its checkpoint, but check just in case).
checkpoint_folder = os.path.expanduser("~/adni_project/data/ADNI_Project/checkpoints")
for fold_i in [1, 2]:
    ckpt = os.path.join(checkpoint_folder, f"ResNet18_fold{fold_i}.pt")
    if os.path.exists(ckpt):
        os.remove(ckpt)
        print(f"Removed stray checkpoint: {ckpt}")

print("\nDone. ResNet18 folds 1 and 2 will retrain from scratch (with the correct "
      "5-fold split) on the next run of run_baseline.py.")
