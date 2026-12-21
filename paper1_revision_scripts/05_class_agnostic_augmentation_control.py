"""
05_class_agnostic_augmentation_control.py

The decisive mechanism control flagged in the manuscript's remaining TO-RUN box
(Section 3.3): does augmenting only e-MCI/l-MCI images harm training because the
augmentation is CONDITIONED ON THE LABEL (a "transform signature -> not-CN" shortcut),
or because the transforms themselves (flips/crops/jitter on unregistered slices) are
harmful regardless of which images they're applied to?

This is a direct adaptation of your own 02_ablation_2x2_augmentation_weighting.py --
same architecture (ResNet34), same data pipeline, same CV protocol, same optimizer/
schedule/TTA evaluation. Two things are different from that script:

  1. THREE augmentation arms instead of two:
       - "none"             : no augmentation (matches Table 4's "None" rows)
       - "class_conditional": current behaviour, e-MCI/l-MCI only (matches Table 4's
                               "Class-conditional" rows)
       - "class_agnostic"   : NEW -- identical transforms applied to ALL THREE classes,
                               including CN
  2. Weighting is fixed at "capped" (1.5x) throughout, since 02's completed run already
     showed weighting doesn't matter (Section 3.3) -- there is no need to cross it with
     augmentation again here.

Interpretation once this finishes (fill in Table 4's last row and Section 4.3):
  - If "class_agnostic" performs like "none" (no collapse, Macro-F1 ~0.42), the harm is
    specific to CONDITIONING augmentation on the label -- a shortcut-learning story.
  - If "class_agnostic" ALSO collapses like "class_conditional" (Macro-F1 ~0.27-0.28),
    the transforms themselves are harmful on this unregistered, multi-vendor data,
    regardless of which class they're applied to -- change the recommendation to
    "don't use this augmentation set on unregistered slices" rather than "don't
    condition augmentation on the label".

Requires: your GPU/cluster, the .npy volumes, and image_qc_levels.csv already cached
by a run_baseline.py run (exactly as 02_ablation_2x2_augmentation_weighting.py requires).

Usage (mirrors 02's CLI exactly):
  python 05_class_agnostic_augmentation_control.py \\
      --project-root ~/adni_project/data/ADNI_Project \\
      --processed-root ~/adni_project/data/processed \\
      --epochs 30 --folds 5 --seeds 42 43 44 45 46 47 48 49 50 51 \\
      --out class_agnostic_control_results.csv

Resumable exactly like 02_...py: re-running skips (Augmentation, Seed, Fold) rows
already in --out, and per-cell checkpoints survive walltime limits.

Submit as a PBS job the same way as ablation_2x2_full.pbs (copy it, s/02_ablation.../05_class_agnostic.../,
s/--seeds 42 43 44/--seeds 42 43 44 45 46 47 48 49 50 51/). 10 seeds x 3 arms x 5 folds
= 150 runs, roughly 1.7x the size of the completed ablation_2x2 job.
"""

import argparse
import os
import re
import gc
import time
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--project-root", type=str, required=True,
                     help="Same project root run_baseline.py / 02_ablation... use (contains results/).")
parser.add_argument("--processed-root", type=str, required=True,
                     help="Folder containing the preprocessed .npy volumes.")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--folds", type=int, default=5)
parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51],
                     help=">=10 seeds recommended, per the manuscript's TO-RUN box. The fold split "
                          "itself always uses RANDOM_STATE=42 regardless of this list.")
parser.add_argument("--collapse-threshold", type=float, default=0.05)
parser.add_argument("--out", type=str, default="class_agnostic_control_results.csv",
                     help="Output CSV filename, written under <project-root>/results/.")
parser.add_argument("--quick", action="store_true", help="Smoke test: 1 epoch, 2 folds, 1 seed.")
args = parser.parse_args()

FOLD_SPLIT_RANDOM_STATE = 42
WEIGHT_MODE = "capped"  # fixed -- see module docstring

project_root = args.project_root
results_folder = os.path.join(project_root, "results")
checkpoint_folder = os.path.join(project_root, "checkpoints",
                                  "class_agnostic_control_quicktest" if args.quick else "class_agnostic_control")
os.makedirs(checkpoint_folder, exist_ok=True)

EPOCHS = 1 if args.quick else args.epochs
N_FOLDS = 2 if args.quick else args.folds
SEEDS = [args.seeds[0]] if args.quick else args.seeds


def _select_best_gpu():
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], text=True)
        free_by_idx = {}
        for line in out.strip().splitlines():
            idx_str, free_str = line.split(",")
            free_by_idx[int(idx_str.strip())] = int(free_str.strip())
        if free_by_idx:
            best_idx = max(free_by_idx, key=free_by_idx.get)
            os.environ["CUDA_VISIBLE_DEVICES"] = str(best_idx)
            print(f"GPU auto-select: choosing GPU {best_idx} ({free_by_idx[best_idx]} MiB free)")
    except Exception as e:
        print(f"GPU auto-select failed ({e}); leaving as-is.")


if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    _select_best_gpu()

import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as tv_models
import torchvision.transforms as T
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                              roc_auc_score, classification_report)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

IMG_SIZE = (208, 176)
NUM_CLASSES = 3
BATCH_SIZE = 64
CLASS_NAMES = ["CN", "EMCI", "LMCI"]
JITTER = 2
N_EVAL_VIEWS = 5
QC_UNIQUE_LEVEL_THRESHOLD = 20

LABEL_ALIASES = {
    "CN": "CN", "NORMAL": "CN", "CONTROL": "CN",
    "EMCI": "EMCI", "E-MCI": "EMCI", "EARLYMCI": "EMCI", "EARLY_MCI": "EMCI",
    "LMCI": "LMCI", "L-MCI": "LMCI", "LATEMCI": "LMCI", "LATE_MCI": "LMCI",
}


def normalize_adni_label(value):
    key = re.sub(r"\s+", "", str(value)).upper()
    if key not in LABEL_ALIASES:
        raise ValueError(f"Unknown ADNI label {value!r}. Expected CN, EMCI, or LMCI.")
    return LABEL_ALIASES[key]


local_data_root = Path(args.processed_root)
if not local_data_root.exists() or not any(local_data_root.rglob("*.npy")):
    raise FileNotFoundError(f"No .npy files found under {local_data_root}.")

npy_index = defaultdict(list)
for p in local_data_root.rglob("*.npy"):
    npy_index[p.name].append(p)


def resolve_npy_path(image_id_tag):
    candidates = npy_index.get(f"{image_id_tag}.npy", [])
    return str(candidates[0]) if candidates else None


image_master = pd.read_csv(os.path.join(results_folder, "adni_image_master_CN_EMCI_LMCI.csv"))
image_master["ImageID_Tag"] = "I" + image_master["ImageID"].astype(str).str.replace("I", "", regex=False).str.strip()
image_master["Local_NPY_Path"] = image_master["ImageID_Tag"].apply(resolve_npy_path)
image_master = image_master[image_master["Local_NPY_Path"].notna()].copy()
image_master["Research_Group_Normalized"] = image_master["Research_Group"].apply(normalize_adni_label)
label_map = {c: i for i, c in enumerate(CLASS_NAMES)}
image_master["Label"] = image_master["Research_Group_Normalized"].map(label_map)

qc_cache_path = os.path.join(results_folder, "image_qc_levels.csv")
if not os.path.exists(qc_cache_path):
    raise FileNotFoundError(
        f"{qc_cache_path} not found. Run run_baseline.py first (even --quick) so the QC scan is "
        f"cached -- this guarantees this control uses IDENTICAL QC exclusion to the main results."
    )
qc_df = pd.read_csv(qc_cache_path)
image_master = image_master.merge(qc_df, on="ImageID_Tag", how="left")
image_master = image_master[image_master["min_unique_levels"] >= QC_UNIQUE_LEVEL_THRESHOLD].copy()
print(f"Images after QC: {len(image_master)} | subjects: {image_master['PTID'].nunique()}")

subject_df = image_master[["PTID", "Research_Group"]].drop_duplicates("PTID")
cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SPLIT_RANDOM_STATE)
fold_indices = list(cv.split(subject_df["PTID"], subject_df["Research_Group"], groups=subject_df["PTID"]))


def get_informative_slice_range(volume, threshold_frac=0.05):
    slice_means = volume.reshape(volume.shape[0], -1).mean(axis=1)
    threshold = slice_means.max() * threshold_frac
    informative = np.where(slice_means > threshold)[0]
    if len(informative) == 0:
        return 0, volume.shape[0] - 1
    return int(informative.min()), int(informative.max())


def sample_triplet_indices(start, end, jitter=0, rng=None):
    rng = rng or np.random
    span = end - start
    base = [start + int(round(span * p)) for p in (0.25, 0.50, 0.75)]
    if jitter > 0:
        base = [int(np.clip(b + rng.randint(-jitter, jitter + 1), start, end)) for b in base]
    return base


class GaussianNoise:
    def __init__(self, sigma=0.01): self.sigma = sigma
    def __call__(self, x): return x + torch.randn_like(x) * self.sigma


augment_transform = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=15),
    T.RandomResizedCrop(size=IMG_SIZE, scale=(0.8, 1.0)),
    T.ColorJitter(brightness=0.1, contrast=0.1),
    GaussianNoise(sigma=0.01),
])


class ADNITripletDataset(Dataset):
    """augment_mode in {'none', 'class_conditional', 'class_agnostic'}."""

    def __init__(self, df, augment_mode, minority_labels=(1, 2), jitter=JITTER):
        self.df = df.reset_index(drop=True)
        self.augment_mode = augment_mode
        self.minority_labels = minority_labels
        self.jitter = jitter

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        volume = np.load(row["Local_NPY_Path"]).astype(np.float32)
        start, end = get_informative_slice_range(volume)
        idxs = sample_triplet_indices(start, end, jitter=self.jitter)
        img = np.stack([volume[i] for i in idxs], axis=0)
        x = torch.from_numpy(img)
        label = int(row["Label"])
        do_augment = (
            self.augment_mode == "class_agnostic"
            or (self.augment_mode == "class_conditional" and label in self.minority_labels)
        )
        if do_augment:
            x = augment_transform(x)
        return x, label


def load_multiview_batch(npy_path, n_views=N_EVAL_VIEWS, jitter=JITTER, seed=0):
    volume = np.load(npy_path).astype(np.float32)
    start, end = get_informative_slice_range(volume)
    rng = np.random.RandomState(seed)
    views = [np.stack([volume[i] for i in sample_triplet_indices(start, end, jitter=jitter, rng=rng)], axis=0)
             for _ in range(n_views)]
    return torch.from_numpy(np.stack(views, axis=0))


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalize_for_pretrained(x):
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


def build_resnet34():
    m = tv_models.resnet34(weights=tv_models.ResNet34_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m


def compute_class_weights(labels, mode):
    if mode == "none":
        return None
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    weights = counts.sum() / (NUM_CLASSES * counts)
    if mode == "capped":
        min_w = weights.min()
        weights = np.minimum(weights, min_w * 1.5)
    return torch.tensor(weights, dtype=torch.float32)


def get_param_groups(model, head_lr=1e-4, backbone_lr=1e-5):
    head_params = [p for n, p in model.named_parameters() if n.startswith("fc")]
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc")]
    return [{"params": backbone_params, "lr": backbone_lr}, {"params": head_params, "lr": head_lr}], \
           [backbone_lr, head_lr]


out_path = os.path.join(results_folder, args.out)
RESULT_COLS = ["Augmentation", "Seed", "Fold", "Acc", "F1", "Prec", "Recall", "AUC",
               "CN_Recall", "EMCI_Recall", "LMCI_Recall", "Collapsed"]


def load_completed():
    if os.path.exists(out_path):
        return pd.read_csv(out_path)
    return pd.DataFrame(columns=RESULT_COLS)


def append_row(row):
    df = load_completed()
    key = (row["Augmentation"], row["Seed"], row["Fold"])
    mask = ~((df["Augmentation"] == key[0]) & (df["Seed"] == key[1]) & (df["Fold"] == key[2]))
    df = pd.concat([df[mask], pd.DataFrame([row])], ignore_index=True)
    df.to_csv(out_path, index=False)


def ckpt_path(aug_mode, seed, fold_i):
    return os.path.join(checkpoint_folder, f"aug-{aug_mode}_seed{seed}_fold{fold_i}.pt")


def train_and_eval_one_cell(aug_mode, seed, fold_i, train_df, val_df):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_resnet34().to(DEVICE)
    train_ds = ADNITripletDataset(train_df, augment_mode=aug_mode)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    class_weights = compute_class_weights(train_df["Label"].values, WEIGHT_MODE)

    param_groups, max_lrs = get_param_groups(model)
    optimizer = torch.optim.Adam(param_groups, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lrs, total_steps=EPOCHS * len(train_loader))
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    cpath = ckpt_path(aug_mode, seed, fold_i)
    start_epoch = 0
    if os.path.exists(cpath):
        ckpt = torch.load(cpath, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"]); optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"]); scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = ckpt["epoch"] + 1
        print(f"    Resuming from epoch {start_epoch}")

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            xb = normalize_for_pretrained(xb)
            optimizer.zero_grad()
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                logits = model(xb)
                cw = class_weights.to(DEVICE) if class_weights is not None else None
                loss = Fnn.cross_entropy(logits, yb, weight=cw)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); scheduler.step()

        # Fixed schedule, no per-epoch validation-based checkpoint selection --
        # matches run_baseline.py's / 06_seed_variance_architectures.py's bias-free
        # protocol (and the manuscript's stated "evaluated once on the final
        # weights" methodology). Checkpoint is saved purely for walltime-limit
        # resume, not for picking a "best" epoch.
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict()}, cpath)
        print(f"    [{aug_mode} seed={seed} fold={fold_i}] epoch {epoch+1}/{EPOCHS} done")

    # Evaluate the FINAL-epoch weights directly -- no best_state reload.
    model.eval()
    preds, probs, true = [], [], []
    with torch.no_grad():
        for _, row in val_df.iterrows():
            views = load_multiview_batch(row["Local_NPY_Path"]).to(DEVICE)
            views = normalize_for_pretrained(views)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                out = torch.softmax(model(views), dim=1)
            avg_prob = out.float().mean(dim=0).cpu().numpy()
            preds.append(int(avg_prob.argmax())); probs.append(avg_prob); true.append(int(row["Label"]))
    true, preds, probs = np.array(true), np.array(preds), np.array(probs)

    acc = accuracy_score(true, preds)
    f1 = f1_score(true, preds, average="macro")
    prec = precision_score(true, preds, average="macro", zero_division=0)
    rec = recall_score(true, preds, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(true, probs, multi_class="ovr", average="macro")
    except ValueError:
        auc = np.nan
    report = classification_report(true, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    per_class_recall = {c: report[c]["recall"] for c in CLASS_NAMES}
    collapsed = any(r < args.collapse_threshold for r in per_class_recall.values())

    if os.path.exists(cpath):
        os.remove(cpath)

    return {"Acc": acc, "F1": f1, "Prec": prec, "Recall": rec, "AUC": auc,
            "CN_Recall": per_class_recall["CN"], "EMCI_Recall": per_class_recall["EMCI"],
            "LMCI_Recall": per_class_recall["LMCI"], "Collapsed": collapsed}


AUG_MODES = ["none", "class_conditional", "class_agnostic"]

for aug_mode in AUG_MODES:
    for seed in SEEDS:
        for fold_i, (train_subj_idx, val_subj_idx) in enumerate(fold_indices, start=1):
            completed = load_completed()
            already = ((completed["Augmentation"] == aug_mode) & (completed["Seed"] == seed) &
                       (completed["Fold"] == fold_i)).any()
            if already:
                print(f"[aug={aug_mode} seed={seed} fold={fold_i}] already done, skipping.")
                continue

            train_ptids = subject_df.iloc[train_subj_idx]["PTID"].values
            val_ptids = subject_df.iloc[val_subj_idx]["PTID"].values
            train_df = image_master[image_master["PTID"].isin(train_ptids)]
            val_df = image_master[image_master["PTID"].isin(val_ptids)]

            print(f"\n=== aug={aug_mode} seed={seed} fold={fold_i} ===")
            max_retries, wait_s = 20, 180
            for attempt in range(1, max_retries + 1):
                try:
                    metrics = train_and_eval_one_cell(aug_mode, seed, fold_i, train_df, val_df)
                    break
                except torch.cuda.OutOfMemoryError as e:
                    print(f"  CUDA OOM attempt {attempt}/{max_retries}: {e}")
                    del e; gc.collect(); torch.cuda.empty_cache()
                    if attempt == max_retries:
                        raise
                    time.sleep(wait_s)

            row = {"Augmentation": aug_mode, "Seed": seed, "Fold": fold_i, **metrics}
            append_row(row)
            print(f"  RESULT: MacroF1={metrics['F1']:.4f} CN_rec={metrics['CN_Recall']:.3f} "
                  f"EMCI_rec={metrics['EMCI_Recall']:.3f} LMCI_rec={metrics['LMCI_Recall']:.3f} "
                  f"{'*** COLLAPSED ***' if metrics['Collapsed'] else ''}")

print("\nAll class-agnostic-control cells complete (or resumed to this point).")

final = load_completed()
summary = final.groupby(["Augmentation"]).agg(
    MacroF1_Mean=("F1", "mean"), MacroF1_Std=("F1", "std"),
    CN_Recall_Mean=("CN_Recall", "mean"), EMCI_Recall_Mean=("EMCI_Recall", "mean"),
    LMCI_Recall_Mean=("LMCI_Recall", "mean"),
    Collapse_Rate=("Collapsed", "mean"),
).reset_index()
print("\n" + "=" * 30 + " CLASS-AGNOSTIC CONTROL SUMMARY " + "=" * 30)
print(summary.to_string(index=False))
summary.to_csv(os.path.join(results_folder, "class_agnostic_control_summary.csv"), index=False)
