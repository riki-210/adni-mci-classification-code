"""
02_ablation_2x2_augmentation_weighting.py

Addresses the reviewer's core methodological complaint:

  "The main methodological claim -- that targeted augmentation and inverse-frequency
   weighting interact destructively -- is not established by the reported ablation,
   which lacks augmentation-only and unweighted controls."

The manuscript's Table 3 currently has only 3 rows (aug+uncapped-weight = collapse,
no-aug+uncapped-weight = 0.431, no-aug+capped-weight = 0.4375/final). This script
runs the full factorial so the interaction claim is actually demonstrated rather
than inferred from an incomplete grid:

    augmentation  in {off, on}
    weighting     in {none, uncapped inverse-frequency, capped 1.5x}
    => 6 configurations x N_SEEDS seeds x 5 folds

Architecture, preprocessing, CV protocol, and hyperparameters are copied verbatim
from run_baseline.py's ResNet34 branch (same percentile-triplet slicing, same
StratifiedGroupKFold subject-level folds at RANDOM_STATE=42, same optimizer /
OneCycleLR / discriminative LR, same multi-view TTA evaluation) -- only the
augmentation flag and the class-weight computation are varied, and a fresh
--seed reseeds model init + minibatch order (NOT the fold split, which must stay
fixed at 42 across all 6 configs for a fair comparison).

A configuration is flagged "COLLAPSED" if any class's recall falls below
--collapse-threshold (default 0.05) in a given fold, matching the definition of
class collapse used in Section 3.3 of the manuscript.

Usage:
    python 02_ablation_2x2_augmentation_weighting.py \\
        --project-root ~/adni_project/data/ADNI_Project \\
        --processed-root ~/adni_project/data/processed \\
        --epochs 30 --folds 5 --seeds 42 43 44 \\
        --out ablation_2x2_results.csv

Output columns: Augmentation, Weighting, Seed, Fold, Acc, F1, Prec, Recall, AUC,
                 CN_Recall, EMCI_Recall, LMCI_Recall, Collapsed
Resumable: re-running skips (Augmentation, Weighting, Seed, Fold) rows already in --out.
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
                     help="Same project root run_baseline.py uses (contains results/).")
parser.add_argument("--processed-root", type=str, required=True,
                     help="Folder containing the preprocessed .npy volumes.")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--folds", type=int, default=5)
parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44],
                     help="Seeds for model init / minibatch order. The subject-level fold "
                          "split itself always uses RANDOM_STATE=42 regardless of this list, "
                          "so every config/seed is evaluated on the identical held-out subjects.")
parser.add_argument("--collapse-threshold", type=float, default=0.05,
                     help="A fold counts as 'collapsed' if any class recall falls below this.")
parser.add_argument("--out", type=str, default="ablation_2x2_results.csv",
                     help="Output CSV filename, written under <project-root>/results/.")
parser.add_argument("--quick", action="store_true", help="Smoke test: 1 epoch, 2 folds, 1 seed.")
args = parser.parse_args()

FOLD_SPLIT_RANDOM_STATE = 42  # fixed across all configs/seeds -- do not vary

project_root = args.project_root
results_folder = os.path.join(project_root, "results")
checkpoint_folder = os.path.join(project_root, "checkpoints", "ablation_2x2")
os.makedirs(checkpoint_folder, exist_ok=True)

EPOCHS = 1 if args.quick else args.epochs
N_FOLDS = 2 if args.quick else args.folds
SEEDS = [args.seeds[0]] if args.quick else args.seeds

# ----------------------------------------------------------------------------
# GPU auto-select (identical approach to run_baseline.py)
# ----------------------------------------------------------------------------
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

# ----------------------------------------------------------------------------
# Load image master + apply the SAME cached QC exclusion as run_baseline.py
# ----------------------------------------------------------------------------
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
        f"cached -- this guarantees the ablation uses IDENTICAL QC exclusion to the main results."
    )
qc_df = pd.read_csv(qc_cache_path)
image_master = image_master.merge(qc_df, on="ImageID_Tag", how="left")
image_master = image_master[image_master["min_unique_levels"] >= QC_UNIQUE_LEVEL_THRESHOLD].copy()
print(f"Images after QC: {len(image_master)} | subjects: {image_master['PTID'].nunique()}")

subject_df = image_master[["PTID", "Research_Group"]].drop_duplicates("PTID")
cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SPLIT_RANDOM_STATE)
fold_indices = list(cv.split(subject_df["PTID"], subject_df["Research_Group"], groups=subject_df["PTID"]))

# ----------------------------------------------------------------------------
# Preprocessing / augmentation helpers (verbatim from run_baseline.py)
# ----------------------------------------------------------------------------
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

minority_augment = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=15),
    T.RandomResizedCrop(size=IMG_SIZE, scale=(0.8, 1.0)),
    T.ColorJitter(brightness=0.1, contrast=0.1),
    GaussianNoise(sigma=0.01),
])

class ADNITripletDataset(Dataset):
    def __init__(self, df, augment_minority, minority_labels=(1, 2), jitter=JITTER):
        self.df = df.reset_index(drop=True)
        self.augment_minority = augment_minority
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
        if self.augment_minority and label in self.minority_labels:
            x = minority_augment(x)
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
    """mode in {'none', 'uncapped', 'capped'}"""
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

# ----------------------------------------------------------------------------
# Result logging (resumable)
# ----------------------------------------------------------------------------
out_path = os.path.join(results_folder, args.out)
RESULT_COLS = ["Augmentation", "Weighting", "Seed", "Fold", "Acc", "F1", "Prec", "Recall", "AUC",
               "CN_Recall", "EMCI_Recall", "LMCI_Recall", "Collapsed"]

def load_completed():
    if os.path.exists(out_path):
        return pd.read_csv(out_path)
    return pd.DataFrame(columns=RESULT_COLS)

def append_row(row):
    df = load_completed()
    key = (row["Augmentation"], row["Weighting"], row["Seed"], row["Fold"])
    mask = ~((df["Augmentation"] == key[0]) & (df["Weighting"] == key[1]) &
              (df["Seed"] == key[2]) & (df["Fold"] == key[3]))
    df = pd.concat([df[mask], pd.DataFrame([row])], ignore_index=True)
    df.to_csv(out_path, index=False)

def ckpt_path(aug, weight_mode, seed, fold_i):
    return os.path.join(checkpoint_folder, f"aug{aug}_w{weight_mode}_seed{seed}_fold{fold_i}.pt")

# ----------------------------------------------------------------------------
# Train + evaluate one (augmentation, weighting, seed, fold) cell
# ----------------------------------------------------------------------------
def train_and_eval_one_cell(augment, weight_mode, seed, fold_i, train_df, val_df):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_resnet34().to(DEVICE)
    train_ds = ADNITripletDataset(train_df, augment_minority=augment)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    class_weights = compute_class_weights(train_df["Label"].values, weight_mode)

    param_groups, max_lrs = get_param_groups(model)
    optimizer = torch.optim.Adam(param_groups, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lrs, total_steps=EPOCHS * len(train_loader))
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    cpath = ckpt_path(augment, weight_mode, seed, fold_i)
    start_epoch, best_val_f1, best_state = 0, -1, None
    if os.path.exists(cpath):
        ckpt = torch.load(cpath, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"]); optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"]); scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch, best_val_f1, best_state = ckpt["epoch"] + 1, ckpt["best_val_f1"], ckpt["best_state"]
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

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for _, row in val_df.iterrows():
                volume = np.load(row["Local_NPY_Path"]).astype(np.float32)
                s, e = get_informative_slice_range(volume)
                idxs = sample_triplet_indices(s, e, jitter=0)
                x = torch.from_numpy(np.stack([volume[i] for i in idxs], axis=0)).unsqueeze(0).to(DEVICE)
                x = normalize_for_pretrained(x)
                val_preds.append(model(x).argmax(1).item())
                val_true.append(int(row["Label"]))
        val_f1 = f1_score(val_true, val_preds, average="macro")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            import copy
            best_state = copy.deepcopy(model.state_dict())

        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
                    "best_val_f1": best_val_f1, "best_state": best_state}, cpath)
        print(f"    Epoch {epoch+1}/{EPOCHS}  Val Macro-F1: {val_f1:.4f}")

    model.load_state_dict(best_state)

    # Multi-view TTA evaluation, identical to run_baseline.py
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

# ----------------------------------------------------------------------------
# Main loop: 2 (augmentation) x 3 (weighting) x len(SEEDS) x N_FOLDS
# ----------------------------------------------------------------------------
CONFIGS = [(aug, w) for aug in [False, True] for w in ["none", "uncapped", "capped"]]

for augment, weight_mode in CONFIGS:
    for seed in SEEDS:
        for fold_i, (train_subj_idx, val_subj_idx) in enumerate(fold_indices, start=1):
            completed = load_completed()
            already = ((completed["Augmentation"] == augment) & (completed["Weighting"] == weight_mode) &
                       (completed["Seed"] == seed) & (completed["Fold"] == fold_i)).any()
            if already:
                print(f"[aug={augment} weight={weight_mode} seed={seed} fold={fold_i}] already done, skipping.")
                continue

            train_ptids = subject_df.iloc[train_subj_idx]["PTID"].values
            val_ptids = subject_df.iloc[val_subj_idx]["PTID"].values
            train_df = image_master[image_master["PTID"].isin(train_ptids)]
            val_df = image_master[image_master["PTID"].isin(val_ptids)]

            print(f"\n=== aug={augment} weight={weight_mode} seed={seed} fold={fold_i} ===")
            max_retries, wait_s = 20, 180
            for attempt in range(1, max_retries + 1):
                try:
                    metrics = train_and_eval_one_cell(augment, weight_mode, seed, fold_i, train_df, val_df)
                    break
                except torch.cuda.OutOfMemoryError as e:
                    print(f"  CUDA OOM attempt {attempt}/{max_retries}: {e}")
                    del e; gc.collect(); torch.cuda.empty_cache()
                    if attempt == max_retries:
                        raise
                    time.sleep(wait_s)

            row = {"Augmentation": augment, "Weighting": weight_mode, "Seed": seed, "Fold": fold_i, **metrics}
            append_row(row)
            print(f"  RESULT: MacroF1={metrics['F1']:.4f} CN_rec={metrics['CN_Recall']:.3f} "
                  f"EMCI_rec={metrics['EMCI_Recall']:.3f} LMCI_rec={metrics['LMCI_Recall']:.3f} "
                  f"{'*** COLLAPSED ***' if metrics['Collapsed'] else ''}")

print("\nAll ablation cells complete (or resumed to this point).")

final = load_completed()
summary = final.groupby(["Augmentation", "Weighting"]).agg(
    MacroF1_Mean=("F1", "mean"), MacroF1_Std=("F1", "std"),
    CN_Recall_Mean=("CN_Recall", "mean"), EMCI_Recall_Mean=("EMCI_Recall", "mean"),
    LMCI_Recall_Mean=("LMCI_Recall", "mean"),
    Collapse_Rate=("Collapsed", "mean"),  # fraction of (seed, fold) cells that collapsed
).reset_index()
print("\n" + "=" * 30 + " 2x2(x3) ABLATION SUMMARY " + "=" * 30)
print(summary.to_string(index=False))
summary.to_csv(os.path.join(results_folder, "ablation_2x2_summary.csv"), index=False)
