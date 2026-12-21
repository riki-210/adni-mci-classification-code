"""
Paper 1 — Hybrid Fusion Model (ADNI, CN/EMCI/LMCI)

Feature-level fusion of MRI imaging (ResNet34 backbone, percentile-triplet slices,
same preprocessing as run_baseline.py) with per-subject ADNI clinical/cognitive
features (Age, Sex, Education, MMSE, ADAS11, ADAS13, CDRSB, FAQTOTAL, APOE4).

This is a SEPARATE script from run_baseline.py — it does not modify or overwrite
anything from the baseline run. It reads the same shared INPUT files (image/clinical
master CSVs, QC cache) but writes all of its own outputs to results/run_<tag>/
(default tag: "fusion") and checkpoints/run_<tag>/, so it can never collide with
the baseline or "improved" run's results.

Design rationale (see project doc for full context):
  - Late-fusion (averaging two independently-trained models' outputs) was considered
    too weak a result to publish on its own.
  - Full attention-based cross-modal fusion is reserved for Paper 2's novel
    contribution, per the confirmed thesis narrative arc.
  - This script implements the middle ground: a genuine joint model — a ResNet34
    image encoder (512-dim penultimate embedding) concatenated with the clinical
    feature vector, feeding a small MLP head, trained end-to-end. This is a real
    hybrid model result for Paper 1 that also hands Paper 2 a concrete fusion
    baseline to beat.
  - Carries forward the class-weight-cap (1.5x) + disabled minority-augmentation
    configuration that was validated as the best MRI-branch configuration.
  - Uses the SAME RANDOM_STATE=42 / StratifiedGroupKFold subject-level split logic
    as run_baseline.py, so folds are directly comparable (same subjects held out
    in each fold) to the unimodal MRI and clinical branch results.

Usage:
    python3 run_fusion.py                                  # full run (30 epochs, 5 folds)
    python3 run_fusion.py --quick                           # smoke test: 1 epoch, 2 folds
    python3 run_fusion.py --epochs 30 --folds 5 --run-tag fusion
"""

import sys
import os
import argparse
import warnings
import time
import gc
warnings.filterwarnings("ignore")

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 0. CONFIG
# ----------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--project-root", type=str,
                     default=os.environ.get("ADNI_PROJECT_ROOT",
                                             os.path.expanduser("~/adni_project/data/ADNI_Project")))
parser.add_argument("--processed-root", type=str,
                     default=os.environ.get("ADNI_PROCESSED_ROOT",
                                             os.path.expanduser("~/adni_project/data/processed")))
parser.add_argument("--quick", action="store_true", help="Smoke test: 1 epoch, 2 folds")
parser.add_argument("--epochs", type=int, default=None)
parser.add_argument("--folds", type=int, default=None)
parser.add_argument("--class-weight-cap-ratio", type=float, default=1.5)
parser.add_argument("--enable-minority-aug", action="store_true",
                     help="Re-enable the EMCI/LMCI-targeted augmentation (disabled by default, "
                          "matching the validated best MRI-branch configuration).")
parser.add_argument("--run-tag", type=str, default="fusion",
                     help="Outputs go to results/run_<tag>/ and checkpoints/run_<tag>/. "
                          "Default 'fusion' keeps this fully separate from run_baseline.py's outputs.")
args = parser.parse_args()

RANDOM_STATE = 42

project_root = args.project_root
results_folder = os.path.join(project_root, "results")
os.makedirs(results_folder, exist_ok=True)

output_folder = os.path.join(results_folder, f"run_{args.run_tag}")
checkpoint_folder = os.path.join(project_root, "checkpoints", f"run_{args.run_tag}")
figures_folder = os.path.join(output_folder, "figures")
os.makedirs(output_folder, exist_ok=True)
os.makedirs(checkpoint_folder, exist_ok=True)
os.makedirs(figures_folder, exist_ok=True)

# ----------------------------------------------------------------------------
# GPU auto-selection (same approach validated in run_baseline.py)
# ----------------------------------------------------------------------------
def _select_best_gpu():
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        free_by_idx = {}
        for line in out.strip().splitlines():
            idx_str, free_str = line.split(",")
            free_by_idx[int(idx_str.strip())] = int(free_str.strip())
        if not free_by_idx:
            print("GPU auto-select: nvidia-smi returned no GPUs; leaving CUDA_VISIBLE_DEVICES unset.")
            return
        best_idx = max(free_by_idx, key=free_by_idx.get)
        print(f"GPU auto-select: free memory per GPU (MiB): {free_by_idx}")
        print(f"GPU auto-select: choosing GPU {best_idx} ({free_by_idx[best_idx]} MiB free)")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(best_idx)
    except Exception as e:
        print(f"GPU auto-select failed ({e}); leaving CUDA_VISIBLE_DEVICES as-is.")

if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    _select_best_gpu()
else:
    print(f"CUDA_VISIBLE_DEVICES already set to '{os.environ['CUDA_VISIBLE_DEVICES']}', respecting it as-is.")

print("=" * 80)
print("ADNI Paper 1 — Hybrid Fusion Model (ResNet34 image encoder + clinical features)")
print("project_root:", project_root)
print("output_folder (this run's results):", output_folder)
print("=" * 80)

QUICK_SMOKE_TEST = args.quick
EPOCHS = args.epochs if args.epochs is not None else (1 if QUICK_SMOKE_TEST else 30)
N_FOLDS = args.folds if args.folds is not None else (2 if QUICK_SMOKE_TEST else 5)
DISABLE_MINORITY_AUG = not args.enable_minority_aug
CLASS_WEIGHT_CAP_RATIO = args.class_weight_cap_ratio

print("Epochs:", EPOCHS, "| Folds:", N_FOLDS)
print("Minority-class augmentation disabled:", DISABLE_MINORITY_AUG)
print("Class-weight cap ratio:", CLASS_WEIGHT_CAP_RATIO)

# ----------------------------------------------------------------------------
# 1. Load image master + QC exclusion (identical logic/RANDOM_STATE to run_baseline.py,
#    so subject_df and fold_indices come out identical to the MRI-branch run)
# ----------------------------------------------------------------------------
import re
import copy
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as tv_models
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                              roc_auc_score, confusion_matrix, classification_report)

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

local_data_root = Path(args.processed_root)
if not local_data_root.exists() or not any(local_data_root.rglob("*.npy")):
    raise FileNotFoundError(f"No .npy files found under {local_data_root}.")

npy_index = defaultdict(list)
for p in local_data_root.rglob("*.npy"):
    npy_index[p.name].append(p)
print("Local .npy files found:", sum(len(v) for v in npy_index.values()))

def resolve_npy_path(image_id_tag):
    candidates = npy_index.get(f"{image_id_tag}.npy", [])
    return str(candidates[0]) if candidates else None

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

image_master = pd.read_csv(os.path.join(results_folder, "adni_image_master_CN_EMCI_LMCI.csv"))
image_master["ImageID_Tag"] = "I" + image_master["ImageID"].astype(str).str.replace("I", "", regex=False).str.strip()
image_master["Local_NPY_Path"] = image_master["ImageID_Tag"].apply(resolve_npy_path)
image_master = image_master[image_master["Local_NPY_Path"].notna()].copy()
image_master["Research_Group_Normalized"] = image_master["Research_Group"].apply(normalize_adni_label)
label_map = {c: i for i, c in enumerate(CLASS_NAMES)}
image_master["Label"] = image_master["Research_Group_Normalized"].map(label_map)
print("Images available locally (pre-QC):", len(image_master), "| subjects:", image_master["PTID"].nunique())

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

def count_unique_levels(img_slice, n_bins=256):
    quantized = (np.clip(img_slice, 0, 1) * (n_bins - 1)).astype(np.int32)
    return len(np.unique(quantized))

qc_cache_path = os.path.join(results_folder, "image_qc_levels.csv")
if os.path.exists(qc_cache_path):
    print("Loading cached QC scan results...")
    qc_df = pd.read_csv(qc_cache_path)
else:
    # Should already exist from run_baseline.py's earlier run; scan fresh only if missing.
    print("QC cache not found — running full-dataset QC scan...")
    qc_rows = []
    for i, row in image_master.iterrows():
        volume = np.load(row["Local_NPY_Path"]).astype(np.float32)
        start, end = get_informative_slice_range(volume)
        idxs = sample_triplet_indices(start, end, jitter=0)
        min_levels = min(count_unique_levels(volume[i2]) for i2 in idxs)
        qc_rows.append({"ImageID_Tag": row["ImageID_Tag"], "min_unique_levels": min_levels})
    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(qc_cache_path, index=False)

image_master = image_master.merge(qc_df, on="ImageID_Tag", how="left")
image_master = image_master[image_master["min_unique_levels"] >= QC_UNIQUE_LEVEL_THRESHOLD].copy()
print(f"Images remaining after QC: {len(image_master)} | subjects: {image_master['PTID'].nunique()}")

# ----------------------------------------------------------------------------
# 2. Load clinical data and merge (per-subject clinical row broadcast across
#    that subject's scans — each scan+clinical-vector pair is one fusion sample)
# ----------------------------------------------------------------------------
clinical_df = pd.read_csv(os.path.join(results_folder, "adni_clinical_master_CN_EMCI_LMCI.csv"))
FEATURE_COLS = ["Age", "Sex", "Education", "MMSE", "ADAS11", "ADAS13", "CDGLOBAL", "CDRSB", "FAQTOTAL", "APOE4"]
FEATURE_COLS = [c for c in FEATURE_COLS if c in clinical_df.columns]
print("Clinical feature columns used:", FEATURE_COLS)

clinical_subset = clinical_df[["PTID"] + FEATURE_COLS].drop_duplicates("PTID")

# image_master (ADNI image metadata) already has its own Age/Sex columns, which
# collide with the clinical master's Age/Sex — an unsuffixed merge would silently
# rename both to Age_x/Age_y, Sex_x/Sex_y instead of erroring. Drop image_master's
# copies first so the merge cleanly uses the clinical master's values (the ones
# FEATURE_COLS/the preprocessor actually expect) under their plain names.
overlap_cols = [c for c in FEATURE_COLS if c in image_master.columns]
if overlap_cols:
    print(f"Dropping image_master's own copies of {overlap_cols} before merge "
          f"(using the clinical master's values instead).")
    image_master = image_master.drop(columns=overlap_cols)

n_before_merge = len(image_master)
image_master = image_master.merge(clinical_subset, on="PTID", how="inner")
print(f"Fusion dataset: {len(image_master)}/{n_before_merge} scans matched to a clinical record "
      f"| subjects: {image_master['PTID'].nunique()}")

subject_df = image_master[["PTID", "Research_Group"]].drop_duplicates("PTID")
cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
fold_indices = list(cv.split(subject_df["PTID"], subject_df["Research_Group"], groups=subject_df["PTID"]))

# ----------------------------------------------------------------------------
# 3. Dataset, model, training helpers
# ----------------------------------------------------------------------------
import torchvision.transforms as T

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

class ADNIFusionDataset(Dataset):
    """Training dataset: one jittered percentile triplet + the scan's clinical
    feature vector (already preprocessed/transformed for this fold) per sample."""
    def __init__(self, df, clinical_matrix, augment_minority=True, minority_labels=(1, 2), jitter=JITTER):
        assert len(df) == len(clinical_matrix)
        self.df = df.reset_index(drop=True)
        self.clinical_matrix = np.asarray(clinical_matrix, dtype=np.float32)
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
        x_img = torch.from_numpy(img)
        label = int(row["Label"])
        if self.augment_minority and label in self.minority_labels:
            x_img = minority_augment(x_img)
        x_clin = torch.from_numpy(self.clinical_matrix[idx])
        return x_img, x_clin, label

def load_multiview_batch(npy_path, n_views=N_EVAL_VIEWS, jitter=JITTER, seed=0):
    volume = np.load(npy_path).astype(np.float32)
    start, end = get_informative_slice_range(volume)
    rng = np.random.RandomState(seed)
    views = []
    for _ in range(n_views):
        idxs = sample_triplet_indices(start, end, jitter=jitter, rng=rng)
        views.append(np.stack([volume[i] for i in idxs], axis=0))
    return torch.from_numpy(np.stack(views, axis=0))

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def normalize_for_pretrained(x):
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)

def make_clinical_preprocessor():
    numeric_features = [c for c in FEATURE_COLS if c != "Sex"]
    categorical_features = [c for c in FEATURE_COLS if c == "Sex"]
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
    ]) if categorical_features else ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
    ])

class FusionModel(nn.Module):
    """ResNet34 image encoder (512-dim embedding) concatenated with the clinical
    feature vector, fed through a small MLP head. Backbone is ImageNet-pretrained;
    everything is fine-tuned jointly end-to-end."""
    def __init__(self, clinical_dim, hidden=128, dropout=0.3):
        super().__init__()
        backbone = tv_models.resnet34(weights=tv_models.ResNet34_Weights.IMAGENET1K_V1)
        self.image_dim = backbone.fc.in_features  # 512
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(self.image_dim + clinical_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, NUM_CLASSES),
        )

    def forward(self, x_img, x_clin):
        img_feat = self.backbone(x_img)
        combined = torch.cat([img_feat, x_clin], dim=1)
        return self.head(combined)

def get_param_groups(model, backbone_lr=1e-5, head_lr=1e-4):
    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    return [{"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr}]

def compute_class_weights(labels, cap_ratio=None):
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    weights = counts.sum() / (NUM_CLASSES * counts)
    if cap_ratio is not None:
        min_w = weights.min()
        weights = np.minimum(weights, min_w * cap_ratio)
    return torch.tensor(weights, dtype=torch.float32)

def checkpoint_path(fold_i):
    return os.path.join(checkpoint_folder, f"Fusion_fold{fold_i}.pt")

def results_log_path():
    return os.path.join(output_folder, "fusion_fold_results.csv")

def load_completed_results():
    p = results_log_path()
    if os.path.exists(p):
        return pd.read_csv(p)
    return pd.DataFrame(columns=["Model", "Fold", "Acc", "F1", "Prec", "Recall", "AUC",
                                  "CN_Recall", "EMCI_Recall", "LMCI_Recall"])

def append_result(fold_i, metrics):
    df = load_completed_results()
    df = df[~((df["Model"] == "Fusion") & (df["Fold"] == fold_i))]
    df = pd.concat([df, pd.DataFrame([{"Model": "Fusion", "Fold": fold_i, **metrics}])], ignore_index=True)
    df.to_csv(results_log_path(), index=False)

def predictions_log_path():
    return os.path.join(output_folder, "fusion_predictions.csv")

def append_predictions(fold_i, image_ids, true, preds):
    df = pd.DataFrame({"Model": "Fusion", "Fold": fold_i, "ImageID": image_ids, "True": true, "Pred": preds})
    p = predictions_log_path()
    if os.path.exists(p):
        existing = pd.read_csv(p)
        existing = existing[~((existing["Model"] == "Fusion") & (existing["Fold"] == fold_i))]
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(p, index=False)

# ----------------------------------------------------------------------------
# 4. Train + evaluate one fold
# ----------------------------------------------------------------------------
def train_one_fold(fold_i, train_df, val_df, epochs=EPOCHS):
    """CHECKPOINT-SELECTION-BIAS FIX (applied during revision, matching the
    identical fix in run_baseline.py): val_df is used ONLY for the final
    post-training evaluation (evaluate_fold_multiview, called on this
    function's return value), never during training. This function trains
    for exactly `epochs` epochs unconditionally and returns whatever the
    model looks like at the end -- no more picking the epoch that happened
    to score best on the same data later reported as the fold's result."""
    ckpt_path = checkpoint_path(fold_i)

    preprocessor = make_clinical_preprocessor()
    train_clinical = preprocessor.fit_transform(train_df[FEATURE_COLS])
    val_clinical = preprocessor.transform(val_df[FEATURE_COLS])
    clinical_dim = train_clinical.shape[1]

    model = FusionModel(clinical_dim=clinical_dim).to(DEVICE)

    train_ds = ADNIFusionDataset(train_df, train_clinical, augment_minority=(not DISABLE_MINORITY_AUG))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    class_weights = compute_class_weights(train_df["Label"].values, cap_ratio=CLASS_WEIGHT_CAP_RATIO)

    optimizer = torch.optim.Adam(get_param_groups(model))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[1e-5, 1e-4], total_steps=epochs * len(train_loader)
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    start_epoch = 0

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = ckpt["epoch"] + 1
        print(f"  [Fusion fold {fold_i}] Resuming from epoch {start_epoch}")

    for epoch in range(start_epoch, epochs):
        model.train()
        for x_img, x_clin, yb in train_loader:
            x_img, x_clin, yb = x_img.to(DEVICE), x_clin.to(DEVICE), yb.to(DEVICE)
            x_img = normalize_for_pretrained(x_img)
            optimizer.zero_grad()
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                logits = model(x_img, x_clin)
                loss = Fnn.cross_entropy(logits, yb, weight=class_weights.to(logits.device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        # Checkpointed every epoch for OOM-retry/walltime resume only -- NOT
        # evaluated against val_df and NOT compared against any "best".
        torch.save({
            "epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
        }, ckpt_path)
        print(f"  [Fusion fold {fold_i}] Epoch {epoch+1}/{epochs} complete.")

    return model, preprocessor, val_clinical

def evaluate_fold_multiview(model, df, val_clinical, n_views=N_EVAL_VIEWS):
    model.eval()
    preds, probs, true = [], [], []
    with torch.no_grad():
        for j, (_, row) in enumerate(df.iterrows()):
            views = load_multiview_batch(row["Local_NPY_Path"], n_views=n_views).to(DEVICE)
            views = normalize_for_pretrained(views)
            x_clin = torch.from_numpy(val_clinical[j:j+1].astype(np.float32)).repeat(n_views, 1).to(DEVICE)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                out = torch.softmax(model(views, x_clin), dim=1)
            avg_prob = out.float().mean(dim=0).cpu().numpy()
            preds.append(int(avg_prob.argmax()))
            probs.append(avg_prob)
            true.append(int(row["Label"]))
    return np.array(true), np.array(preds), np.array(probs)

# ----------------------------------------------------------------------------
# 5. Main loop — one fold at a time, OOM-aware retry, checkpoint/resume
# ----------------------------------------------------------------------------
print(f"\n{'='*20} Fusion (ResNet34 + Clinical) {'='*20}")
completed = load_completed_results()

for fold_i, (train_subj_idx, val_subj_idx) in enumerate(fold_indices, start=1):
    already_done = ((completed["Model"] == "Fusion") & (completed["Fold"] == fold_i)).any()
    if already_done:
        print(f"Fold {fold_i}: already completed, skipping.")
        continue

    train_ptids = subject_df.iloc[train_subj_idx]["PTID"].values
    val_ptids = subject_df.iloc[val_subj_idx]["PTID"].values
    train_df = image_master[image_master["PTID"].isin(train_ptids)]
    val_df = image_master[image_master["PTID"].isin(val_ptids)]

    max_oom_retries = 20
    retry_wait_seconds = 180
    for attempt in range(1, max_oom_retries + 1):
        try:
            model, preprocessor, val_clinical = train_one_fold(fold_i, train_df, val_df, epochs=EPOCHS)
            break
        except torch.cuda.OutOfMemoryError as e:
            print(f"[Fusion fold {fold_i}] CUDA OOM on attempt {attempt}/{max_oom_retries}: {e}")
            del e
            gc.collect()
            torch.cuda.empty_cache()
            if attempt == max_oom_retries:
                print(f"[Fusion fold {fold_i}] Giving up after {max_oom_retries} OOM retries.")
                raise
            print(f"[Fusion fold {fold_i}] Waiting {retry_wait_seconds}s, then resuming from last checkpoint...")
            time.sleep(retry_wait_seconds)

    true, preds, probs = evaluate_fold_multiview(model, val_df, val_clinical)

    acc = accuracy_score(true, preds)
    f1 = f1_score(true, preds, average="macro")
    prec = precision_score(true, preds, average="macro", zero_division=0)
    rec = recall_score(true, preds, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(true, probs, multi_class="ovr", average="macro")
    except ValueError:
        auc = np.nan

    report = classification_report(true, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    cm = confusion_matrix(true, preds)

    print(f"Fold {fold_i} DONE (multi-view TTA): Acc={acc:.4f} MacroF1={f1:.4f} AUC={auc:.4f}")
    print(f"  CN recall={report['CN']['recall']:.3f}  EMCI recall={report['EMCI']['recall']:.3f}  LMCI recall={report['LMCI']['recall']:.3f}")
    print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())

    append_result(fold_i, {
        "Acc": acc, "F1": f1, "Prec": prec, "Recall": rec, "AUC": auc,
        "CN_Recall": report["CN"]["recall"], "EMCI_Recall": report["EMCI"]["recall"], "LMCI_Recall": report["LMCI"]["recall"]
    })
    append_predictions(fold_i, val_df["ImageID_Tag"].values, true, preds)

    ckpt_path = checkpoint_path(fold_i)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

print("\nAll folds complete (or resumed to this point).")

# ----------------------------------------------------------------------------
# 6. Aggregate + compare against unimodal MRI-only (same architecture, ResNet34)
# ----------------------------------------------------------------------------
fold_results = pd.read_csv(results_log_path())
summary = fold_results.groupby("Model").agg(
    Accuracy_Mean=("Acc", "mean"), Accuracy_Std=("Acc", "std"),
    MacroF1_Mean=("F1", "mean"), MacroF1_Std=("F1", "std"),
    Precision_Mean=("Prec", "mean"), Recall_Mean=("Recall", "mean"), AUC_Mean=("AUC", "mean"),
).reset_index()
summary.to_csv(os.path.join(output_folder, "fusion_ADNI_results.csv"), index=False)
print("\n" + "=" * 30 + " FUSION SUMMARY " + "=" * 30)
print(summary.to_string(index=False))

# Compare against the unimodal ResNet34 MRI-only results from the "improved" run,
# if available (does NOT modify that run's files — read-only comparison).
improved_results_path = os.path.join(results_folder, "run_improved", "paper1_image_ADNI_results.csv")
if os.path.exists(improved_results_path):
    unimodal = pd.read_csv(improved_results_path)
    resnet34_unimodal = unimodal[unimodal["Model"] == "ResNet34"]
    if len(resnet34_unimodal):
        print("\nFor reference — unimodal ResNet34 (MRI-only, run_improved):")
        print(resnet34_unimodal.to_string(index=False))
        print("\nFusion (ResNet34 + Clinical) vs unimodal ResNet34 (MRI-only) — Macro-F1 mean:")
        print(f"  Fusion:          {summary['MacroF1_Mean'].iloc[0]:.4f}")
        print(f"  MRI-only:        {resnet34_unimodal['MacroF1_Mean'].iloc[0]:.4f}")

        from statsmodels.stats.contingency_tables import mcnemar
        fusion_preds = pd.read_csv(predictions_log_path())
        image_preds_path = os.path.join(results_folder, "run_improved", "paper1_image_predictions.csv")
        if os.path.exists(image_preds_path):
            image_preds = pd.read_csv(image_preds_path)
            image_preds = image_preds[image_preds["Model"] == "ResNet34"]

            def pooled_correctness(df, name):
                sub = df.sort_values(["Fold", "ImageID"]).drop_duplicates(subset="ImageID", keep="last")
                return sub.set_index("ImageID")["True"].eq(sub.set_index("ImageID")["Pred"]).rename(name)

            fusion_correct = pooled_correctness(fusion_preds, "Fusion")
            image_correct = pooled_correctness(image_preds, "ResNet34_MRI_only")
            joined = pd.concat([fusion_correct, image_correct], axis=1, join="inner")
            table = pd.crosstab(joined["Fusion"], joined["ResNet34_MRI_only"])
            result = mcnemar(table, exact=False, correction=True)
            print(f"\nMcNemar's test — Fusion vs MRI-only ResNet34 (n={len(joined)}): "
                  f"statistic={result.statistic:.4f}, p={result.pvalue:.4f}, "
                  f"significant_at_0.05={result.pvalue < 0.05}")

print("\nFUSION RUN COMPLETE")
