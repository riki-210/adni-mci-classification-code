"""
09_nested_mri_branch_training.py

Closes the remaining gap for a fully nested late-fusion stacker (Tier-1
reviewer request): the clinical RF branch was already nested (see
paper1_revision_real_outputs / the manuscript's clinical-branch-nested
check), but the four MRI networks' training-row votes were still produced
single-level -- each network trained on outer-training folds != f, so for
a training sample in fold g (g != f), its vote came from a model that, for
OTHER participants, was fit on fold f (the eventual stacker test fold).

This script closes that gap on the MRI side. For each OUTER fold f (the
same 5-fold StratifiedGroupKFold, random_state=42, used everywhere else in
this project), it splits the outer-TRAINING subjects into INNER folds
(default 4, also StratifiedGroupKFold, random_state=42, grouped by PTID)
and trains each of the four architectures on each inner-train split,
evaluating (multi-view TTA, exactly as elsewhere) on the corresponding
inner-val split. Every scan in the outer-training set therefore gets an
MRI prediction from a model that never saw fold f, at any level -- not
just the final prediction step.

It does NOT retrain the eval-side models (fold f itself): those already
exist in results/run_cnn_matched_loss/paper1_image_predictions.csv (CNN)
and results/paper1_image_predictions.csv (ResNet18/34/VGG16) -- a network
trained on folds != f, predicting fold f, which was already correctly
held out. 10_fully_nested_late_fusion.py combines this script's inner-OOF
output with those existing eval-side predictions.

This is copied and adapted, function-for-function, from
06_seed_variance_architectures.py (itself adapted from run_baseline.py /
run_baseline_cnn_matched_loss.py), so the training protocol is byte-for-
byte the SAME as everywhere else in this project: no augmentation, class
weights capped at 1.5x, 30 epochs, Adam + OneCycleLR (backbone 1e-5, head
1e-4), matched categorical cross-entropy for all four architectures,
multi-view TTA evaluation, checkpoint/resume, and CUDA-OOM retry for this
shared, contended cluster.

COMPUTE BUDGET: 5 outer folds x 4 inner folds x 4 architectures = 80
trainings at 30 epochs each -- 4x the size of one run_baseline.py pass
(20 trainings), comparable to the seed-variance job you already ran (100
trainings). Each inner-train set is only slightly smaller than an outer-
train set (~80% of it), so expect similar per-training wall-clock to your
existing jobs, x4 the count.

TO PARALLELIZE ACROSS UP TO 5 CONCURRENT GPU JOBS (recommended given the
above): submit one job per outer fold with --outer-folds F (F = 1..5), so
each job only does 4 inner folds x 4 architectures = 16 trainings -- about
the same wall-clock as one run_baseline.py pass. See the companion
nested_mri_branch_fold{1..5}.pbs scripts.

Resumable exactly like your other scripts: re-running skips (OuterFold,
InnerFold, Model) cells already written to the output CSV, and per-cell
checkpoints survive walltime limits.

Usage:
  python 09_nested_mri_branch_training.py \\
      --project-root ~/adni_project/data/ADNI_Project \\
      --processed-root ~/adni_project/data/processed \\
      --outer-folds 1 2 3 4 5 \\
      --inner-folds 4 --epochs 30 \\
      --models CNN ResNet18 ResNet34 VGG16

Output: results/nested_mri_inner_oof_fold{F}.csv per outer fold F (one file
per outer fold, so parallel jobs never write to the same file), columns:
  OuterFold, InnerFold, Model, ImageID, PTID, True, Pred,
  Prob_CN, Prob_EMCI, Prob_LMCI
"""

import argparse
import os
import gc
import re
import time
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--project-root", type=str, required=True)
parser.add_argument("--processed-root", type=str, required=True)
parser.add_argument("--outer-folds", type=int, nargs="+", default=[1, 2, 3, 4, 5],
                     help="Which OUTER fold(s) to process in this job. Use a single "
                          "value per job to run up to 5 jobs in parallel (recommended).")
parser.add_argument("--inner-folds", type=int, default=4)
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--models", nargs="+", default=["CNN", "ResNet18", "ResNet34", "VGG16"],
                     choices=["CNN", "ResNet18", "ResNet34", "VGG16"])
parser.add_argument("--class-weight-cap-ratio", type=float, default=1.5)
parser.add_argument("--quick", action="store_true", help="Smoke test: 1 epoch, 2 inner folds, 1 model.")
args = parser.parse_args()

OUTER_FOLD_SPLIT_RANDOM_STATE = 42
INNER_FOLD_SPLIT_RANDOM_STATE = 42  # deliberately the same seed as the outer split;
                                      # they split disjoint subject sets so this does not
                                      # create any correlation between outer and inner splits.

project_root = args.project_root
results_folder = os.path.join(project_root, "results")
checkpoint_folder = os.path.join(project_root, "checkpoints",
                                  "nested_mri_quicktest" if args.quick else "nested_mri")
os.makedirs(checkpoint_folder, exist_ok=True)

EPOCHS = 1 if args.quick else args.epochs
N_INNER_FOLDS = 2 if args.quick else args.inner_folds
MODELS = [args.models[0]] if args.quick else args.models
N_OUTER_FOLDS = 5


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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no GPU detected.")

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
# Load exactly like run_baseline.py / 06_seed_variance_architectures.py, so the
# OUTER fold assignment reproduced here is IDENTICAL to the canonical one used
# throughout this project (same input rows, same merge/filter order, same
# StratifiedGroupKFold random_state -- fold membership is order-sensitive, so
# this block must not be reordered or rewritten differently).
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
    raise FileNotFoundError(f"{qc_cache_path} not found. Run run_baseline.py first so QC is cached.")
qc_df = pd.read_csv(qc_cache_path)
image_master = image_master.merge(qc_df, on="ImageID_Tag", how="left")
image_master = image_master[image_master["min_unique_levels"] >= QC_UNIQUE_LEVEL_THRESHOLD].copy()
print(f"Images after QC: {len(image_master)} | subjects: {image_master['PTID'].nunique()}")

subject_df = image_master[["PTID", "Research_Group"]].drop_duplicates("PTID")
outer_cv = StratifiedGroupKFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=OUTER_FOLD_SPLIT_RANDOM_STATE)
outer_fold_indices = list(outer_cv.split(subject_df["PTID"], subject_df["Research_Group"], groups=subject_df["PTID"]))
print(f"Reproduced canonical outer fold assignment: {N_OUTER_FOLDS} folds, "
      f"sizes {[len(v) for _, v in outer_fold_indices]} (val subjects per fold).")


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


class ADNITripletDataset(Dataset):
    """No augmentation -- matches the class-weight-capped, no-augmentation
    configuration used for the canonical MRI comparison (Table 2) and for
    every other secondary analysis (seed variance, etc.) in this project."""

    def __init__(self, df, jitter=JITTER):
        self.df = df.reset_index(drop=True)
        self.jitter = jitter

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        volume = np.load(row["Local_NPY_Path"]).astype(np.float32)
        start, end = get_informative_slice_range(volume)
        idxs = sample_triplet_indices(start, end, jitter=self.jitter)
        img = np.stack([volume[i] for i in idxs], axis=0)
        return torch.from_numpy(img), int(row["Label"])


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


def build_custom_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(256, NUM_CLASSES),
    )


def build_resnet18():
    m = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m


def build_resnet34():
    m = tv_models.resnet34(weights=tv_models.ResNet34_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m


def build_vgg16():
    m = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1)
    m.classifier[6] = nn.Linear(m.classifier[6].in_features, NUM_CLASSES)
    return m


MODEL_BUILDERS = {"CNN": build_custom_cnn, "ResNet18": build_resnet18, "ResNet34": build_resnet34, "VGG16": build_vgg16}
HEAD_KEYS = {"ResNet18": ["fc"], "ResNet34": ["fc"], "VGG16": ["classifier"], "CNN": []}


def compute_class_weights(labels, cap_ratio):
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    weights = counts.sum() / (NUM_CLASSES * counts)
    if cap_ratio is not None:
        min_w = weights.min()
        weights = np.minimum(weights, min_w * cap_ratio)
    return torch.tensor(weights, dtype=torch.float32)


def get_param_groups(model, builder_key, head_lr=1e-4, backbone_lr=1e-5):
    head_keys = HEAD_KEYS[builder_key]
    head_params, backbone_params = [], []
    for name, p in model.named_parameters():
        if builder_key == "CNN" or any(name.startswith(k) for k in head_keys):
            head_params.append(p)
        else:
            backbone_params.append(p)
    if builder_key == "CNN":
        return [{"params": head_params, "lr": head_lr}], [head_lr]
    return [{"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr}], [backbone_lr, head_lr]


def loss_for_model(logits, targets, class_weights):
    """Weighted categorical cross-entropy for all four architectures -- the
    loss-matched configuration used for the canonical comparison (Table 2)."""
    return Fnn.cross_entropy(logits, targets, weight=class_weights.to(logits.device))


def batch_size_for_model(builder_key):
    if builder_key == "VGG16":
        return max(1, BATCH_SIZE // 2)
    return BATCH_SIZE


def out_path_for_outer_fold(outer_fold):
    return os.path.join(results_folder, f"nested_mri_inner_oof_fold{outer_fold}.csv")


OUT_COLS = ["OuterFold", "InnerFold", "Model", "ImageID", "PTID", "True", "Pred",
            "Prob_CN", "Prob_EMCI", "Prob_LMCI"]


def load_completed(outer_fold):
    p = out_path_for_outer_fold(outer_fold)
    if os.path.exists(p):
        return pd.read_csv(p)
    return pd.DataFrame(columns=OUT_COLS)


def append_rows(outer_fold, inner_fold, model_key, image_ids, ptids, true, preds, probs):
    df_new = pd.DataFrame({
        "OuterFold": outer_fold, "InnerFold": inner_fold, "Model": model_key,
        "ImageID": image_ids, "PTID": ptids, "True": true, "Pred": preds,
        "Prob_CN": probs[:, 0], "Prob_EMCI": probs[:, 1], "Prob_LMCI": probs[:, 2],
    })
    existing = load_completed(outer_fold)
    mask = ~((existing["Model"] == model_key) & (existing["InnerFold"] == inner_fold))
    combined = pd.concat([existing[mask], df_new], ignore_index=True)
    combined.to_csv(out_path_for_outer_fold(outer_fold), index=False)


def ckpt_path(outer_fold, inner_fold, model_key):
    return os.path.join(checkpoint_folder, f"outer{outer_fold}_inner{inner_fold}_{model_key}.pt")


def train_and_eval_one_cell(outer_fold, inner_fold, model_key, train_df, val_df):
    model = MODEL_BUILDERS[model_key]().to(DEVICE)
    pretrained = model_key != "CNN"
    train_ds = ADNITripletDataset(train_df)
    train_loader = DataLoader(train_ds, batch_size=batch_size_for_model(model_key), shuffle=True,
                               num_workers=4, pin_memory=True)

    class_weights = compute_class_weights(train_df["Label"].values, args.class_weight_cap_ratio)

    param_groups, max_lrs = get_param_groups(model, model_key)
    optimizer = torch.optim.Adam(param_groups, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lrs, total_steps=EPOCHS * len(train_loader))
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    cpath = ckpt_path(outer_fold, inner_fold, model_key)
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
            if pretrained:
                xb = normalize_for_pretrained(xb)
            optimizer.zero_grad()
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                logits = model(xb)
                loss = loss_for_model(logits, yb, class_weights)
            scaler.scale(loss).backward()
            if model_key == "CNN":
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer); scaler.update(); scheduler.step()

        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict()}, cpath)
        print(f"    [outer{outer_fold} inner{inner_fold} {model_key}] epoch {epoch+1}/{EPOCHS} done")

    # Fixed schedule, no best-epoch selection on val_df -- same protocol as everywhere
    # else in this project.
    model.eval()
    preds, probs, true = [], [], []
    with torch.no_grad():
        for _, row in val_df.iterrows():
            views = load_multiview_batch(row["Local_NPY_Path"]).to(DEVICE)
            if pretrained:
                views = normalize_for_pretrained(views)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                out = torch.softmax(model(views), dim=1)
            avg_prob = out.float().mean(dim=0).cpu().numpy()
            preds.append(int(avg_prob.argmax())); probs.append(avg_prob); true.append(int(row["Label"]))
    true, preds, probs = np.array(true), np.array(preds), np.array(probs)

    f1 = f1_score(true, preds, average="macro")
    acc = accuracy_score(true, preds)
    print(f"    [outer{outer_fold} inner{inner_fold} {model_key}] inner-val MacroF1={f1:.4f} Acc={acc:.4f} "
          f"(n={len(val_df)})")

    if os.path.exists(cpath):
        os.remove(cpath)

    return true, preds, probs, val_df["ImageID_Tag"].values, val_df["PTID"].values


# ----------------------------------------------------------------------------
# Main loop: outer fold -> inner fold -> architecture
# ----------------------------------------------------------------------------
for outer_fold in args.outer_folds:
    if not (1 <= outer_fold <= N_OUTER_FOLDS):
        raise ValueError(f"--outer-folds values must be in 1..{N_OUTER_FOLDS}, got {outer_fold}")

    train_subj_idx, _val_subj_idx = outer_fold_indices[outer_fold - 1]
    outer_train_subjects = subject_df.iloc[train_subj_idx].reset_index(drop=True)
    print(f"\n{'#'*20} OUTER FOLD {outer_fold}: {len(outer_train_subjects)} training subjects {'#'*20}")

    inner_cv = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True,
                                     random_state=INNER_FOLD_SPLIT_RANDOM_STATE)
    inner_fold_indices = list(inner_cv.split(outer_train_subjects["PTID"], outer_train_subjects["Research_Group"],
                                               groups=outer_train_subjects["PTID"]))

    for model_key in MODELS:
        for inner_fold, (inner_tr_idx, inner_val_idx) in enumerate(inner_fold_indices, start=1):
            completed = load_completed(outer_fold)
            already = ((completed["Model"] == model_key) & (completed["InnerFold"] == inner_fold)).any()
            if already:
                print(f"[outer{outer_fold} inner{inner_fold} {model_key}] already done, skipping.")
                continue

            inner_train_ptids = outer_train_subjects.iloc[inner_tr_idx]["PTID"].values
            inner_val_ptids = outer_train_subjects.iloc[inner_val_idx]["PTID"].values
            train_df = image_master[image_master["PTID"].isin(inner_train_ptids)]
            val_df = image_master[image_master["PTID"].isin(inner_val_ptids)]

            print(f"\n=== outer fold {outer_fold} / inner fold {inner_fold} / {model_key} "
                  f"(train scans={len(train_df)}, val scans={len(val_df)}) ===")
            max_retries, wait_s = 20, 180
            for attempt in range(1, max_retries + 1):
                try:
                    true, preds, probs, image_ids, ptids = train_and_eval_one_cell(
                        outer_fold, inner_fold, model_key, train_df, val_df)
                    break
                except torch.cuda.OutOfMemoryError as e:
                    print(f"  CUDA OOM attempt {attempt}/{max_retries}: {e}")
                    del e; gc.collect(); torch.cuda.empty_cache()
                    if attempt == max_retries:
                        raise
                    time.sleep(wait_s)

            append_rows(outer_fold, inner_fold, model_key, image_ids, ptids, true, preds, probs)

    print(f"\nOuter fold {outer_fold}: all inner cells complete (or resumed to this point). "
          f"Output: {out_path_for_outer_fold(outer_fold)}")

print("\nAll requested outer folds complete.")
print("Next step: run 10_fully_nested_late_fusion.py once ALL FIVE outer folds' "
      "nested_mri_inner_oof_fold{1..5}.csv files exist, to assemble the fully nested "
      "late-fusion stacker.")
