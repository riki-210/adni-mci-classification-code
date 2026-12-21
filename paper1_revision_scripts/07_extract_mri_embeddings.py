"""
07_extract_mri_embeddings.py

Real feature-level (embedding) fusion, as requested: extract each scan's
512-dim penultimate-layer MRI embedding (out-of-fold, i.e. from the fold
where that scan was in the held-out validation set -- zero leakage) and
save it to a CSV so it can be concatenated with clinical features and fed
to a classical model (see 08_feature_level_fusion.py).

This is a stronger version of what `late_fusion_correct.py` already did for
the manuscript: that script combined clinical RF probabilities with each
network's HARD PREDICTED LABEL (a 0/1/2 vote), which the manuscript itself
flags as a limitation ("late fusion used predicted labels because the
networks' probabilities were not stored, which may understate the
information in the image branch"). This script fixes that by saving the
actual continuous 512-dim feature vector per scan, not just the argmax
label -- the richest MRI representation available short of raw pixels.

Same protocol as your validated run_nobias / 06_seed_variance_architectures.py:
  - no minority-targeted augmentation
  - class weights capped at 1.5x inverse-frequency
  - fixed 30-epoch schedule, evaluated on FINAL-epoch weights only
    (no per-epoch checkpoint selection on validation data -- same
    bias-free protocol as run_baseline.py / run_fusion_nobias.py / script 06)
  - matched loss (standard weighted categorical cross-entropy) for every
    architecture, including the CNN
  - multi-view TTA (5 views), but instead of averaging softmax outputs for
    a class prediction, this also averages the PENULTIMATE-LAYER feature
    vector across the 5 views to get one embedding per scan
  - StratifiedGroupKFold(random_state=42), same fold structure as every
    other script in this project, so the resulting embeddings are subject-
    grouped and directly comparable

Default model is ResNet34 (your strongest individual architecture and the
backbone already used by the joint fusion model), but --models accepts any
of CNN/ResNet18/ResNet34/VGG16 -- you can extract embeddings for more than
one and concatenate them downstream if you want a richer feature set.

Usage:
  python 07_extract_mri_embeddings.py \\
      --project-root ~/adni_project/data/ADNI_Project \\
      --processed-root ~/adni_project/data/processed \\
      --models ResNet34 \\
      --epochs 30 --folds 5 --seed 42 \\
      --out mri_embeddings_resnet34.csv

Resumable exactly like your other scripts: re-running skips (Model, Fold)
rows already fully written, and per-cell checkpoints survive walltime limits.

Output CSV columns: ImageID, PTID, Fold, Model, True, Pred (sanity check --
should reproduce the already-verified run_nobias numbers), emb_0 .. emb_{D-1}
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
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--folds", type=int, default=5)
parser.add_argument("--seed", type=int, default=42,
                     help="Single seed -- matches your main run_baseline.py/run_nobias comparison.")
parser.add_argument("--models", nargs="+", default=["ResNet34"],
                     choices=["CNN", "ResNet18", "ResNet34", "VGG16"],
                     help="Extract embeddings for one or more architectures. Default: ResNet34 "
                          "(strongest individual model, also the joint-fusion backbone).")
parser.add_argument("--class-weight-cap-ratio", type=float, default=1.5)
parser.add_argument("--out", type=str, default="mri_embeddings.csv")
parser.add_argument("--quick", action="store_true", help="Smoke test: 1 epoch, 2 folds.")
args = parser.parse_args()

FOLD_SPLIT_RANDOM_STATE = 42

project_root = args.project_root
results_folder = os.path.join(project_root, "results")
checkpoint_folder = os.path.join(project_root, "checkpoints",
                                  "mri_embeddings_quicktest" if args.quick else "mri_embeddings")
os.makedirs(checkpoint_folder, exist_ok=True)

EPOCHS = 1 if args.quick else args.epochs
N_FOLDS = 2 if args.quick else args.folds
SEED = args.seed
MODELS = args.models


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
from sklearn.metrics import accuracy_score, f1_score, classification_report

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
        f"{qc_cache_path} not found. Run run_baseline.py first (even --quick) so QC is cached."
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


class ADNITripletDataset(Dataset):
    """No augmentation -- embedding extraction uses the same 'off'
    configuration as Table 2 / the seed-variance script."""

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
EMBED_DIM = {"ResNet18": 512, "ResNet34": 512, "VGG16": 4096, "CNN": 256}


def swap_final_layer_for_identity(model, model_key):
    """Returns (embed_forward_fn, restore_fn). embed_forward_fn(x) returns the
    penultimate-layer feature vector instead of class logits."""
    if model_key in ("ResNet18", "ResNet34"):
        orig = model.fc
        model.fc = nn.Identity()
        restore = lambda: setattr(model, "fc", orig)
    elif model_key == "VGG16":
        orig = model.classifier[6]
        model.classifier[6] = nn.Identity()
        restore = lambda: model.classifier.__setitem__(6, orig)
    elif model_key == "CNN":
        orig = model[-1]
        model[-1] = nn.Identity()
        restore = lambda: model.__setitem__(len(model) - 1, orig)
    else:
        raise ValueError(model_key)
    return restore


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
    return Fnn.cross_entropy(logits, targets, weight=class_weights.to(logits.device))


def batch_size_for_model(builder_key):
    if builder_key == "VGG16":
        return max(1, BATCH_SIZE // 2)
    return BATCH_SIZE


out_path = os.path.join(results_folder, args.out)
META_COLS = ["ImageID", "PTID", "Fold", "Model", "True", "Pred"]


def load_completed():
    if os.path.exists(out_path):
        return pd.read_csv(out_path)
    return pd.DataFrame(columns=META_COLS)


def append_rows(rows_df):
    df = load_completed()
    key_cols = ["ImageID", "Model"]
    existing_keys = set(map(tuple, df[key_cols].values)) if len(df) else set()
    new_mask = ~rows_df[key_cols].apply(tuple, axis=1).isin(existing_keys)
    df = pd.concat([df, rows_df[new_mask]], ignore_index=True)
    df.to_csv(out_path, index=False)


def ckpt_path(model_key, fold_i):
    return os.path.join(checkpoint_folder, f"{model_key}_seed{SEED}_fold{fold_i}.pt")


def train_one_fold(model_key, fold_i, train_df, val_df):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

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

    cpath = ckpt_path(model_key, fold_i)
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
        print(f"    [{model_key} fold={fold_i}] epoch {epoch+1}/{EPOCHS} done")

    # ---- fixed schedule, no best-epoch selection on val_df: evaluate final weights ----
    model.eval()
    preds, true, image_ids = [], [], []
    with torch.no_grad():
        for _, row in val_df.iterrows():
            views = load_multiview_batch(row["Local_NPY_Path"]).to(DEVICE)
            v = normalize_for_pretrained(views) if pretrained else views
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                out = torch.softmax(model(v), dim=1)
            preds.append(int(out.float().mean(dim=0).cpu().numpy().argmax()))
            true.append(int(row["Label"])); image_ids.append(row["ImageID"])

    # sanity-check predictions computed BEFORE swapping the head, using the same
    # final-epoch weights as run_nobias / script 06 -- should reproduce those numbers
    acc = accuracy_score(true, preds)
    f1 = f1_score(true, preds, average="macro")
    print(f"  [{model_key} fold={fold_i}] sanity check -- Acc={acc:.4f} MacroF1={f1:.4f} "
          f"(compare to run_nobias fold {fold_i})")

    # ---- now extract embeddings from the SAME final-epoch weights ----
    restore = swap_final_layer_for_identity(model, model_key)
    embed_dim = EMBED_DIM[model_key]
    embeddings = np.zeros((len(val_df), embed_dim), dtype=np.float32)
    with torch.no_grad():
        for i, (_, row) in enumerate(val_df.iterrows()):
            views = load_multiview_batch(row["Local_NPY_Path"]).to(DEVICE)
            v = normalize_for_pretrained(views) if pretrained else views
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                feat = model(v)  # (n_views, embed_dim) -- Identity head, so this is the raw feature
            embeddings[i] = feat.float().mean(dim=0).cpu().numpy()
    restore()

    if os.path.exists(cpath):
        os.remove(cpath)

    meta = pd.DataFrame({
        "ImageID": image_ids, "PTID": val_df["PTID"].values, "Fold": fold_i,
        "Model": model_key, "True": true, "Pred": preds,
    })
    emb_cols = {f"emb_{j}": embeddings[:, j] for j in range(embed_dim)}
    return pd.concat([meta, pd.DataFrame(emb_cols)], axis=1)


for model_key in MODELS:
    for fold_i, (train_subj_idx, val_subj_idx) in enumerate(fold_indices, start=1):
        completed = load_completed()
        if len(completed):
            done_ids = set(completed.loc[completed["Model"] == model_key, "ImageID"])
        else:
            done_ids = set()

        train_ptids = subject_df.iloc[train_subj_idx]["PTID"].values
        val_ptids = subject_df.iloc[val_subj_idx]["PTID"].values
        train_df = image_master[image_master["PTID"].isin(train_ptids)]
        val_df = image_master[image_master["PTID"].isin(val_ptids)]

        if len(val_df) and set(val_df["ImageID"]).issubset(done_ids):
            print(f"[{model_key} fold={fold_i}] already done, skipping.")
            continue

        print(f"\n=== {model_key} fold={fold_i} (extracting embeddings) ===")
        max_retries, wait_s = 20, 180
        for attempt in range(1, max_retries + 1):
            try:
                rows_df = train_one_fold(model_key, fold_i, train_df, val_df)
                break
            except torch.cuda.OutOfMemoryError as e:
                print(f"  CUDA OOM attempt {attempt}/{max_retries}: {e}")
                del e; gc.collect(); torch.cuda.empty_cache()
                if attempt == max_retries:
                    raise
                time.sleep(wait_s)

        append_rows(rows_df)
        print(f"  Saved {len(rows_df)} embeddings for {model_key} fold {fold_i}.")

print("\nAll embedding extraction complete (or resumed to this point).")
print(f"Output: {out_path}")
