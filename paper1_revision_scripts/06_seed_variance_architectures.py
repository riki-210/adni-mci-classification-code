"""
06_seed_variance_architectures.py

The second remaining TO-RUN box (Section 3.5): report seed variance for the
four-architecture MRI comparison in Table 2, not just training seed 42. The
ResNet34 seeds already reported for the augmentation experiment (Table 4) span
0.414-0.429 -- comparable to the gaps between architectures in Table 2 -- so
reviewers will ask whether the architecture ranking is stable across seeds.

This trains CNN, ResNet18, ResNet34 and VGG16 with >=5 seeds each, on the same
folds, with the SAME configuration as your main run_baseline.py comparison:
no augmentation, class weights capped at 1.5x, 30 epochs, 5-fold
StratifiedGroupKFold (random_state=42, fixed across seeds), multi-view TTA
evaluation. The CNN uses the loss-matched categorical cross-entropy validated
by run_baseline_cnn_matched_loss.py (Macro-F1 0.395 vs 0.390 for the original
one-vs-rest BCE version -- essentially the same, so either is defensible; this
script uses the matched loss for consistency with the other three
architectures, matching what the manuscript now reports in Table 2).

This is a direct adaptation of run_baseline.py's training loop (build_*
functions, batch_size_for_model, get_param_groups, loss_for_model, the
checkpoint/resume pattern) wrapped in an outer seed loop, and of
02_ablation_2x2_augmentation_weighting.py's per-cell resumable CSV logging.

Requires: your GPU/cluster, the .npy volumes, and image_qc_levels.csv already
cached by a run_baseline.py run.

Usage:
  python 06_seed_variance_architectures.py \\
      --project-root ~/adni_project/data/ADNI_Project \\
      --processed-root ~/adni_project/data/processed \\
      --epochs 30 --folds 5 --seeds 42 43 44 45 46 \\
      --models CNN ResNet18 ResNet34 VGG16 \\
      --out seed_variance_results.csv

Resumable exactly like your other scripts: re-running skips (Model, Seed, Fold)
rows already in --out, and per-cell checkpoints survive walltime limits.

Note on Fusion: the manuscript's TO-RUN box also asks for fusion seed variance.
Fusion needs the clinical feature matrix as well as the .npy volumes (see your
run_fusion.py), which this script does not load, to keep it a drop-in sibling
of 02_ablation_2x2_augmentation_weighting.py. The cleanest way to add it is to
wrap run_fusion.py's existing training loop in the same outer `for seed in
SEEDS` loop used below (torch.manual_seed(seed) before building FusionModel,
and a Seed column added to its results log) -- ask if you'd like that written
out as a full script too.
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
parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46],
                     help=">=5 seeds recommended, per the manuscript's TO-RUN box.")
parser.add_argument("--models", nargs="+", default=["CNN", "ResNet18", "ResNet34", "VGG16"],
                     choices=["CNN", "ResNet18", "ResNet34", "VGG16"])
parser.add_argument("--class-weight-cap-ratio", type=float, default=1.5)
parser.add_argument("--out", type=str, default="seed_variance_results.csv")
parser.add_argument("--quick", action="store_true", help="Smoke test: 1 epoch, 2 folds, 1 seed.")
args = parser.parse_args()

FOLD_SPLIT_RANDOM_STATE = 42

project_root = args.project_root
results_folder = os.path.join(project_root, "results")
checkpoint_folder = os.path.join(project_root, "checkpoints",
                                  "seed_variance_quicktest" if args.quick else "seed_variance")
os.makedirs(checkpoint_folder, exist_ok=True)

EPOCHS = 1 if args.quick else args.epochs
N_FOLDS = 2 if args.quick else args.folds
SEEDS = [args.seeds[0]] if args.quick else args.seeds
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
    """No augmentation -- this script isolates seed variance, holding
    augmentation fixed at 'off' (the configuration used for Table 2)."""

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
    loss-matched configuration validated by run_baseline_cnn_matched_loss.py
    (Table 2 in the manuscript uses this for the CNN too)."""
    return Fnn.cross_entropy(logits, targets, weight=class_weights.to(logits.device))


def batch_size_for_model(builder_key):
    if builder_key == "VGG16":
        return max(1, BATCH_SIZE // 2)
    return BATCH_SIZE


out_path = os.path.join(results_folder, args.out)
RESULT_COLS = ["Model", "Seed", "Fold", "Acc", "F1", "Prec", "Recall", "AUC",
               "CN_Recall", "EMCI_Recall", "LMCI_Recall"]


def load_completed():
    if os.path.exists(out_path):
        return pd.read_csv(out_path)
    return pd.DataFrame(columns=RESULT_COLS)


def append_row(row):
    df = load_completed()
    key = (row["Model"], row["Seed"], row["Fold"])
    mask = ~((df["Model"] == key[0]) & (df["Seed"] == key[1]) & (df["Fold"] == key[2]))
    df = pd.concat([df[mask], pd.DataFrame([row])], ignore_index=True)
    df.to_csv(out_path, index=False)


def ckpt_path(model_key, seed, fold_i):
    return os.path.join(checkpoint_folder, f"{model_key}_seed{seed}_fold{fold_i}.pt")


def train_and_eval_one_cell(model_key, seed, fold_i, train_df, val_df):
    torch.manual_seed(seed)
    np.random.seed(seed)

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

    cpath = ckpt_path(model_key, seed, fold_i)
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
                # matches run_baseline_cnn_matched_loss.py's stability fix
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer); scaler.update(); scheduler.step()

        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict()}, cpath)
        print(f"    [{model_key} seed={seed} fold={fold_i}] epoch {epoch+1}/{EPOCHS} done")

    # fixed schedule, no best-epoch selection on val_df -- matches run_baseline.py's
    # checkpoint-selection-bias fix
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

    acc = accuracy_score(true, preds)
    f1 = f1_score(true, preds, average="macro")
    prec = precision_score(true, preds, average="macro", zero_division=0)
    rec = recall_score(true, preds, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(true, probs, multi_class="ovr", average="macro")
    except ValueError:
        auc = np.nan
    report = classification_report(true, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)

    if os.path.exists(cpath):
        os.remove(cpath)

    return {"Acc": acc, "F1": f1, "Prec": prec, "Recall": rec, "AUC": auc,
            "CN_Recall": report["CN"]["recall"], "EMCI_Recall": report["EMCI"]["recall"],
            "LMCI_Recall": report["LMCI"]["recall"]}


for model_key in MODELS:
    for seed in SEEDS:
        for fold_i, (train_subj_idx, val_subj_idx) in enumerate(fold_indices, start=1):
            completed = load_completed()
            already = ((completed["Model"] == model_key) & (completed["Seed"] == seed) &
                       (completed["Fold"] == fold_i)).any()
            if already:
                print(f"[{model_key} seed={seed} fold={fold_i}] already done, skipping.")
                continue

            train_ptids = subject_df.iloc[train_subj_idx]["PTID"].values
            val_ptids = subject_df.iloc[val_subj_idx]["PTID"].values
            train_df = image_master[image_master["PTID"].isin(train_ptids)]
            val_df = image_master[image_master["PTID"].isin(val_ptids)]

            print(f"\n=== {model_key} seed={seed} fold={fold_i} ===")
            max_retries, wait_s = 20, 180
            for attempt in range(1, max_retries + 1):
                try:
                    metrics = train_and_eval_one_cell(model_key, seed, fold_i, train_df, val_df)
                    break
                except torch.cuda.OutOfMemoryError as e:
                    print(f"  CUDA OOM attempt {attempt}/{max_retries}: {e}")
                    del e; gc.collect(); torch.cuda.empty_cache()
                    if attempt == max_retries:
                        raise
                    time.sleep(wait_s)

            row = {"Model": model_key, "Seed": seed, "Fold": fold_i, **metrics}
            append_row(row)
            print(f"  RESULT: MacroF1={metrics['F1']:.4f}")

print("\nAll seed-variance cells complete (or resumed to this point).")

final = load_completed()
summary = final.groupby(["Model", "Seed"]).agg(MacroF1_Mean=("F1", "mean")).reset_index()
overall = final.groupby("Model").agg(
    MacroF1_Mean_over_seeds=("F1", "mean"), MacroF1_Std_over_seeds=("F1", "std"),
).reset_index()
print("\n" + "=" * 30 + " SEED VARIANCE SUMMARY " + "=" * 30)
print(summary.to_string(index=False))
print()
print(overall.to_string(index=False))
overall.to_csv(os.path.join(results_folder, "seed_variance_summary.csv"), index=False)
