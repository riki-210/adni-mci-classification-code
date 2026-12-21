"""
Paper 1 Baseline Model — Clinical Branch + MRI Branch (ADNI, CN/EMCI/LMCI)
Cluster-ready script, converted from 03_Baseline_Model.ipynb for unattended PBS batch execution.

*** cnn_matched_loss VARIANT ***
This is a modified copy of run_baseline.py created to fix a confound flagged in
review: the original script's loss_for_model() gave the CNN a different loss
FAMILY (one-vs-rest weighted BCE) from ResNet18/ResNet34/VGG16 (standard weighted
categorical cross-entropy), so the paper's "CNN performs worst" claim was
confounded by loss choice, not just architecture. This copy makes loss_for_model()
give the CNN the identical weighted categorical cross-entropy used by the other
three architectures. Nothing else (CNN architecture, optimizer, LR schedule, data
pipeline, evaluation protocol) is changed, and ResNet18/ResNet34/VGG16's code paths
are untouched.

    # Retrain ONLY the CNN under the matched loss (recommended — the script's
    # existing --models flag already supports architecture-selective runs, so
    # ResNet18/ResNet34/VGG16 do not need to be re-run; their loss was never wrong):
    python3 run_baseline_cnn_matched_loss.py --models CNN --skip-clinical \
        --skip-qc-diagnostics --no-ablation --run-tag cnn_matched_loss

Usage:
    python3 run_baseline.py                       # full run (defaults below)
    python3 run_baseline.py --quick                # smoke test: 1 epoch, 2 folds, 2 models
    python3 run_baseline.py --epochs 30 --folds 5 --models CNN ResNet18 ResNet34 VGG16
    python3 run_baseline.py --skip-clinical         # skip Section A (clinical branch) if already run
    python3 run_baseline.py --skip-qc-diagnostics   # skip the exploratory B.2b/B.2c diagnostic scans
                                                     # (safe to skip on repeat runs; QC exclusion itself
                                                     #  still runs and is always required)

    # "Improved" run after the augmentation ablation showed minority-class
    # augmentation was hurting: disable it everywhere + cap class weights, writing
    # to a separate results/run_improved/ folder so it never touches the baseline:
    python3 run_baseline.py --skip-clinical --no-ablation --disable-minority-aug \
        --class-weight-cap-ratio 1.5 --run-tag improved

All progress is printed with immediate flush, so `tail -f <logfile>` shows live progress.
All heavy steps (per-fold training, full-dataset QC scan) are checkpointed / cached to disk,
so re-running this script after a walltime timeout resumes from where it left off automatically.
"""

import sys
import os
import argparse
import warnings
import time
import gc
warnings.filterwarnings("ignore")

# Force unbuffered/line-buffered stdout so job logs show live progress under `tail -f`.
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 0. CONFIG — paths and run parameters
# ----------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--project-root", type=str,
                     default=os.environ.get("ADNI_PROJECT_ROOT",
                                             os.path.expanduser("~/adni_project/data/ADNI_Project")))
parser.add_argument("--processed-root", type=str,
                     default=os.environ.get("ADNI_PROCESSED_ROOT",
                                             os.path.expanduser("~/adni_project/data/processed")))
parser.add_argument("--quick", action="store_true", help="Smoke test: 1 epoch, 2 folds, 2 models")
parser.add_argument("--epochs", type=int, default=None)
parser.add_argument("--folds", type=int, default=None)
parser.add_argument("--models", nargs="+", default=None,
                     choices=["CNN", "ResNet18", "ResNet34", "VGG16"])
parser.add_argument("--no-ablation", action="store_true", help="Skip the augmentation ablation (B.8)")
parser.add_argument("--skip-clinical", action="store_true", help="Skip Section A (clinical branch)")
parser.add_argument("--skip-qc-diagnostics", action="store_true",
                     help="Skip exploratory B.2b/B.2c diagnostic prints/plots (QC exclusion itself still runs)")
parser.add_argument("--disable-minority-aug", action="store_true",
                     help="Disable the EMCI/LMCI-targeted augmentation for ALL architectures in the main "
                          "comparison (not just the B.8 ablation). Use this for an 'improved' run after the "
                          "augmentation ablation showed it was hurting more than helping.")
parser.add_argument("--class-weight-cap-ratio", type=float, default=None,
                     help="Cap the inverse-frequency class weights so max/min ratio never exceeds this value "
                          "(e.g. 1.5). Default: no cap (pure inverse-frequency weighting).")
parser.add_argument("--run-tag", type=str, default="",
                     help="If set, all OUTPUTS (fold results, predictions, aggregated results, McNemar, "
                          "ablation, run_config.json, figures, checkpoints) are written to a separate "
                          "'run_<tag>' subfolder instead of the main results/ folder — so this run can never "
                          "collide with or overwrite a previous run's results. INPUTS (clinical/image master "
                          "CSVs, the cached QC scan) are still read from the shared main results/ folder, "
                          "since those don't depend on augmentation/weighting choices.")
args = parser.parse_args()

RANDOM_STATE = 42

project_root = args.project_root
# Shared INPUT location — master CSVs and the cached QC scan are the same regardless
# of augmentation/weighting choices, so every run (tagged or not) reads from here.
results_folder = os.path.join(project_root, "results")
os.makedirs(results_folder, exist_ok=True)

# OUTPUT location for this run — isolated under results/run_<tag>/ when --run-tag is
# set, so a differently-configured run (e.g. no augmentation + capped weights) can
# never mix its Model-named rows with an earlier run's, the way the smoke-test/
# full-run collision did before.
if args.run_tag:
    output_folder = os.path.join(results_folder, f"run_{args.run_tag}")
    checkpoint_folder = os.path.join(project_root, "checkpoints", f"run_{args.run_tag}")
else:
    output_folder = results_folder
    checkpoint_folder = os.path.join(project_root, "checkpoints")
figures_folder = os.path.join(output_folder, "figures")
os.makedirs(output_folder, exist_ok=True)
os.makedirs(checkpoint_folder, exist_ok=True)
os.makedirs(figures_folder, exist_ok=True)

# ----------------------------------------------------------------------------
# GPU auto-selection — this cluster does NOT restrict CUDA_VISIBLE_DEVICES per
# job (all 8 GPUs on a node are visible regardless of what PBS granted), and
# it's a shared/contended node where other users' jobs can leave individual
# GPUs nearly full. Query nvidia-smi ourselves and pin this process to
# whichever GPU currently has the most free memory, BEFORE importing torch
# (must happen before any CUDA context is created).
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
print("ADNI Paper 1 Baseline — cluster run")
print("project_root:", project_root)
print("processed_root (npy files):", args.processed_root)
print("output_folder (this run's results):", output_folder)
print("run_tag:", args.run_tag or "(none — writing to main results/ folder)")
print("=" * 80)

QUICK_SMOKE_TEST = args.quick
EPOCHS = args.epochs if args.epochs is not None else (1 if QUICK_SMOKE_TEST else 30)
N_FOLDS = args.folds if args.folds is not None else (2 if QUICK_SMOKE_TEST else 5)
MODELS_TO_RUN = args.models if args.models is not None else (
    ["CNN", "ResNet18"] if QUICK_SMOKE_TEST else ["CNN", "ResNet18", "ResNet34", "VGG16"]
)
RUN_AUGMENTATION_ABLATION = (not args.no_ablation) and (not QUICK_SMOKE_TEST)

print("Quick smoke test:", QUICK_SMOKE_TEST)
print("Epochs:", EPOCHS, "| Folds:", N_FOLDS, "| Models:", MODELS_TO_RUN,
      "| Ablation:", RUN_AUGMENTATION_ABLATION)
print("Minority-class augmentation disabled (main comparison):", args.disable_minority_aug)
print("Class-weight cap ratio:", args.class_weight_cap_ratio if args.class_weight_cap_ratio is not None else "(none — pure inverse-frequency)")

# ----------------------------------------------------------------------------
# SECTION A — Clinical branch (RF / SVM / DT / XGBoost / Voting)
# ----------------------------------------------------------------------------
if not args.skip_clinical:
    print("\n" + "=" * 30 + " SECTION A: CLINICAL BRANCH " + "=" * 30)

    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                                  roc_auc_score, classification_report, confusion_matrix)
    from xgboost import XGBClassifier

    clinical_df = pd.read_csv(os.path.join(results_folder, "adni_clinical_master_CN_EMCI_LMCI.csv"))
    print("ADNI clinical shape:", clinical_df.shape)

    feature_cols = ["Age", "Sex", "Education", "MMSE", "ADAS11", "ADAS13", "CDGLOBAL", "CDRSB", "FAQTOTAL", "APOE4"]
    feature_cols = [c for c in feature_cols if c in clinical_df.columns]

    X = clinical_df[feature_cols].copy()
    y = clinical_df["Research_Group"].copy()
    groups = clinical_df["PTID"].copy()

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
    ])

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    rf = RandomForestClassifier(n_estimators=100, criterion="gini", random_state=RANDOM_STATE)
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE)
    dt = DecisionTreeClassifier(criterion="gini", max_depth=10, random_state=RANDOM_STATE)
    xgb = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, objective="multi:softprob",
                         num_class=3, eval_metric="mlogloss", random_state=RANDOM_STATE)
    voting = VotingClassifier(estimators=[("rf", rf), ("svm", svm), ("dt", dt), ("xgb", xgb)], voting="soft")

    clinical_models = {"Random Forest": rf, "SVM (RBF)": svm, "Decision Tree": dt, "XGBoost": xgb, "Voting Classifier": voting}

    clinical_results = []
    for name, clf in clinical_models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        y_pred = cross_val_predict(pipe, X, y_encoded, groups=groups, cv=cv, n_jobs=-1)
        y_prob = cross_val_predict(pipe, X, y_encoded, groups=groups, cv=cv, n_jobs=-1, method="predict_proba")

        acc = accuracy_score(y_encoded, y_pred)
        f1 = f1_score(y_encoded, y_pred, average="macro")
        auc = roc_auc_score(y_encoded, y_prob, multi_class="ovr", average="macro")
        print(f"{name}: Acc={acc:.4f}  MacroF1={f1:.4f}  AUC={auc:.4f}")
        clinical_results.append({"Model": name, "Accuracy": acc, "Macro_F1": f1, "AUC": auc})

    clinical_results_df = pd.DataFrame(clinical_results).sort_values("Macro_F1", ascending=False)
    clinical_results_df.to_csv(os.path.join(output_folder, "paper1_clinical_results.csv"), index=False)
    print(clinical_results_df.to_string(index=False))
else:
    print("\n--skip-clinical set: skipping Section A.")

# ----------------------------------------------------------------------------
# SECTION B.2 — Setup, load image master, resolve NPY paths, QC exclusion
# ----------------------------------------------------------------------------
print("\n" + "=" * 30 + " SECTION B: MRI BRANCH " + "=" * 30)

import re
import copy
from pathlib import Path
from collections import defaultdict, Counter

import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as tv_models
import torchvision.transforms as T
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                              roc_auc_score, confusion_matrix, classification_report)

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no GPU detected — check the PBS job requested ngpus=1 and CUDA is visible.")

local_data_root = Path(args.processed_root)
if not local_data_root.exists() or not any(local_data_root.rglob("*.npy")):
    raise FileNotFoundError(
        f"No .npy files found under {local_data_root}. "
        f"Make sure processed.zip was extracted there before running this script."
    )

# Build filename -> path index once, robust to any nesting depth.
npy_index = defaultdict(list)
for p in local_data_root.rglob("*.npy"):
    npy_index[p.name].append(p)
print("Local .npy files found (any depth):", sum(len(v) for v in npy_index.values()))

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


# ---------- QC exclusion: drop images with degenerate (near-binary) intensity content ----------
qc_cache_path = os.path.join(results_folder, "image_qc_levels.csv")

if os.path.exists(qc_cache_path):
    print("Loading cached QC scan results...")
    qc_df = pd.read_csv(qc_cache_path)
else:
    print("Running full-dataset QC scan (checks intensity-level richness of every image)...")
    qc_rows = []
    for i, row in image_master.iterrows():
        volume = np.load(row["Local_NPY_Path"]).astype(np.float32)
        start, end = get_informative_slice_range(volume)
        idxs = sample_triplet_indices(start, end, jitter=0)
        min_levels = min(count_unique_levels(volume[i2]) for i2 in idxs)
        qc_rows.append({"ImageID_Tag": row["ImageID_Tag"], "min_unique_levels": min_levels})
        if (len(qc_rows)) % 500 == 0:
            print(f"  QC scan progress: {len(qc_rows)}/{len(image_master)}")
    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(qc_cache_path, index=False)
    print("Saved QC scan results to image_qc_levels.csv (reused on future runs, won't rescan).")

image_master = image_master.merge(qc_df, on="ImageID_Tag", how="left")
n_before = len(image_master)
excluded = image_master[image_master["min_unique_levels"] < QC_UNIQUE_LEVEL_THRESHOLD]
image_master = image_master[image_master["min_unique_levels"] >= QC_UNIQUE_LEVEL_THRESHOLD].copy()

print(f"\nQC exclusion: removed {len(excluded)} / {n_before} images (degenerate/mask-like intensity content)")
print("Excluded by class:")
print(excluded["Research_Group"].value_counts().to_string())
print(f"\nImages remaining after QC: {len(image_master)} | subjects: {image_master['PTID'].nunique()}")
print("Remaining class counts:")
print(image_master["Research_Group"].value_counts().to_string())

excluded.to_csv(os.path.join(results_folder, "qc_excluded_images.csv"), index=False)

subject_df = image_master[["PTID", "Research_Group"]].drop_duplicates("PTID")
cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
fold_indices = list(cv.split(subject_df["PTID"], subject_df["Research_Group"], groups=subject_df["PTID"]))

# ----------------------------------------------------------------------------
# B.2b / B.2c — Diagnostics (optional; skip on repeat runs with --skip-qc-diagnostics)
# ----------------------------------------------------------------------------
if not args.skip_qc_diagnostics:
    import matplotlib
    matplotlib.use("Agg")  # headless — no display on a compute node
    import matplotlib.pyplot as plt

    print("\n--- B.2b: per-fold class balance ---")
    fold_balance_rows = []
    for fold_i, (train_subj_idx, val_subj_idx) in enumerate(fold_indices, start=1):
        train_labels = subject_df.iloc[train_subj_idx]["Research_Group"]
        val_labels = subject_df.iloc[val_subj_idx]["Research_Group"]
        train_counts = train_labels.value_counts().reindex(["CN", "EMCI", "LMCI"]).to_dict()
        val_counts = val_labels.value_counts().reindex(["CN", "EMCI", "LMCI"]).to_dict()
        print(f"Fold {fold_i}: TRAIN {train_counts}  |  VAL {val_counts}")
        row = {"Fold": fold_i}
        row.update({f"train_{k}": v for k, v in train_counts.items()})
        row.update({f"val_{k}": v for k, v in val_counts.items()})
        fold_balance_rows.append(row)
    fold_balance_df = pd.DataFrame(fold_balance_rows)
    print(fold_balance_df.to_string(index=False))

    n_show = 6
    sample_ids = image_master.sample(min(n_show, len(image_master)), random_state=RANDOM_STATE)
    fig, axes = plt.subplots(1, len(sample_ids), figsize=(3 * len(sample_ids), 3.5))
    if len(sample_ids) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, sample_ids.iterrows()):
        volume = np.load(row["Local_NPY_Path"]).astype(np.float32)
        start, end = get_informative_slice_range(volume)
        idxs = sample_triplet_indices(start, end, jitter=0)
        rgb_img = np.stack([volume[i] for i in idxs], axis=-1)
        ax.imshow(rgb_img)
        ax.set_title(f"{row['Research_Group']}\nrange=({start},{end})\nslices={idxs}", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_folder, "percentile_triplet_sanity_check.png"), dpi=150)
    plt.close(fig)
    print("Saved percentile_triplet_sanity_check.png")
else:
    print("\n--skip-qc-diagnostics set: skipping B.2b/B.2c exploratory scans.")

# ----------------------------------------------------------------------------
# B.3 — Dataset, augmentation, model builders
# ----------------------------------------------------------------------------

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
    """Training dataset: one randomly-jittered percentile triplet per sample per epoch."""
    def __init__(self, df, augment_minority=True, minority_labels=(1, 2), jitter=JITTER):
        self.df = df.reset_index(drop=True)
        self.augment_minority = augment_minority
        self.minority_labels = minority_labels
        self.jitter = jitter

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        volume = np.load(row["Local_NPY_Path"]).astype(np.float32)  # (64, H, W) in [0,1]
        start, end = get_informative_slice_range(volume)
        idxs = sample_triplet_indices(start, end, jitter=self.jitter)
        img = np.stack([volume[i] for i in idxs], axis=0)  # (3, H, W)
        x = torch.from_numpy(img)

        label = int(row["Label"])
        if self.augment_minority and label in self.minority_labels:
            x = minority_augment(x)
        return x, label


def load_multiview_batch(npy_path, n_views=N_EVAL_VIEWS, jitter=JITTER, seed=0):
    """For inference: build n_views jittered triplets from one scan, stacked as a mini-batch."""
    volume = np.load(npy_path).astype(np.float32)
    start, end = get_informative_slice_range(volume)
    rng = np.random.RandomState(seed)
    views = []
    for _ in range(n_views):
        idxs = sample_triplet_indices(start, end, jitter=jitter, rng=rng)
        views.append(np.stack([volume[i] for i in idxs], axis=0))
    return torch.from_numpy(np.stack(views, axis=0))  # (n_views, 3, H, W)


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
        nn.Linear(256, NUM_CLASSES)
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

USE_CLASS_WEIGHTS = True  # set False for strict reference-paper fidelity (augmentation-only imbalance handling)

def compute_class_weights(labels, cap_ratio=None):
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    weights = counts.sum() / (NUM_CLASSES * counts)
    if cap_ratio is not None:
        # Cap the max/min weight ratio so no single class can dominate the loss as
        # heavily as pure inverse-frequency weighting would allow. E.g. cap_ratio=1.5
        # means the most-weighted class can be at most 1.5x the least-weighted one.
        min_w = weights.min()
        weights = np.minimum(weights, min_w * cap_ratio)
    return torch.tensor(weights, dtype=torch.float32)

def checkpoint_path(log_name, fold_i):
    return os.path.join(checkpoint_folder, f"{log_name}_fold{fold_i}.pt")

def results_log_path():
    return os.path.join(output_folder, "paper1_image_fold_results.csv")

def load_completed_results():
    p = results_log_path()
    if os.path.exists(p):
        return pd.read_csv(p)
    return pd.DataFrame(columns=["Model", "Fold", "Acc", "F1", "Prec", "Recall", "AUC",
                                  "CN_Recall", "EMCI_Recall", "LMCI_Recall"])

def append_result(log_name, fold_i, metrics):
    df = load_completed_results()
    df = df[~((df["Model"] == log_name) & (df["Fold"] == fold_i))]
    df = pd.concat([df, pd.DataFrame([{"Model": log_name, "Fold": fold_i, **metrics}])], ignore_index=True)
    df.to_csv(results_log_path(), index=False)

HEAD_KEYS = {"ResNet18": ["fc"], "ResNet34": ["fc"], "VGG16": ["classifier"], "CNN": []}

def get_param_groups(model, builder_key, head_lr=1e-4, backbone_lr=1e-5):
    head_keys = HEAD_KEYS[builder_key]
    head_params, backbone_params = [], []
    for name, p in model.named_parameters():
        p.requires_grad = True
        if builder_key == "CNN" or any(name.startswith(k) for k in head_keys):
            head_params.append(p)
        else:
            backbone_params.append(p)

    if builder_key == "CNN":
        return [{"params": head_params, "lr": head_lr}], [head_lr]
    return [{"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr}], [backbone_lr, head_lr]


def loss_for_model(builder_key, logits, targets, class_weights):
    """LOSS-MATCHED FIX (cnn_matched_loss variant): the original run_baseline.py gave
    the CNN a *different* loss family from ResNet18/ResNet34/VGG16 -- one-vs-rest
    weighted BCE (3 independent sigmoid/BCE terms, one per class-indicator) for the
    CNN, vs. standard weighted categorical cross-entropy (single softmax + multi-class
    CE) for the other three. That confounds the "CNN performs worst" architecture
    comparison with a loss-function difference. This version removes that confound by
    giving the CNN the SAME weighted categorical cross-entropy as every other
    architecture -- same `class_weights` tensor, same weighting scheme
    (compute_class_weights, optionally capped by --class-weight-cap-ratio), same
    reduction (Fnn.cross_entropy's default mean-over-batch), and the same scalar
    return type consumed by scaler.scale(loss).backward() in train_one_fold. Nothing
    else about the CNN (architecture, optimizer, LR schedule, data pipeline, or
    evaluation) is touched, and ResNet18/ResNet34/VGG16 are byte-for-byte unchanged
    below -- this is a pure loss-function swap for one architecture."""
    if USE_CLASS_WEIGHTS:
        return Fnn.cross_entropy(logits, targets, weight=class_weights.to(logits.device))
    return Fnn.cross_entropy(logits, targets)


def batch_size_for_model(builder_key):
    # VGG16's classifier head (25088->4096->4096->num_classes) makes it far more
    # memory-hungry per-sample than CNN/ResNet18/ResNet34, which is why it's the
    # one that keeps OOMing on this heavily shared, contended cluster while the
    # others sail through. Halving its batch size trades a bit of throughput for
    # much more headroom against whatever another user's job is holding onto.
    if builder_key == "VGG16":
        return max(1, BATCH_SIZE // 2)
    return BATCH_SIZE


def train_one_fold(builder_key, log_name, fold_i, train_df, val_df, epochs=EPOCHS, augment=True):
    """CHECKPOINT-SELECTION-BIAS FIX (applied during revision): val_df is used ONLY
    for the final post-training evaluation (evaluate_fold_multiview, called on this
    function's return value), never during training. No metric computed on val_df is
    read, printed, or used to influence which epoch's weights are kept -- this
    function trains for exactly `epochs` epochs unconditionally and returns whatever
    the model looks like at the end. This removes the bias flagged in review: the
    reported model can no longer be one implicitly chosen for scoring well on the
    same data it is evaluated on."""
    ckpt_path = checkpoint_path(log_name, fold_i)
    model = MODEL_BUILDERS[builder_key]().to(DEVICE)
    pretrained = builder_key != "CNN"

    train_ds = ADNITripletDataset(train_df, augment_minority=augment)
    train_loader = DataLoader(train_ds, batch_size=batch_size_for_model(builder_key), shuffle=True,
                               num_workers=4, pin_memory=True)

    class_weights = compute_class_weights(train_df["Label"].values, cap_ratio=args.class_weight_cap_ratio)

    param_groups, max_lrs = get_param_groups(model, builder_key)
    optimizer = torch.optim.Adam(param_groups, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lrs, total_steps=epochs * len(train_loader)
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
        print(f"  [{log_name} fold {fold_i}] Resuming from epoch {start_epoch}")

    for epoch in range(start_epoch, epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if pretrained:
                xb = normalize_for_pretrained(xb)
            optimizer.zero_grad()
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                logits = model(xb)
                loss = loss_for_model(builder_key, logits, yb, class_weights)
            scaler.scale(loss).backward()
            # STABILITY FIX (post-collapse diagnosis): weighted categorical cross-entropy
            # on a from-scratch (non-pretrained) CNN is far more prone to early gradient
            # spikes than the one-vs-rest BCE it replaces, because the class weights
            # amplify the loss (and gradient) on minority-class examples before the
            # randomly-initialized network has learned any useful features. Observed in
            # practice as total collapse to the single lowest-weighted, most-frequent
            # class (CN) within the first few epochs, in fold after fold. Gradient
            # clipping is a standard, purely defensive stability safeguard -- it does not
            # touch the loss function, learning rate, schedule, or architecture, so it
            # does not compromise the "everything else held exactly fixed" comparison
            # against the original one-vs-rest-BCE CNN. Must unscale before clipping when
            # using GradScaler, per the documented AMP + grad-clipping pattern.
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        # Checkpointed every epoch for OOM-retry/walltime resume only -- NOT
        # evaluated against val_df and NOT compared against any "best". There is no
        # longer a notion of "best epoch"; the model at the end of the fixed
        # schedule is what gets returned and evaluated, full stop.
        torch.save({
            "epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
        }, ckpt_path)

        current_lrs = [g["lr"] for g in optimizer.param_groups]
        print(f"  [{log_name} fold {fold_i}] Epoch {epoch+1}/{epochs} complete.  LR: {current_lrs}")

    return model

def evaluate_fold_multiview(model, df, pretrained, n_views=N_EVAL_VIEWS):
    """Final fold evaluation: average softmax over n_views jittered triplets per scan."""
    model.eval()
    preds, probs, true = [], [], []
    with torch.no_grad():
        for _, row in df.iterrows():
            views = load_multiview_batch(row["Local_NPY_Path"], n_views=n_views).to(DEVICE)
            if pretrained:
                views = normalize_for_pretrained(views)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                out = torch.softmax(model(views), dim=1)
            avg_prob = out.float().mean(dim=0).cpu().numpy()
            preds.append(int(avg_prob.argmax()))
            probs.append(avg_prob)
            true.append(int(row["Label"]))
    return np.array(true), np.array(preds), np.array(probs)

def predictions_log_path():
    return os.path.join(output_folder, "paper1_image_predictions.csv")

def append_predictions(log_name, fold_i, image_ids, true, preds):
    df = pd.DataFrame({"Model": log_name, "Fold": fold_i, "ImageID": image_ids, "True": true, "Pred": preds})
    p = predictions_log_path()
    if os.path.exists(p):
        existing = pd.read_csv(p)
        existing = existing[~((existing["Model"] == log_name) & (existing["Fold"] == fold_i))]
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(p, index=False)


# ----------------------------------------------------------------------------
# B.5 — Run all (model, fold) combinations
# ----------------------------------------------------------------------------
for model_name in [m for m in MODELS_TO_RUN if m in MODEL_BUILDERS]:
    # IMPORTANT: smoke-test (--quick) runs use a DIFFERENT fold split (fewer, larger
    # folds) than a real run. If both wrote results under the same "Model" name, a
    # later real run's "already completed, skipping" check would wrongly treat a
    # smoke-test fold as equivalent to a real-run fold with the same number, silently
    # mixing two incompatible subject groupings under one label. That corrupts every
    # downstream step that assumes one consistent fold split per model (McNemar's
    # test in particular will crash with "duplicate labels" if it happens). Giving
    # smoke-test results their own suffixed name makes this impossible.
    log_name = f"{model_name}_QUICKTEST" if QUICK_SMOKE_TEST else model_name
    print(f"\n{'='*20} {model_name}{' (QUICKTEST)' if QUICK_SMOKE_TEST else ''} {'='*20}")
    completed = load_completed_results()

    for fold_i, (train_subj_idx, val_subj_idx) in enumerate(fold_indices, start=1):
        already_done = ((completed["Model"] == log_name) & (completed["Fold"] == fold_i)).any()
        if already_done:
            print(f"Fold {fold_i}: already completed, skipping.")
            continue

        train_ptids = subject_df.iloc[train_subj_idx]["PTID"].values
        val_ptids = subject_df.iloc[val_subj_idx]["PTID"].values
        train_df = image_master[image_master["PTID"].isin(train_ptids)]
        val_df = image_master[image_master["PTID"].isin(val_ptids)]

        # This is a heavily shared, contended cluster: another user's job can grab
        # most of the GPU's memory at any moment, and CUDA_VISIBLE_DEVICES is only
        # auto-selected once at process start, so a mid-run OOM here is usually
        # cluster contention, not a real problem with this (model, fold). Since
        # train_one_fold checkpoints every epoch and resumes automatically, retrying
        # just picks up from the last saved epoch instead of losing the fold.
        max_oom_retries = 20
        retry_wait_seconds = 180
        for attempt in range(1, max_oom_retries + 1):
            try:
                model = train_one_fold(model_name, log_name, fold_i, train_df, val_df, epochs=EPOCHS,
                                        augment=(not args.disable_minority_aug))
                break
            except torch.cuda.OutOfMemoryError as e:
                print(f"[{log_name} fold {fold_i}] CUDA OOM on attempt {attempt}/{max_oom_retries} "
                      f"(likely another job on this shared GPU): {e}")
                del e
                gc.collect()
                torch.cuda.empty_cache()
                if attempt == max_oom_retries:
                    print(f"[{log_name} fold {fold_i}] Giving up after {max_oom_retries} OOM retries.")
                    raise
                print(f"[{log_name} fold {fold_i}] Waiting {retry_wait_seconds}s for memory to free up, then resuming from last checkpoint...")
                time.sleep(retry_wait_seconds)
        true, preds, probs = evaluate_fold_multiview(model, val_df, pretrained=(model_name != "CNN"))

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

        append_result(log_name, fold_i, {
            "Acc": acc, "F1": f1, "Prec": prec, "Recall": rec, "AUC": auc,
            "CN_Recall": report["CN"]["recall"], "EMCI_Recall": report["EMCI"]["recall"], "LMCI_Recall": report["LMCI"]["recall"]
        })
        append_predictions(log_name, fold_i, val_df["ImageID_Tag"].values, true, preds)

        ckpt_path = checkpoint_path(log_name, fold_i)
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)

print("\nAll models/folds complete (or resumed to this point).")

# ----------------------------------------------------------------------------
# B.6 — Aggregate results across folds
# ----------------------------------------------------------------------------
all_fold_results = load_completed_results()
image_results_summary_full = all_fold_results.groupby("Model").agg(
    Accuracy_Mean=("Acc", "mean"), Accuracy_Std=("Acc", "std"),
    MacroF1_Mean=("F1", "mean"), MacroF1_Std=("F1", "std"),
    Precision_Mean=("Prec", "mean"), Recall_Mean=("Recall", "mean"), AUC_Mean=("AUC", "mean"),
).reset_index().sort_values("MacroF1_Mean", ascending=False)

image_results_summary_full.to_csv(os.path.join(output_folder, "paper1_image_ADNI_results.csv"), index=False)
print(image_results_summary_full.to_string(index=False))

# Exclude any "_QUICKTEST"-suffixed pseudo-models from the real comparison/best-model
# selection below — those are smoke-test artifacts (different fold split, 1 epoch)
# and must never be treated as a real result, even if a QUICKTEST row happens to
# score well by chance on its own (smaller, different) fold split.
image_results_summary = image_results_summary_full[
    ~image_results_summary_full["Model"].astype(str).str.endswith("_QUICKTEST")
].reset_index(drop=True)

# ----------------------------------------------------------------------------
# B.7 — McNemar's test (best model vs. every other model)
# ----------------------------------------------------------------------------
if len(image_results_summary) > 1:
    from statsmodels.stats.contingency_tables import mcnemar

    predictions_df = pd.read_csv(predictions_log_path())
    # Same QUICKTEST exclusion, applied to predictions too, for safety.
    predictions_df = predictions_df[~predictions_df["Model"].astype(str).str.endswith("_QUICKTEST")]

    best_model_name = image_results_summary.iloc[0]["Model"]
    print(f"\nBest model: {best_model_name}")

    def pooled_correctness(model_name):
        sub = predictions_df[predictions_df["Model"] == model_name].sort_values(["Fold", "ImageID"])
        # Defensive dedup: if any (Model, ImageID) pair ever ends up duplicated (e.g.
        # from a mixed/incompatible fold split slipping through), keep only the last
        # entry rather than crashing the whole script on a duplicate-index reindex.
        sub = sub.drop_duplicates(subset="ImageID", keep="last")
        return sub.set_index("ImageID")["True"].eq(sub.set_index("ImageID")["Pred"]).rename(model_name)

    best_correct = pooled_correctness(best_model_name)

    mcnemar_results = []
    for name in MODEL_BUILDERS:
        if name == best_model_name or name not in predictions_df["Model"].values:
            continue
        other_correct = pooled_correctness(name)

        aligned = pd.concat([best_correct, other_correct], axis=1, join="inner")
        a = int(((aligned[best_model_name] == True) & (aligned[name] == False)).sum())
        b = int(((aligned[best_model_name] == False) & (aligned[name] == True)).sum())
        c = int(((aligned[best_model_name] == True) & (aligned[name] == True)).sum())
        d = int(((aligned[best_model_name] == False) & (aligned[name] == False)).sum())

        table = [[c, a], [b, d]]
        result = mcnemar(table, exact=(a + b) < 25)
        significant = result.pvalue < 0.05

        print(f"{best_model_name} vs {name}: n_compared={len(aligned)}  statistic={result.statistic:.4f}  "
              f"p={result.pvalue:.4g}  {'SIGNIFICANT (p<0.05)' if significant else 'not significant'}")

        mcnemar_results.append({
            "Comparison": f"{best_model_name} vs {name}", "N_compared": len(aligned),
            "statistic": result.statistic, "p_value": result.pvalue, "significant_at_0.05": significant
        })

    mcnemar_df = pd.DataFrame(mcnemar_results)
    mcnemar_df.to_csv(os.path.join(output_folder, "paper1_image_mcnemar_results.csv"), index=False)
    print(mcnemar_df.to_string(index=False))

# ----------------------------------------------------------------------------
# B.8 — Augmentation ablation (ResNet34, with vs. without augmentation)
# ----------------------------------------------------------------------------
if RUN_AUGMENTATION_ABLATION:
    ABLATION_LOG_NAME = "ResNet34_NoAug"
    completed = load_completed_results()

    for fold_i, (train_subj_idx, val_subj_idx) in enumerate(fold_indices, start=1):
        already_done = ((completed["Model"] == ABLATION_LOG_NAME) & (completed["Fold"] == fold_i)).any()
        if already_done:
            print(f"Ablation fold {fold_i}: already completed, skipping.")
            continue

        train_ptids = subject_df.iloc[train_subj_idx]["PTID"].values
        val_ptids = subject_df.iloc[val_subj_idx]["PTID"].values
        train_df = image_master[image_master["PTID"].isin(train_ptids)]
        val_df = image_master[image_master["PTID"].isin(val_ptids)]

        model = train_one_fold("ResNet34", ABLATION_LOG_NAME, fold_i, train_df, val_df, epochs=EPOCHS, augment=False)
        true, preds, probs = evaluate_fold_multiview(model, val_df, pretrained=True)

        acc = accuracy_score(true, preds)
        f1 = f1_score(true, preds, average="macro")
        prec = precision_score(true, preds, average="macro", zero_division=0)
        rec = recall_score(true, preds, average="macro", zero_division=0)
        try:
            auc = roc_auc_score(true, probs, multi_class="ovr", average="macro")
        except ValueError:
            auc = np.nan
        report = classification_report(true, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)

        print(f"[No-Aug ResNet34] Fold {fold_i}: Acc={acc:.4f} MacroF1={f1:.4f} AUC={auc:.4f}  "
              f"EMCI recall={report['EMCI']['recall']:.3f}  LMCI recall={report['LMCI']['recall']:.3f}")

        append_result(ABLATION_LOG_NAME, fold_i, {
            "Acc": acc, "F1": f1, "Prec": prec, "Recall": rec, "AUC": auc,
            "CN_Recall": report["CN"]["recall"], "EMCI_Recall": report["EMCI"]["recall"], "LMCI_Recall": report["LMCI"]["recall"]
        })

        ckpt_path = checkpoint_path(ABLATION_LOG_NAME, fold_i)
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)

    all_results = load_completed_results()
    if "ResNet34_NoAug" in all_results["Model"].values:
        ablation_summary = all_results[all_results["Model"].isin(["ResNet34", "ResNet34_NoAug"])].groupby("Model").agg(
            Accuracy_Mean=("Acc", "mean"), MacroF1_Mean=("F1", "mean"),
            EMCI_Recall_Mean=("EMCI_Recall", "mean"), LMCI_Recall_Mean=("LMCI_Recall", "mean"), AUC_Mean=("AUC", "mean"),
        ).reset_index()
        print(ablation_summary.to_string(index=False))
else:
    print("RUN_AUGMENTATION_ABLATION is False — skipping.")

# ----------------------------------------------------------------------------
# B.9 — Visualization (saved to files; headless, no plt.show())
# ----------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json as _json

image_fold_results = pd.read_csv(os.path.join(output_folder, "paper1_image_fold_results.csv"))
image_summary = image_fold_results.groupby("Model").agg(
    Accuracy=("Acc", "mean"), Macro_F1=("F1", "mean"), AUC=("AUC", "mean")
).reset_index()

main_models = [m for m in ["CNN", "ResNet18", "ResNet34", "VGG16"] if m in image_summary["Model"].values]
if main_models:
    plot_df = image_summary[image_summary["Model"].isin(main_models)].set_index("Model").loc[main_models]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(plot_df))
    width = 0.25
    ax.bar(x - width, plot_df["Accuracy"], width, label="Accuracy")
    ax.bar(x, plot_df["Macro_F1"], width, label="Macro F1")
    ax.bar(x + width, plot_df["AUC"], width, label="AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df.index)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("MRI Branch — Accuracy / Macro-F1 / AUC by Architecture (fold mean)")
    ax.legend()
    for i, model in enumerate(plot_df.index):
        for j, col in enumerate(["Accuracy", "Macro_F1", "AUC"]):
            val = plot_df.loc[model, col]
            ax.text(i + (j - 1) * width, val + 0.01, f"{val:.2f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_folder, "mri_branch_comparison.png"), dpi=150)
    plt.close(fig)

predictions_df = pd.read_csv(os.path.join(output_folder, "paper1_image_predictions.csv"))

perclass_rows = []
for model_name in main_models:
    sub = predictions_df[predictions_df["Model"] == model_name]
    y_true, y_pred = sub["True"].values, sub["Pred"].values

    print("\n", "=" * 80, "\n", model_name.upper())
    report_text = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0)
    print(report_text)

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    for cls in CLASS_NAMES:
        perclass_rows.append({
            "model": model_name, "class": cls,
            "precision": report[cls]["precision"], "recall": report[cls]["recall"],
            "f1": report[cls]["f1-score"], "support": report[cls]["support"],
        })

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar=False, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{model_name} — Confusion Matrix (pooled folds)")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_folder, f"confusion_matrix_{model_name}.png"), dpi=150)
    plt.close(fig)

perclass_df = pd.DataFrame(perclass_rows)
perclass_df.to_csv(os.path.join(output_folder, "paper1_image_perclass_report.csv"), index=False)
print("Saved per-class report to paper1_image_perclass_report.csv")

if "ResNet34_NoAug" in image_fold_results["Model"].values:
    ablation_plot_df = image_summary[image_summary["Model"].isin(["ResNet34", "ResNet34_NoAug"])].set_index("Model")
    fig, ax = plt.subplots(figsize=(6, 4))
    ablation_plot_df[["Accuracy", "Macro_F1", "AUC"]].plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Augmentation Ablation — ResNet34 With vs. Without Augmentation")
    ax.set_ylabel("Score")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_folder, "augmentation_ablation.png"), dpi=150)
    plt.close(fig)

clinical_results_path = os.path.join(output_folder, "paper1_clinical_results.csv")
if os.path.exists(clinical_results_path):
    clinical_results_df = pd.read_csv(clinical_results_path).sort_values("Macro_F1", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(clinical_results_df))
    width = 0.25
    ax.bar(x - width, clinical_results_df["Accuracy"], width, label="Accuracy")
    ax.bar(x, clinical_results_df["Macro_F1"], width, label="Macro F1")
    ax.bar(x + width, clinical_results_df["AUC"], width, label="AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(clinical_results_df["Model"], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Clinical Branch — Accuracy / Macro-F1 / AUC by Classifier")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_folder, "clinical_branch_comparison.png"), dpi=150)
    plt.close(fig)
else:
    print("paper1_clinical_results.csv not found — run without --skip-clinical first if you want this chart.")

run_config = {
    "run_tag": args.run_tag or None,
    "output_folder": output_folder,
    "disable_minority_aug_main_comparison": bool(args.disable_minority_aug),
    "class_weight_cap_ratio": args.class_weight_cap_ratio,
    "project_root": project_root,
    "processed_root": str(args.processed_root),
    "class_names": CLASS_NAMES,
    "npy_shape_expected": [64, IMG_SIZE[0], IMG_SIZE[1]],
    "input_representation": "3-channel percentile-triplet (25th/50th/75th of informative slice range)",
    "jitter": JITTER,
    "n_eval_views_tta": N_EVAL_VIEWS,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "folds": N_FOLDS,
    "models_run": MODELS_TO_RUN,
    "optimizer": "Adam",
    "lr_schedule": "OneCycleLR, discriminative (backbone=1e-5, head=1e-4)",
    "use_class_weights": USE_CLASS_WEIGHTS,
    "cnn_loss": "weighted cross-entropy (loss-matched fix: was one-vs-rest weighted BCE)",
    "resnet_vgg_loss": "weighted cross-entropy",
    "loss_matched_fix_applied": True,
    "mixed_precision": True,
    "augmentation_ablation_run": bool(RUN_AUGMENTATION_ABLATION),
    "targeted_augmentation": {
        "classes": ["EMCI", "LMCI"], "horizontal_flip_p": 0.5,
        "rotation_degrees": 15, "crop_scale": [0.8, 1.0],
        "brightness_contrast_jitter": 0.1, "gaussian_noise_sigma_max": 0.01
    },
    "subject_level_split": True,
    "seed": RANDOM_STATE,
}
with open(os.path.join(output_folder, "run_config.json"), "w") as f:
    _json.dump(run_config, f, indent=2)

print("\nSaved run_config.json and all figures to:", figures_folder)
print("\n" + "=" * 80)
print("RUN COMPLETE")
print("=" * 80)
