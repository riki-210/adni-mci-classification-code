"""
codes/preprocessing.py

Validated DICOM -> preprocessed .npy pipeline for the ADNI CN/EMCI/LMCI project.
Includes:
  - RescaleSlope / RescaleIntercept correction (raw DICOM pixel values -> real intensity units)
  - Percentile (1st/99th) clipping before normalization, instead of plain min-max
  - Orientation-based slice sorting (cross product of row/col direction cosines)
  - skimage.transform.resize (anti-aliased)
  - clean_volume_shape(): handles multi-frame / extra-channel DICOM files that otherwise
    fail to stack into a clean (slices, H, W) volume (~2% of this cohort hit this)
  - Robust folder matching: one full os.walk over the raw image root, matching each ImageID
    by substring against every DICOM-containing folder found

No GPU required -- pure CPU/I-O work.
"""

import os
import numpy as np
import pydicom
from skimage.transform import resize


def build_image_id_to_path_index(raw_images_root: str) -> tuple:
    """
    Walk raw_images_root ONCE, find every folder that contains .dcm files, and build a
    lookup {"I123456": "<matched folder path>"}. Call this once and reuse the returned
    dict/list for every image.
    """
    dicom_dirs = []
    for root, _dirs, files in os.walk(raw_images_root):
        if any(f.lower().endswith(".dcm") for f in files):
            dicom_dirs.append(root)

    index = {}
    for d in dicom_dirs:
        base = os.path.basename(d)
        if base.upper().startswith("I") and base[1:].isdigit():
            index[base] = d

    return index, dicom_dirs


def find_image_folder_from_index(index: dict, dicom_dirs: list, image_id: str):
    """Look up an ImageID's folder, first by exact folder-name match, then by substring fallback."""
    image_id_tag = image_id if str(image_id).upper().startswith("I") else f"I{image_id}"

    if image_id_tag in index:
        return index[image_id_tag]

    matches = [d for d in dicom_dirs if image_id_tag in d]
    return matches[0] if matches else None


def clean_volume_shape(volume: np.ndarray) -> np.ndarray:
    """
    Convert a DICOM-loaded array into 3D shape (slices, height, width).
    Handles extra singleton/channel dimensions that some ADNI DICOM series carry
    (e.g. multi-frame files, or an extra channel axis) -- without this, a fraction of
    images in this cohort fail to stack into a clean 3D volume.
    """
    volume = np.asarray(volume)
    volume = np.squeeze(volume)

    if volume.ndim == 4:
        if volume.shape[1] == 1:            # slices x 1 x H x W
            volume = volume[:, 0, :, :]
        elif volume.shape[-1] == 1:         # slices x H x W x 1
            volume = volume[:, :, :, 0]
        elif volume.shape[1] in (3, 4):     # slices x channels x H x W
            volume = volume[:, 0, :, :]
        elif volume.shape[-1] in (3, 4):    # slices x H x W x channels
            volume = volume[:, :, :, 0]
        else:
            volume = volume[0]

    if volume.ndim == 2:
        volume = volume[np.newaxis, :, :]

    if volume.ndim != 3:
        raise ValueError(f"Could not convert volume to 3D. Final shape: {volume.shape}")

    return volume.astype(np.float32)


def load_dicom_series(dicom_folder: str) -> np.ndarray:
    """
    Load one DICOM series folder and return a correctly sorted 3D volume.
    Output shape: (slices, height, width), real intensity units (rescale slope/intercept applied).
    """
    dicom_files = [
        os.path.join(dicom_folder, f)
        for f in os.listdir(dicom_folder)
        if os.path.isfile(os.path.join(dicom_folder, f)) and f.lower().endswith(".dcm")
    ]
    if len(dicom_files) == 0:
        raise ValueError(f"No DICOM files found in {dicom_folder}")

    slices = []
    for file_path in dicom_files:
        try:
            ds = pydicom.dcmread(file_path)
            img = ds.pixel_array.astype(np.float32)

            # Handle multi-frame / extra-dim single files (keep first frame if 3D+)
            img = np.squeeze(img)
            if img.ndim == 3:
                img = img[0]
            if img.ndim != 2:
                raise ValueError(f"Unsupported DICOM slice shape {img.shape} in {file_path}")

            slope = float(getattr(ds, "RescaleSlope", 1))
            intercept = float(getattr(ds, "RescaleIntercept", 0))
            img = img * slope + intercept

            if hasattr(ds, "ImageOrientationPatient") and hasattr(ds, "ImagePositionPatient"):
                orientation = np.array(ds.ImageOrientationPatient, dtype=np.float32)
                row_cosine = orientation[:3]
                col_cosine = orientation[3:]
                normal = np.cross(row_cosine, col_cosine)
                position = np.array(ds.ImagePositionPatient, dtype=np.float32)
                sort_key = float(np.dot(position, normal))
            elif hasattr(ds, "SliceLocation"):
                sort_key = float(ds.SliceLocation)
            elif hasattr(ds, "InstanceNumber"):
                sort_key = int(ds.InstanceNumber)
            else:
                sort_key = len(slices)

            slices.append((sort_key, img))
        except Exception as e:
            print("Skipped file:", file_path, "| Reason:", e)

    if len(slices) == 0:
        raise ValueError(f"No readable DICOM slices in {dicom_folder}")

    slices.sort(key=lambda x: x[0])
    volume = np.stack([s[1] for s in slices], axis=0)
    volume = clean_volume_shape(volume)  # safety net for any leftover extra dimensions
    return volume


def preprocess_volume(volume: np.ndarray, target_slices: int = 64,
                       target_height: int = 208, target_width: int = 176) -> np.ndarray:
    """
    Input: (slices, height, width) raw intensity volume (or anything clean_volume_shape can fix).
    Output: (target_slices, target_height, target_width) float32 in [0, 1].
    """
    volume = clean_volume_shape(volume)

    lower = np.percentile(volume, 1)
    upper = np.percentile(volume, 99)
    if upper > lower:
        volume = np.clip(volume, lower, upper)

    vmin, vmax = volume.min(), volume.max()
    volume = (volume - vmin) / (vmax - vmin) if vmax > vmin else np.zeros_like(volume, dtype=np.float32)

    num_slices = volume.shape[0]
    if num_slices >= target_slices:
        start = (num_slices - target_slices) // 2
        volume = volume[start:start + target_slices]
    else:
        pad_before = (target_slices - num_slices) // 2
        pad_after = target_slices - num_slices - pad_before
        volume = np.pad(volume, ((pad_before, pad_after), (0, 0), (0, 0)), mode="constant", constant_values=0)

    resized_slices = [
        resize(sl, (target_height, target_width), preserve_range=True, anti_aliasing=True).astype(np.float32)
        for sl in volume
    ]
    return np.stack(resized_slices, axis=0)


def preprocess_one_image(image_folder: str, num_slices: int = 64,
                          img_size_hw: tuple = (208, 176)) -> np.ndarray:
    """End-to-end for a single already-resolved DICOM folder path."""
    volume = load_dicom_series(image_folder)
    return preprocess_volume(volume, target_slices=num_slices,
                              target_height=img_size_hw[0], target_width=img_size_hw[1])
