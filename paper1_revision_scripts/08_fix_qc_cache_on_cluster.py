"""
08_fix_qc_cache_on_cluster.py -- RUN THIS ON THE CLUSTER, once you're back on it.

Background: scripts 05-07 (run on your laptop, against the raw DICOMs) proved that
all 536 CN scans excluded by QC are NOT degenerate -- the cluster's cached
image_qc_levels.csv has stale min_unique_levels=1/2 values for them (almost
certainly left over from an older preprocessing.py version), while reprocessing
from raw DICOM gives min_unique_levels=254-256 for every single one (threshold
is 20). qc_recovery_report.csv (produced by script 07) has the corrected value
for each of these 536 ImageID_Tags.

This script does exactly one thing: it patches image_qc_levels.csv on the cluster
so those 536 rows carry the correct min_unique_levels instead of the stale ones.
It does NOT touch anything else, does NOT retrain anything, and keeps a timestamped
backup of the original file before writing.

Prerequisites before running this (see chat for the file-transfer steps):
  1. Copy the 536 recovered .npy files from your laptop's processed_recovered\\ folder
     into the cluster's processed/ folder (same folder as all your other .npy files,
     e.g. ~/adni_project/data/processed/). Without this step, run_baseline.py/run_fusion.py
     will pass QC for these images but then crash trying to np.load() a file that
     doesn't exist on the cluster.
  2. Copy qc_recovery_report.csv from your laptop's results\\ folder up to the cluster's
     results/ folder (same folder as image_qc_levels.csv).

Usage (on the cluster, from the codes/paper1_revision_scripts folder):
    python 08_fix_qc_cache_on_cluster.py --results-folder ~/adni_project/data/ADNI_Project/results

Reads:  <results-folder>/image_qc_levels.csv          (existing, full cache -- ~3537 rows)
        <results-folder>/qc_recovery_report.csv        (536 rows, from script 07)
Writes: <results-folder>/image_qc_levels.csv            (patched in place)
        <results-folder>/image_qc_levels.csv.bak_<timestamp>  (backup of the original)
"""

import argparse
import datetime
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-folder", required=True)
    ap.add_argument("--recovery-report", default="qc_recovery_report.csv")
    ap.add_argument("--qc-cache", default="image_qc_levels.csv")
    args = ap.parse_args()

    results_folder = os.path.expanduser(args.results_folder)
    qc_path = os.path.join(results_folder, args.qc_cache)
    recovery_path = os.path.join(results_folder, args.recovery_report)

    qc_df = pd.read_csv(qc_path)
    recovery_df = pd.read_csv(recovery_path)

    print(f"Loaded QC cache: {len(qc_df)} rows from {qc_path}")
    print(f"Loaded recovery report: {len(recovery_df)} rows from {recovery_path}")

    if not recovery_df["passes_qc_now"].all():
        n_bad = (~recovery_df["passes_qc_now"]).sum()
        print(f"\nWARNING: {n_bad} rows in the recovery report have passes_qc_now=False "
              "or errored -- these will be SKIPPED (left at their old cached value), "
              "not patched in. Review these separately before assuming they're fine.")
    recovery_df = recovery_df[recovery_df["passes_qc_now"] == True]  # noqa: E712

    # Sanity check: every recovered ID should already exist in the QC cache (it was
    # excluded by it, after all) -- if any are missing, something upstream doesn't match.
    missing = set(recovery_df["ImageID_Tag"]) - set(qc_df["ImageID_Tag"])
    if missing:
        print(f"\nWARNING: {len(missing)} ImageID_Tag(s) from the recovery report are NOT "
              f"in image_qc_levels.csv at all (unexpected): {sorted(missing)[:10]}...")

    # Backup before writing anything.
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = qc_path + f".bak_{ts}"
    qc_df.to_csv(backup_path, index=False)
    print(f"\nBackup written: {backup_path}")

    # Patch: build a lookup of corrected values, update matching rows in place.
    correction_map = dict(zip(recovery_df["ImageID_Tag"], recovery_df["new_min_unique_levels"]))
    n_before_pass = (qc_df["min_unique_levels"] >= 20).sum()

    mask = qc_df["ImageID_Tag"].isin(correction_map)
    n_patched = mask.sum()
    qc_df.loc[mask, "min_unique_levels"] = qc_df.loc[mask, "ImageID_Tag"].map(correction_map)

    n_after_pass = (qc_df["min_unique_levels"] >= 20).sum()

    qc_df.to_csv(qc_path, index=False)
    print(f"\nPatched {n_patched} rows in {qc_path}")
    print(f"Images passing QC (>=20 unique levels): {n_before_pass} -> {n_after_pass} "
          f"(+{n_after_pass - n_before_pass})")
    print("\nDone. image_qc_levels.csv is now corrected. Before rerunning run_baseline.py / "
          "run_fusion.py, make sure the 536 recovered .npy files are actually present in your "
          "processed/ folder on the cluster (step 1 in this script's docstring) -- otherwise "
          "the run will crash trying to load them.")


if __name__ == "__main__":
    main()
