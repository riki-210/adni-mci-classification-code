# ADNI MCI staging: analysis code

Code for the MCI staging study by A. Sarkar and D. Soni (manuscript under review) and for the
re-analyses reported in the first author's PhD pre-synopsis (JIIT Noida).

**No data are included.** The code needs ADNI MRI scans and clinical tables, which are available
only to approved users from the ADNI database (https://adni.loni.usc.edu) under its Data Use
Agreement. No participant identifiers, per-scan results, predictions, model weights or logs are in
this repository.

## Contents
- `preprocessing.py`, `dataset.py`, `models.py`, `train.py`, `utils.py`: preprocessing, data loading,
  models and training loop.
- `run_baseline*.py`, `run_fusion.py`, `ensemble_majority_vote.py`, `clean_contaminated_results.py`:
  the image baselines, the end-to-end fusion model and the ensemble.
- `paper1_revision_scripts/01_*` to `10_*`: the revision analyses, in run order (scan-matched clinical
  table, 2x2 augmentation/weighting ablation, clinical baseline and circularity check,
  participant-clustered statistics, class-agnostic control, seed variance, MRI embeddings,
  feature-level fusion, nested MRI branch, fully nested late fusion). Files ending `_v1` are earlier
  versions kept for the record; the files without the suffix produced the reported results.
- `*.pbs`: PBS job files for the JIIT cluster; edit the resource lines and paths for your own system.
- `environment_versions.txt`: Python and package versions used.

## Paths
Paths in the job files are relative to `$HOME`; set them to where your ADNI copy lives.

## Licence
MIT (code only).
