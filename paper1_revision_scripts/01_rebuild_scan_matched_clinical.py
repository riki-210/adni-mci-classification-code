"""
01_rebuild_scan_matched_clinical.py

Fixes the clinical-imaging temporal-alignment gap flagged in peer review:

  "Clinical visit selection, diagnostic-label assignment, and temporal alignment
   with MRI are insufficiently described."
  "Clinical-only results are evaluated at subject level, while imaging results
   are evaluated at scan level, limiting direct comparison."

WHAT THE ORIGINAL PIPELINE DID (01_Data_Audit.ipynb, cell 5):
  For each subject, all visit-level CDR/MMSE/FAQ/ADAS records were pooled and the
  SINGLE most-complete visit was kept (ties broken m06 > m12 > bl > sc), with NO
  reference to which MRI scan(s) that subject contributed. That one clinical row
  was then broadcast to every scan of that subject, so a subject with scans a year
  apart got the identical clinical snapshot for all of them -- verified empirically
  (see chat) to produce temporal gaps of several months to ~1 year for some subjects.

WHAT THIS SCRIPT DOES INSTEAD:
  Re-does the merge at SCAN level: for every MRI scan (ImageID_Tag, PTID,
  MRI_Acq_Date), find that subject's clinical visit whose VISDATE is nearest in
  time to the scan's acquisition date, and only accept the match if the absolute
  day gap is <= --max-gap-days (default 183 = ~6 months). Scans with no visit in
  range are flagged and reported separately, NOT silently dropped -- you decide
  whether to exclude them or widen the window after seeing how many there are.

  This also directly fixes the evaluation-unit mismatch: the output has one row
  per SCAN (not per subject), so a clinical-only or fusion model trained on this
  file is automatically evaluated on the same unit (scans) as the MRI-only branch,
  using the same StratifiedGroupKFold subject-level folds.

INPUTS (read-only; matches the layout already used by run_baseline.py):
  <results_folder>/adni_image_master_CN_EMCI_LMCI.csv
  <results_folder>/raw/CDR.csv, MMSE.csv, FAQ.csv, ADAS.csv, PTDEMOG_PTDEMOG.csv, APOERES.csv

OUTPUTS (written to <results_folder>, never overwrites the original per-subject files):
  adni_clinical_scanlevel_matched.csv   -- one row per scan that found a match within the window
  scan_clinical_match_report.csv        -- one row per scan: PTID, ImageID_Tag, chosen VISCODE2,
                                            days_offset, matched (bool) -- includes UNMATCHED scans too
  scan_clinical_match_summary.txt       -- printed + saved: how many scans matched at each window,
                                            offset distribution, so you can justify --max-gap-days in the paper

USAGE:
  python 01_rebuild_scan_matched_clinical.py --results-folder /path/to/results --max-gap-days 183
"""

import argparse
import os

import numpy as np
import pandas as pd

CLINICAL_SCORE_COLS = ["MMSE", "ADAS11", "ADAS13", "CDGLOBAL", "CDRSB", "FAQTOTAL"]


def load_and_pool_visits(results_folder):
    """Reproduce the same per-instrument loads as 01_Data_Audit.ipynb, but KEEP VISDATE
    (the original notebook drops it before the completeness/priority selection)."""
    raw = os.path.join(results_folder, "raw")

    cdr = pd.read_csv(os.path.join(raw, "CDR.csv"), low_memory=False)
    mmse = pd.read_csv(os.path.join(raw, "MMSE.csv"), low_memory=False)
    faq = pd.read_csv(os.path.join(raw, "FAQ.csv"), low_memory=False)
    adas = pd.read_csv(os.path.join(raw, "ADAS.csv"), low_memory=False)

    cdr_c = cdr[["PTID", "VISCODE2", "VISDATE", "CDGLOBAL", "CDRSB"]].copy()
    mmse_c = mmse[["PTID", "VISCODE2", "VISDATE", "MMSCORE"]].rename(columns={"MMSCORE": "MMSE"})
    faq_c = faq[["PTID", "VISCODE2", "VISDATE", "FAQTOTAL"]].copy()
    adas_c = adas[["PTID", "VISCODE2", "VISDATE", "TOTSCORE", "TOTAL13"]].rename(
        columns={"TOTSCORE": "ADAS11", "TOTAL13": "ADAS13"}
    )

    # Outer-merge on (PTID, VISCODE2) exactly as the notebook does, but coalesce VISDATE
    # across instruments (a subject's m06 visit should have the same date in every table;
    # take whichever is present in case one instrument is missing that visit's date).
    merged = cdr_c.merge(mmse_c, on=["PTID", "VISCODE2"], how="outer", suffixes=("", "_mmse"))
    merged = merged.merge(faq_c, on=["PTID", "VISCODE2"], how="outer", suffixes=("", "_faq"))
    merged = merged.merge(adas_c, on=["PTID", "VISCODE2"], how="outer", suffixes=("", "_adas"))

    date_cols = [c for c in merged.columns if c.startswith("VISDATE")]
    merged["VISDATE"] = merged[date_cols].bfill(axis=1).iloc[:, 0]
    merged = merged.drop(columns=[c for c in date_cols if c != "VISDATE"])
    merged["VISDATE"] = pd.to_datetime(merged["VISDATE"], errors="coerce")

    return merged[["PTID", "VISCODE2", "VISDATE"] + CLINICAL_SCORE_COLS]


def load_demographics(results_folder, cohort_ptids):
    raw = os.path.join(results_folder, "raw")
    ptdemog = pd.read_csv(os.path.join(raw, "PTDEMOG_PTDEMOG.csv"), low_memory=False)
    apoe = pd.read_csv(os.path.join(raw, "APOERES.csv"), low_memory=False)

    educ = ptdemog[ptdemog["PTID"].isin(cohort_ptids)][["PTID", "PTEDUCAT"]].rename(
        columns={"PTEDUCAT": "Education"}
    )
    educ = educ.dropna(subset=["Education"]).drop_duplicates("PTID", keep="first")

    apoe_c = apoe[apoe["PTID"].isin(cohort_ptids)][["PTID", "GENOTYPE"]].drop_duplicates("PTID", keep="first")
    # APOE4 is not a raw column in APOERES.csv -- it's the number of "4" alleles in
    # GENOTYPE (e.g. "3/4" -> 1, "4/4" -> 2), exactly as 01_Data_Audit.ipynb derives it.
    apoe_c["APOE4"] = apoe_c["GENOTYPE"].apply(lambda g: str(g).count("4") if pd.notna(g) else np.nan)
    return educ, apoe_c


def match_scans_to_visits(image_master, visits, max_gap_days):
    """For every scan, pick the same-subject visit with the smallest |VISDATE - MRI_Acq_Date|.
    Returns a per-scan dataframe with the match (or NaNs + matched=False if none within window,
    or the subject has no dated visits at all)."""
    image_master = image_master.copy()
    image_master["MRI_Acq_Date"] = pd.to_datetime(image_master["MRI_Acq_Date"], errors="coerce")

    visits_by_ptid = {ptid: g.dropna(subset=["VISDATE"]) for ptid, g in visits.groupby("PTID")}

    rows = []
    for _, scan in image_master.iterrows():
        ptid = scan["PTID"]
        acq_date = scan["MRI_Acq_Date"]
        candidates = visits_by_ptid.get(ptid)

        base = {
            "ImageID_Tag": scan["ImageID_Tag"],
            "PTID": ptid,
            "MRI_Acq_Date": acq_date,
            "Research_Group": scan["Research_Group"],
        }

        if candidates is None or len(candidates) == 0 or pd.isna(acq_date):
            rows.append({**base, "VISCODE2": None, "VISDATE": pd.NaT, "days_offset": np.nan,
                         "matched": False, **{c: np.nan for c in CLINICAL_SCORE_COLS}})
            continue

        offsets = (candidates["VISDATE"] - acq_date).abs().dt.days
        best_idx = offsets.idxmin()
        best_offset = offsets.loc[best_idx]
        best_row = candidates.loc[best_idx]

        matched = bool(best_offset <= max_gap_days)
        rows.append({
            **base,
            "VISCODE2": best_row["VISCODE2"],
            "VISDATE": best_row["VISDATE"],
            "days_offset": int(best_offset),
            "matched": matched,
            **{c: (best_row[c] if matched else np.nan) for c in CLINICAL_SCORE_COLS},
        })

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-folder", required=True,
                     help="Same results/ folder run_baseline.py reads from "
                          "(must contain adni_image_master_CN_EMCI_LMCI.csv and raw/).")
    ap.add_argument("--max-gap-days", type=int, default=183,
                     help="Max |scan_date - visit_date| to accept a match (default 183 ~= 6 months).")
    args = ap.parse_args()

    results_folder = args.results_folder

    image_master = pd.read_csv(os.path.join(results_folder, "adni_image_master_CN_EMCI_LMCI.csv"))
    image_master["ImageID_Tag"] = "I" + image_master["ImageID"].astype(str).str.replace("I", "", regex=False).str.strip()
    cohort_ptids = set(image_master["PTID"])

    print(f"Scans to match: {len(image_master)} | subjects: {image_master['PTID'].nunique()}")

    print("Loading and pooling raw ADNI visit tables (CDR/MMSE/FAQ/ADAS)...")
    visits = load_and_pool_visits(results_folder)
    visits = visits[visits["PTID"].isin(cohort_ptids)]

    print(f"Matching each scan to its nearest-in-time visit (window = +/-{args.max_gap_days} days)...")
    matched = match_scans_to_visits(image_master, visits, args.max_gap_days)

    educ, apoe_c = load_demographics(results_folder, cohort_ptids)
    demo = image_master[["PTID", "Sex", "Age"]].drop_duplicates("PTID")

    scan_level = matched.merge(demo, on="PTID", how="left")
    scan_level = scan_level.merge(apoe_c, on="PTID", how="left")
    scan_level = scan_level.merge(educ, on="PTID", how="left")

    n_total = len(scan_level)
    n_matched = int(scan_level["matched"].sum())
    n_unmatched = n_total - n_matched

    print("\n" + "=" * 70)
    print(f"Total scans:            {n_total}")
    print(f"Matched within window:  {n_matched} ({100*n_matched/n_total:.1f}%)")
    print(f"NOT matched (no visit within +/-{args.max_gap_days}d, or no dated visit at all): {n_unmatched}")

    offsets = scan_level.loc[scan_level["matched"], "days_offset"]
    if len(offsets):
        print("\nDay-offset distribution among matched scans:")
        print(offsets.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]).to_string())

    # Diagnostic: how many additional scans WOULD match at wider windows, so you can
    # justify the chosen --max-gap-days (or pick a different one) with real numbers.
    print("\nSensitivity to window size (cumulative % of scans matched):")
    all_offsets = matched.copy()
    for window in [30, 90, 183, 274, 365, 548, 730]:
        # recompute matched-count at this window from the already-computed best offset
        # (best offset doesn't change with window; only the accept/reject threshold does)
        n_within = int((all_offsets["days_offset"] <= window).sum())
        print(f"  <= {window:4d} days: {n_within:5d} / {n_total} ({100*n_within/n_total:.1f}%)")

    out_matched = scan_level[scan_level["matched"]].drop(columns=["matched"])
    out_matched_path = os.path.join(results_folder, "adni_clinical_scanlevel_matched.csv")
    out_matched.to_csv(out_matched_path, index=False)
    print(f"\nSaved matched scan-level clinical file: {out_matched_path} ({len(out_matched)} rows)")

    report_path = os.path.join(results_folder, "scan_clinical_match_report.csv")
    scan_level.to_csv(report_path, index=False)
    print(f"Saved full match report (incl. unmatched scans): {report_path}")

    summary_path = os.path.join(results_folder, "scan_clinical_match_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"max_gap_days={args.max_gap_days}\n")
        f.write(f"total_scans={n_total}\nmatched={n_matched}\nunmatched={n_unmatched}\n")
        if len(offsets):
            f.write(offsets.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]).to_string())
            f.write("\n")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
