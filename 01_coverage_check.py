#!/usr/bin/env python3
"""
Analysis 2, Step 1: AGORA2 GEM Coverage Check
================================================
Checks what fraction of 16S genus-level abundance has AGORA2 GEM coverage.
Handles GG2/GTDB genus names by attempting GTDB→NCBI name mapping.

Input:
  - data/16s/genus_abundance_table.csv   (samples x genera, relative abundance)
  - data/agora2/agora201_refseq216_genus_1.qza
  - data/16s/Lox_mapping_file.csv

Output:
  - analysis_2_micom/results/agora2_coverage_report.csv
  - analysis_2_micom/results/missing_genera.csv
  - analysis_2_micom/results/gtdb_ncbi_name_map.csv
  - analysis_2_micom/results/agora2_coverage_summary.txt
"""

import pandas as pd
import numpy as np
from pathlib import Path
import zipfile
import os
import re

# =============================================================================
# CONFIGURATION
# =============================================================================
PROJECT_DIR  = Path(__file__).resolve().parent
DATA_DIR     = PROJECT_DIR / "data"
RESULTS_DIR  = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ASV_TABLE_FILE = DATA_DIR / "16s" / "genus_abundance_table.csv"
METADATA_FILE  = DATA_DIR / "16s" / "Lox_mapping_file.csv"
AGORA2_QZA     = DATA_DIR / "agora2" / "agora201_refseq216_genus_1.qza"

MIN_ABUNDANCE = 0.001   # 0.1% per-sample threshold (Gibbons lab convention)

# GTDB-specific genera that have no direct NCBI equivalent but belong to
# families with AGORA2 unclassified_* catch-all models.
# Curated from family assignments in GG2 taxonomy.
GTDB_FAMILY_FALLBACK = {
    # Muribaculaceae (Bacteroidota) — type genus in AGORA2 is Muribaculum
    "Lepagella":              "Muribaculum",
    # Lachnospiraceae GTDB genera → AGORA2 catch-all
    "COE1":                   "unclassified_Lachnospiraceae",
    "Kineothrix":             "unclassified_Lachnospiraceae",
    "UBA3282":                "unclassified_Lachnospiraceae",
    "Petralouisia":           "unclassified_Lachnospiraceae",
    "Porcincola":             "unclassified_Lachnospiraceae",
    "MD308":                  "unclassified_Lachnospiraceae",
    "Luxibacter":             "unclassified_Lachnospiraceae",
    "Schaedlerella":          "unclassified_Lachnospiraceae",
    "Hominisplanchenecus_A":  "unclassified_Lachnospiraceae",
    "Otoolea_134526":         "unclassified_Lachnospiraceae",
    "Otoolea_134252":         "unclassified_Lachnospiraceae",
    "Butyribacter":           "unclassified_Lachnospiraceae",
    "Ventrisoma":             "unclassified_Lachnospiraceae",
    "Laedolimicola":          "unclassified_Lachnospiraceae",
    "Lientehia":              "unclassified_Lachnospiraceae",
    "Sporofaciens":           "unclassified_Lachnospiraceae",
    "Suilimivivens":          "unclassified_Lachnospiraceae",
    "Choladousia":            "unclassified_Lachnospiraceae",
    "Catenibacillus":         "unclassified_Lachnospiraceae",
    "Brotaphodocola":         "unclassified_Lachnospiraceae",
    "Bilifractor":            "unclassified_Lachnospiraceae",
    "Alitiscatomonas":        "unclassified_Lachnospiraceae",
    "Acetitomaculum":         "unclassified_Lachnospiraceae",
    "C-53":                   "unclassified_Lachnospiraceae",
    "G11":                    "unclassified_Lachnospiraceae",
    "CAG-632":                "unclassified_Lachnospiraceae",
}

KEY_LOX_RESPONDERS    = ["Roseburia", "Lachnoclostridium", "Blautia",
                          "Coprococcus", "Anaerostipes", "Lachnospira"]
KEY_LACTATE_PRODUCERS = ["Lactobacillus", "Ligilactobacillus",
                          "Lactiplantibacillus", "Bifidobacterium",
                          "Streptococcus", "Enterococcus"]
KEY_BUTYRATE_PRODUCERS = ["Faecalibacterium", "Roseburia", "Eubacterium",
                           "Subdoligranulum", "Coprococcus", "Anaerostipes",
                           "Butyricicoccus"]


# =============================================================================
# HELPERS
# =============================================================================

def list_agora_models_from_qza(qza_path):
    """Extract genus model names from AGORA2 .qza (zip) file."""
    available = set()
    with zipfile.ZipFile(qza_path, "r") as z:
        for name in z.namelist():
            if name.endswith(".json") or name.endswith(".xml") or \
               name.endswith(".xml.gz"):
                stem = Path(name).stem.replace(".xml", "")
                available.add(stem)
    return available


def gtdb_to_ncbi(genus_name, agora_models):
    """
    Attempt to map a GTDB-style genus name to an NCBI/AGORA2 name.

    Strategy (applied in order):
      1. Exact match
      2. Strip trailing _[A-Z] suffix         e.g. Roseburia_B     → Roseburia
      3. Strip trailing _[A-Z]_digits suffix  e.g. Blautia_A_141780 → Blautia
      4. Strip trailing _digits suffix        e.g. Otoolea_134252   → (unlikely match)
      5. No match → return None
    """
    if genus_name in agora_models:
        return genus_name, "exact"

    # Strip _[A-Z] suffix (e.g. Roseburia_B, Clostridium_T)
    m = re.match(r"^(.+)_[A-Z]$", genus_name)
    if m and m.group(1) in agora_models:
        return m.group(1), "strip_letter_suffix"

    # Strip _[A-Z]_digits suffix (e.g. Blautia_A_141780, Hungatella_A_128155)
    m = re.match(r"^(.+)_[A-Z]_\d+$", genus_name)
    if m and m.group(1) in agora_models:
        return m.group(1), "strip_letter_digit_suffix"

    # Strip trailing _digits suffix (e.g. Otoolea_134252)
    m = re.match(r"^(.+)_\d+$", genus_name)
    if m and m.group(1) in agora_models:
        return m.group(1), "strip_digit_suffix"

    # Strip everything after first underscore (last resort)
    base = genus_name.split("_")[0]
    if base != genus_name and base in agora_models:
        return base, "strip_all_suffixes"

    return None, "no_match"


def check_coverage(genus_abundances, available_models):
    total   = sum(genus_abundances.values())
    covered = sum(v for k, v in genus_abundances.items() if k in available_models)
    n       = len(genus_abundances)
    n_cov   = sum(1 for k in genus_abundances if k in available_models)
    return {
        "n_genera_total":      n,
        "n_genera_covered":    n_cov,
        "pct_genera_covered":  100 * n_cov / max(n, 1),
        "total_abundance":     total,
        "covered_abundance":   covered,
        "pct_abundance_covered": 100 * covered / max(total, 1e-10),
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("ANALYSIS 2.1: AGORA2 GEM Coverage Check")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load AGORA2 model names
    # ------------------------------------------------------------------
    print("\n[1] Loading AGORA2 model names from .qza...")
    if not AGORA2_QZA.exists():
        print(f"  ERROR: {AGORA2_QZA} not found.")
        return
    agora_models = list_agora_models_from_qza(AGORA2_QZA)
    print(f"  {len(agora_models)} genus-level models available in AGORA2")

    # ------------------------------------------------------------------
    # 2. Load genus abundance table
    # ------------------------------------------------------------------
    print("\n[2] Loading genus abundance table...")
    if not ASV_TABLE_FILE.exists():
        print(f"  ERROR: {ASV_TABLE_FILE} not found.")
        return
    genus_table = pd.read_csv(ASV_TABLE_FILE, index_col=0)
    print(f"  {genus_table.shape[0]} samples x {genus_table.shape[1]} genera")

    # Already relative abundance from export script; re-normalise just in case
    row_sums = genus_table.sum(axis=1)
    genus_rel = genus_table.div(row_sums, axis=0)

    # ------------------------------------------------------------------
    # 3. Build GTDB→NCBI name map for all genera in our data
    # ------------------------------------------------------------------
    print("\n[3] Mapping GG2/GTDB genus names to AGORA2 (NCBI/RefSeq) names...")
    name_map_records = []
    rename_dict = {}   # original_name → agora_name (or original if exact)

    for genus in genus_rel.columns:
        agora_name, method = gtdb_to_ncbi(genus, agora_models)
        # Tier 2: GTDB-specific family fallback
        if agora_name is None and genus in GTDB_FAMILY_FALLBACK:
            agora_name = GTDB_FAMILY_FALLBACK[genus]
            method = "gtdb_family_fallback"
        name_map_records.append({
            "gg2_genus":    genus,
            "agora_genus":  agora_name,
            "match_method": method,
        })
        if agora_name is not None:
            rename_dict[genus] = agora_name
        # else: no AGORA model — genus will remain unmapped

    name_map_df = pd.DataFrame(name_map_records)
    matched    = name_map_df[name_map_df["match_method"] != "no_match"]
    unmatched  = name_map_df[name_map_df["match_method"] == "no_match"]

    print(f"  Matched:   {len(matched)} / {len(name_map_df)} genera")
    print(f"  Unmatched: {len(unmatched)} / {len(name_map_df)} genera")

    # Show match method breakdown
    for method, grp in matched.groupby("match_method"):
        print(f"    {method}: {len(grp)}")

    # Show top unmatched by mean abundance
    mean_abund = genus_rel.mean()
    unmatched_abund = unmatched.copy()
    unmatched_abund["mean_abund"] = unmatched_abund["gg2_genus"].map(mean_abund)
    unmatched_abund = unmatched_abund.sort_values("mean_abund", ascending=False)
    print(f"\n  Top unmatched genera by mean abundance:")
    print(f"  {'Genus':<45} {'Mean abund':>12}")
    for _, row in unmatched_abund.head(15).iterrows():
        print(f"  {row['gg2_genus']:<45} {row['mean_abund']*100:>11.2f}%")

    # ------------------------------------------------------------------
    # 4. Apply name mapping and compute per-sample coverage
    # ------------------------------------------------------------------
    print("\n[4] Computing per-sample AGORA2 coverage (after name mapping)...")
    genus_mapped = genus_rel.rename(columns=rename_dict)

    # If two GTDB genera mapped to the same AGORA genus, sum them
    genus_mapped = genus_mapped.T.groupby(level=0).sum().T

    coverage_results = []
    for sample_id in genus_mapped.index:
        sample_abund = genus_mapped.loc[sample_id]
        sample_abund = sample_abund[sample_abund >= MIN_ABUNDANCE]
        result = check_coverage(sample_abund.to_dict(), agora_models)
        result["sample_id"] = sample_id
        coverage_results.append(result)

    coverage_df = pd.DataFrame(coverage_results)

    mean_pct = coverage_df["pct_abundance_covered"].mean()
    min_pct  = coverage_df["pct_abundance_covered"].min()
    print(f"  Mean abundance coverage: {mean_pct:.1f}%")
    print(f"  Min  abundance coverage: {min_pct:.1f}%")
    print(f"  Mean genera coverage:    {coverage_df['pct_genera_covered'].mean():.1f}%")

    if mean_pct < 50:
        print("\n  *** WARNING: Mean coverage < 50%! Flag before proceeding. ***")

    # ------------------------------------------------------------------
    # 5. Key taxa check
    # ------------------------------------------------------------------
    print("\n[5] Key taxa coverage...")
    all_mapped_genera = set(genus_mapped.columns)
    for label, taxa_list in [("LOX responders",    KEY_LOX_RESPONDERS),
                              ("Lactate producers", KEY_LACTATE_PRODUCERS),
                              ("Butyrate producers",KEY_BUTYRATE_PRODUCERS)]:
        print(f"\n  --- {label} ---")
        for genus in taxa_list:
            in_data   = genus in all_mapped_genera
            has_model = genus in agora_models
            if in_data:
                mean_ab = genus_mapped[genus].mean() * 100
                print(f"    {genus:<25} data={mean_ab:.2f}%  model={'YES' if has_model else 'NO'}")
            else:
                print(f"    {genus:<25} not in 16S data  model={'YES' if has_model else 'NO'}")

    # ------------------------------------------------------------------
    # 6. Missing genera report
    # ------------------------------------------------------------------
    missing = []
    for genus in all_mapped_genera:
        mean_ab = genus_mapped[genus].mean()
        if mean_ab >= MIN_ABUNDANCE and genus not in agora_models:
            missing.append({
                "genus": genus,
                "mean_relative_abundance": mean_ab,
                "pct_samples_present": (genus_mapped[genus] > 0).mean() * 100,
            })
    missing_df = pd.DataFrame(missing).sort_values(
        "mean_relative_abundance", ascending=False)

    # ------------------------------------------------------------------
    # 7. Save outputs
    # ------------------------------------------------------------------
    # Save MICOM-ready genus table (mapped names, samples x genera)
    # IMPORTANT: AGORA2 manifest uses spaces in "unclassified *" genus names
    # (e.g. "unclassified Lachnospiraceae"), not underscores. Rename columns
    # so MICOM's pd.merge on the genus column succeeds.
    genus_micom = genus_mapped.rename(
        columns=lambda c: c.replace("unclassified_", "unclassified ") if c.startswith("unclassified_") else c
    )
    micom_table_path = DATA_DIR / "16s" / "genus_abundance_micom.csv"
    genus_micom.reset_index().rename(columns={"index": "sample_id"}).to_csv(
        micom_table_path, index=False)
    print(f"  Note: 'unclassified_*' columns renamed to 'unclassified *' to match AGORA2 manifest")
    print(f"\n  MICOM-ready table saved: {micom_table_path}")
    print(f"  Dimensions: {genus_mapped.shape[0]} samples x {genus_mapped.shape[1]} genera")

    coverage_df.to_csv(RESULTS_DIR / "agora2_coverage_report.csv", index=False)
    missing_df.to_csv(RESULTS_DIR / "missing_genera.csv", index=False)
    name_map_df.to_csv(RESULTS_DIR / "gtdb_ncbi_name_map.csv", index=False)

    # Text summary
    summary_lines = [
        "=" * 70,
        "AGORA2 Coverage Summary",
        "=" * 70,
        f"Genus table: {genus_table.shape[0]} samples x {genus_table.shape[1]} genera",
        f"AGORA2 models: {len(agora_models)}",
        "",
        "--- Name mapping (GG2/GTDB → AGORA2/NCBI) ---",
        f"  Matched:   {len(matched)} genera",
        f"  Unmatched: {len(unmatched)} genera",
        "",
        "--- Per-sample coverage (after mapping, ≥0.1% threshold) ---",
        f"  Mean abundance covered: {mean_pct:.1f}%",
        f"  Min  abundance covered: {min_pct:.1f}%",
        "",
        "--- Top genera missing from AGORA2 ---",
    ] + [
        f"  {r['genus']:<40} {r['mean_relative_abundance']*100:.2f}%"
        for _, r in missing_df.head(20).iterrows()
    ] + [
        "",
        "CHECKPOINT: Review before proceeding to tradeoff optimisation.",
    ]
    (RESULTS_DIR / "agora2_coverage_summary.txt").write_text("\n".join(summary_lines))

    print(f"\n[DONE]")
    print(f"  agora2_coverage_report.csv, missing_genera.csv, gtdb_ncbi_name_map.csv")
    print(f"  agora2_coverage_summary.txt")
    print(f"\n  *** CHECKPOINT: Review coverage before Step 2 ***")


if __name__ == "__main__":
    main()
