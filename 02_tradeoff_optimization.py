#!/usr/bin/env python3
"""
Analysis 2, Step 2: Tradeoff Parameter Optimization
=====================================================
Builds one representative PBS baseline community model and sweeps tradeoff
values [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99] to select the highest value
where >= 90% of taxa maintain growth (Diener et al. 2024 criterion).

Input:
  - data/16s/genus_abundance_micom.csv     (MICOM-ready, AGORA2-mapped names)
  - data/16s/Lox_mapping_file.csv
  - data/agora2/agora201_refseq216_genus_1.qza
  - /home/noahhutc/micom_data/agora/eu_average_diet/vmh_eu_average_agora.qza

Output:
  - analysis_2_micom/results/tradeoff_optimization.csv
  - analysis_2_micom/results/selected_tradeoff.json
  - analysis_2_micom/results/fig_tradeoff_optimization.png/svg
  - analysis_2_micom/results/tradeoff_models/   (temporary built models)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import zipfile
import json
import os
import warnings
warnings.filterwarnings("ignore")

os.environ["MICOM_SOLVER"] = "gurobi"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# CONFIGURATION
# =============================================================================
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR    = PROJECT_DIR / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# NOTE: unclassified_* columns in this file are stored as "unclassified *"
# (space, not underscore) to match the AGORA2 manifest genus column format.
GENUS_TABLE_FILE = DATA_DIR / "16s" / "genus_abundance_micom.csv"
METADATA_FILE    = DATA_DIR / "16s" / "Lox_mapping_file.csv"
AGORA2_QZA       = DATA_DIR / "agora2" / "agora201_refseq216_genus_1.qza"
EU_DIET_QZA      = Path(__file__).resolve().parent / "data" / "agora2" / "vmh_eu_average_agora.qza"

# Tradeoff sweep
TRADEOFF_VALUES  = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])

# Selection criterion
MIN_TAXA_GROWING_PCT = 90.0
GROWTH_THRESHOLD     = 1e-6
MIN_ABUNDANCE        = 0.001   # 0.1%

MODEL_OUT_DIR = RESULTS_DIR / "tradeoff_models"
MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# HELPERS
# =============================================================================

def load_medium_from_qza(qza_path):
    """Load diet medium CSV from inside a QIIME2 .qza file."""
    with zipfile.ZipFile(qza_path) as z:
        csv_files = [f for f in z.namelist() if f.endswith("medium.csv")]
        if not csv_files:
            csv_files = [f for f in z.namelist() if f.endswith(".csv")]
        with z.open(csv_files[0]) as f:
            df = pd.read_csv(f)
    # micom expects columns: reaction, flux
    if "reaction" not in df.columns:
        df = df.rename(columns={df.columns[0]: "reaction",
                                  df.columns[1]: "flux"})
    return df[["reaction", "flux"]].copy()


def build_taxonomy_df(genus_table, sample_id):
    """Build micom taxonomy DataFrame for a single sample.

    Columns required by micom.workflows.build:
      sample_id, id (taxon label), genus, abundance
    """
    abundances = genus_table.loc[sample_id].copy()
    # Re-normalise to relative
    abundances = abundances / abundances.sum()
    # Filter to threshold
    abundances = abundances[abundances >= MIN_ABUNDANCE]
    if abundances.empty:
        raise ValueError(f"No genera above {MIN_ABUNDANCE} for {sample_id}")

    df = pd.DataFrame({
        "sample_id": sample_id,
        "id":        abundances.index,
        "genus":     abundances.index,
        "abundance": abundances.values,
    })
    return df


def plot_tradeoff_results(results_df, selected_tradeoff, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    ax = axes[0]
    ax.plot(results_df["tradeoff"], results_df["pct_growing"],
            "o-", color="#EE6677", linewidth=2, markersize=8)
    ax.axhline(y=MIN_TAXA_GROWING_PCT, color="gray", linestyle="--",
               label=f"{MIN_TAXA_GROWING_PCT}% threshold")
    ax.axvline(x=selected_tradeoff, color="orange", linestyle="--",
               label=f"selected={selected_tradeoff}")
    ax.set_xlabel("Tradeoff")
    ax.set_ylabel("% Taxa with growth > 1e-6")
    ax.set_title("Taxa Growing vs. Tradeoff")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 105)

    ax = axes[1]
    ax.plot(results_df["tradeoff"], results_df["growth_std"],
            "s-", color="#4477AA", linewidth=2, markersize=8)
    ax.set_xlabel("Tradeoff")
    ax.set_ylabel("Growth Rate Std Dev")
    ax.set_title("Growth Rate Variability")

    ax = axes[2]
    ax.plot(results_df["tradeoff"], results_df["growth_range"],
            "D-", color="#228833", linewidth=2, markersize=8)
    ax.set_xlabel("Tradeoff")
    ax.set_ylabel("Growth Rate Range (max - min)")
    ax.set_title("Growth Rate Range")

    plt.suptitle("MICOM Tradeoff Optimization — EU Average Diet", fontsize=13)
    plt.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(out_dir / f"fig_tradeoff_optimization.{ext}",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("ANALYSIS 2.2: MICOM Tradeoff Parameter Optimization")
    print("=" * 70)

    from micom.workflows import build, tradeoff as tradeoff_workflow

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print("\n[1] Loading genus table and metadata...")
    genus_table = pd.read_csv(GENUS_TABLE_FILE, index_col=0)
    metadata    = pd.read_csv(METADATA_FILE)
    print(f"  Genus table: {genus_table.shape[0]} samples × {genus_table.shape[1]} genera")
    print(f"  Metadata:    {len(metadata)} rows")

    # ------------------------------------------------------------------
    # 2. Select representative baseline sample (PBS, 0h, highest diversity)
    # ------------------------------------------------------------------
    print("\n[2] Selecting representative PBS baseline sample...")
    baseline_meta = metadata[(metadata["tp"] == "0h") &
                              (metadata["trt"] == "PBS")]
    if baseline_meta.empty:
        baseline_meta = metadata[metadata["tp"] == "0h"]

    best_sample, best_n = None, 0
    for sid in baseline_meta["sample_id"].values:
        if sid in genus_table.index:
            n = (genus_table.loc[sid] / genus_table.loc[sid].sum()
                 >= MIN_ABUNDANCE).sum()
            if n > best_n:
                best_n, best_sample = n, sid

    if best_sample is None:
        print("  ERROR: No matching sample IDs found!")
        return
    print(f"  Selected: {best_sample}  ({best_n} genera ≥ {MIN_ABUNDANCE})")

    # ------------------------------------------------------------------
    # 3. Build taxonomy DataFrame and run micom build
    # ------------------------------------------------------------------
    print("\n[3] Building MICOM community model (single sample)...")
    taxonomy_df = build_taxonomy_df(genus_table, best_sample)
    print(f"  {len(taxonomy_df)} genera in taxonomy")

    manifest = build(
        taxonomy   = taxonomy_df,
        model_db   = str(AGORA2_QZA),
        out_folder = str(MODEL_OUT_DIR),
        cutoff     = MIN_ABUNDANCE,
        threads    = 1,
        solver     = "gurobi",
    )
    print(f"  Built {len(manifest)} community models")

    # ------------------------------------------------------------------
    # 4. Load EU average diet
    # ------------------------------------------------------------------
    print("\n[4] Loading EU average diet...")
    medium_df = load_medium_from_qza(EU_DIET_QZA)
    print(f"  {len(medium_df)} exchange reactions")

    # ------------------------------------------------------------------
    # 5. Tradeoff sweep
    # ------------------------------------------------------------------
    print(f"\n[5] Sweeping {len(TRADEOFF_VALUES)} tradeoff values: "
          f"{TRADEOFF_VALUES.tolist()}...")
    growth_df = tradeoff_workflow(
        manifest     = manifest,
        model_folder = str(MODEL_OUT_DIR),
        medium       = medium_df,
        tradeoffs    = TRADEOFF_VALUES,
        threads      = 1,
    )
    print(f"  Tradeoff sweep complete. Rows: {len(growth_df)}")

    # ------------------------------------------------------------------
    # 6. Summarize results per tradeoff value
    # ------------------------------------------------------------------
    print("\n[6] Summarizing results...")
    records = []
    for tv in TRADEOFF_VALUES:
        sub = growth_df[
            (growth_df["tradeoff"].round(3) == round(tv, 3)) &
            (growth_df["taxon"] != "medium")
        ]["growth_rate"].dropna()
        if sub.empty:
            records.append({"tradeoff": tv, "n_taxa": 0, "n_growing": 0,
                             "pct_growing": 0.0, "growth_std": np.nan,
                             "growth_range": np.nan})
            continue
        n_growing = (sub > GROWTH_THRESHOLD).sum()
        records.append({
            "tradeoff":    tv,
            "n_taxa":      len(sub),
            "n_growing":   int(n_growing),
            "pct_growing": 100 * n_growing / len(sub),
            "growth_std":  float(sub.std()),
            "growth_range": float(sub.max() - sub.min()),
        })
    results_df = pd.DataFrame(records)
    print(results_df[["tradeoff","n_taxa","n_growing","pct_growing"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 7. Select optimal tradeoff
    # ------------------------------------------------------------------
    viable = results_df[results_df["pct_growing"] >= MIN_TAXA_GROWING_PCT]
    if not viable.empty:
        selected_row = viable.loc[viable["tradeoff"].idxmax()]
    else:
        selected_row = results_df.loc[results_df["pct_growing"].idxmax()]
        print(f"\n  WARNING: No tradeoff achieved {MIN_TAXA_GROWING_PCT}% "
              f"growing — using best available")

    selected_tradeoff = float(selected_row["tradeoff"])
    print(f"\n  *** SELECTED TRADEOFF: {selected_tradeoff} "
          f"({selected_row['pct_growing']:.1f}% taxa growing, "
          f"{int(selected_row['n_growing'])}/{int(selected_row['n_taxa'])}) ***")

    # ------------------------------------------------------------------
    # 8. Save outputs
    # ------------------------------------------------------------------
    results_df.to_csv(RESULTS_DIR / "tradeoff_optimization.csv", index=False)
    growth_df.to_csv(RESULTS_DIR / "tradeoff_raw_growth.csv", index=False)

    selection_info = {
        "selected_tradeoff":      selected_tradeoff,
        "pct_taxa_growing":       float(selected_row["pct_growing"]),
        "n_growing":              int(selected_row["n_growing"]),
        "n_taxa":                 int(selected_row["n_taxa"]),
        "representative_sample":  best_sample,
        "diet":                   "EU average (vmh_eu_average_agora)",
        "min_abundance_threshold": MIN_ABUNDANCE,
        "growth_threshold":        GROWTH_THRESHOLD,
        "selection_criterion":     f"Highest tradeoff with >={MIN_TAXA_GROWING_PCT}% taxa growing",
    }
    with open(RESULTS_DIR / "selected_tradeoff.json", "w") as f:
        json.dump(selection_info, f, indent=2)

    print("\n[7] Generating diagnostic plot...")
    plot_tradeoff_results(results_df, selected_tradeoff, RESULTS_DIR)

    print(f"\n[DONE]")
    print(f"  tradeoff_optimization.csv, selected_tradeoff.json")
    print(f"  fig_tradeoff_optimization.png/svg")
    print(f"\n  *** CHECKPOINT: Review selected tradeoff ({selected_tradeoff})"
          f" before Step 3 ***")


if __name__ == "__main__":
    main()
