#!/usr/bin/env python3
"""
Analysis 2, Step 3: Build Community Models & Run Simulations
=============================================================
Simulation design:
  native       — all 77 samples: gut community only (no B. subtilis)
  chassis_only — GFP + LOX samples: gut community + B. subtilis (no LOX flux)
  with_lox     — LOX samples only: gut community + B. subtilis + forced L-lactate uptake

B. subtilis parameters (confirmed from fecal CFU data):
  abundance = 3% (0.03); sensitivity run at 1% (0.01)
  LOX flux = forced L-lactate uptake (EX_lac_L reaction upper_bound constrained)

Workflow:
  1. Build native community models (all samples) via micom.workflows.build()
  2. Run native grow via micom.workflows.grow()
  3. Build chassis communities (GFP + LOX) — Bacillus added at 3%
  4. Run chassis grow
  5. For LOX samples: apply LOX flux constraint via Community() and run individually

Checkpoint/resume:
  Each phase writes a checkpoint file before moving on.
  Re-running the script skips completed phases and resumes interrupted LOX samples.
  Checkpoint files are stored in analysis_2_micom/results/checkpoints/.

Input:
  - data/16s/genus_abundance_micom.csv
  - data/16s/Lox_mapping_file.csv
  - data/agora2/agora201_refseq216_genus_1.qza
  - /home/noahhutc/micom_data/agora/eu_average_diet/vmh_eu_average_agora.qza
  - analysis_2_micom/results/selected_tradeoff.json

Output:
  - analysis_2_micom/results/simulation_results.csv
  - analysis_2_micom/results/growth_rates.csv
  - analysis_2_micom/results/simulation_log.txt
"""

import pandas as pd
import numpy as np
from pathlib import Path
import zipfile
import json
import os
import warnings
from datetime import datetime
warnings.filterwarnings("ignore")

os.environ["MICOM_SOLVER"] = "gurobi"

# =============================================================================
# CONFIGURATION
# =============================================================================
PROJECT_DIR  = Path(__file__).resolve().parent
DATA_DIR     = PROJECT_DIR / "data"
RESULTS_DIR  = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

GENUS_TABLE_FILE = DATA_DIR / "16s" / "genus_abundance_micom.csv"
METADATA_FILE    = DATA_DIR / "16s" / "Lox_mapping_file.csv"
AGORA2_QZA       = DATA_DIR / "agora2" / "agora201_refseq216_genus_1.qza"
EU_DIET_QZA      = Path(__file__).resolve().parent / "data" / "agora2" / "vmh_eu_average_agora.qza"
TRADEOFF_FILE    = RESULTS_DIR / "selected_tradeoff.json"

# Model output dirs
NATIVE_MODEL_DIR  = RESULTS_DIR / "models_native"
CHASSIS_MODEL_DIR = RESULTS_DIR / "models_chassis"

# Checkpoint dir
CHECKPOINT_DIR  = RESULTS_DIR / "checkpoints"
CHECKPOINT_FILE = CHECKPOINT_DIR / "checkpoint.json"

# B. subtilis parameters
BSUB_GENUS        = "Bacillus"
BSUB_ABUNDANCE    = 0.03    # 3% (confirmed from fecal CFU data)
MIN_ABUNDANCE     = 0.001   # 0.1%

# LOX lactate uptake flux (negative = uptake in MICOM convention)
LOX_LACTATE_FLUX  = -12.0   # mmol/gDW/h

# Target metabolites (BiGG IDs used in AGORA2/MICOM exchange reactions)
TARGET_METABOLITES = {
    "lac_L":  "L-Lactate",
    "lac_D":  "D-Lactate",
    "pyr":    "Pyruvate",
    "but":    "Butyrate",
    "ac":     "Acetate",
    "ppa":    "Propionate",
    "succ":   "Succinate",
    "for":    "Formate",
}


# =============================================================================
# CHECKPOINT HELPERS
# =============================================================================

def load_checkpoint():
    """Load checkpoint state, or return empty dict if none exists."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {}


def save_checkpoint(cp):
    """Persist checkpoint state to disk."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(cp, f, indent=2)
    print(f"    [checkpoint saved: {CHECKPOINT_FILE}]")


# =============================================================================
# DATA HELPERS
# =============================================================================

def load_medium_from_qza(qza_path):
    with zipfile.ZipFile(qza_path) as z:
        csv_files = [f for f in z.namelist() if f.endswith("medium.csv")]
        if not csv_files:
            csv_files = [f for f in z.namelist() if f.endswith(".csv")]
        with z.open(csv_files[0]) as f:
            df = pd.read_csv(f)
    if "reaction" not in df.columns:
        df = df.rename(columns={df.columns[0]: "reaction", df.columns[1]: "flux"})
    return df[["reaction", "flux"]].copy()


def make_taxonomy_df(genus_table, sample_ids, add_bacillus=False):
    """Build micom taxonomy DataFrame for one or more samples.

    Columns: sample_id, id, genus, abundance
    If add_bacillus=True, inserts Bacillus at BSUB_ABUNDANCE and rescales.
    """
    rows = []
    for sid in sample_ids:
        if sid not in genus_table.index:
            continue
        abund = genus_table.loc[sid].copy()
        abund = abund / abund.sum()
        abund = abund[abund >= MIN_ABUNDANCE]

        if add_bacillus:
            abund = abund * (1 - BSUB_ABUNDANCE)
            abund[BSUB_GENUS] = BSUB_ABUNDANCE
            abund = abund / abund.sum()

        for genus, a in abund.items():
            rows.append({
                "sample_id": sid,
                "id":        genus,
                "genus":     genus,
                "abundance": float(a),
            })
    return pd.DataFrame(rows)


def extract_fluxes(grow_results):
    """Extract per-sample metabolite net fluxes from micom grow() output."""
    if grow_results is None or grow_results.empty:
        return pd.DataFrame()

    records = []
    for sid, grp in grow_results.groupby("sample_id"):
        row = {"sample_id": sid}
        for bigg_id in TARGET_METABOLITES:
            mask = grp["metabolite"].str.contains(bigg_id, na=False, regex=False)
            flux_vals = grp.loc[mask, "flux"]
            row[f"net_{bigg_id}"] = float(flux_vals.sum()) if len(flux_vals) > 0 else np.nan
        records.append(row)
    return pd.DataFrame(records)


def run_lox_simulation(genus_table, sample_id, medium_df, tradeoff):
    """Run LOX simulation for a single sample using Community() directly."""
    from micom import Community

    abund = genus_table.loc[sample_id].copy()
    abund = abund / abund.sum()
    abund = abund[abund >= MIN_ABUNDANCE]
    abund = abund * (1 - BSUB_ABUNDANCE)
    abund[BSUB_GENUS] = BSUB_ABUNDANCE
    abund = abund / abund.sum()

    taxonomy_df = pd.DataFrame({
        "sample_id": sample_id,
        "id":        abund.index,
        "genus":     abund.index,
        "abundance": abund.values,
    })

    medium = dict(zip(medium_df["reaction"], medium_df["flux"]))

    try:
        com = Community(taxonomy_df, model_db=str(AGORA2_QZA),
                        solver="gurobi", progress=False)
        com.medium = medium

        lox_applied = False
        for rxn in com.reactions:
            if ("lac_L" in rxn.id or "lac__L" in rxn.id) and \
               BSUB_GENUS.lower() in rxn.id.lower():
                rxn.upper_bound = LOX_LACTATE_FLUX
                lox_applied = True
                break

        if not lox_applied:
            print(f"    [WARN] LOX reaction not found for {sample_id}")

        sol = com.cooperative_tradeoff(fraction=tradeoff, min_growth=0.0, fluxes=True)
        if sol.status != "optimal":
            return None, None

        # Extract exchange fluxes from sol.fluxes (mirrors grow.py logic)
        fluxes = {}
        if sol.fluxes is not None:
            exs = list({r.global_id for r in com.internal_exchanges + com.exchanges})
            available_exs = [e for e in exs if e in sol.fluxes.columns]
            ex_df = sol.fluxes[available_exs]
            for bigg_id in TARGET_METABOLITES:
                matching = [c for c in available_exs if bigg_id in c]
                fluxes[f"net_{bigg_id}"] = float(ex_df[matching].sum().sum()) if matching else np.nan

        growth = {}
        if sol.members is not None:
            for taxon in sol.members.index:
                if taxon != "medium":
                    growth[taxon] = float(sol.members.loc[taxon, "growth_rate"])

        return fluxes, growth

    except Exception as e:
        print(f"    [ERROR] {sample_id}: {e}")
        return None, None


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("ANALYSIS 2.3: Build Community Models & Run Simulations")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    from micom.workflows import build, grow

    cp = load_checkpoint()
    if cp:
        print(f"\n[RESUME] Checkpoint found. Completed phases: "
              f"{[k for k, v in cp.items() if v and k != 'lox_done_samples']}")
        lox_done = set(cp.get("lox_done_samples", []))
        if lox_done:
            print(f"  LOX samples already done: {len(lox_done)}")
    else:
        print("\n[NEW RUN] No checkpoint found — starting from scratch.")
        lox_done = set()

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    print("\n[1] Loading data...")
    genus_table = pd.read_csv(GENUS_TABLE_FILE, index_col=0)
    metadata    = pd.read_csv(METADATA_FILE)
    medium_df   = load_medium_from_qza(EU_DIET_QZA)

    genus_table = genus_table.div(genus_table.sum(axis=1), axis=0)

    metadata = metadata[~metadata["trt"].str.lower().str.startswith("loxmut")]
    valid_samples = [s for s in metadata["sample_id"].values
                     if s in genus_table.index]
    metadata = metadata[metadata["sample_id"].isin(valid_samples)].reset_index(drop=True)
    print(f"  {len(valid_samples)} samples with 16S + metadata (Loxmut excluded)")

    with open(TRADEOFF_FILE) as f:
        tradeoff = json.load(f)["selected_tradeoff"]
    print(f"  Tradeoff: {tradeoff}")
    print(f"  Diet: EU average ({len(medium_df)} reactions)")

    pbs_samples     = metadata.loc[metadata["trt"].str.upper() == "PBS",  "sample_id"].tolist()
    gfp_samples     = metadata.loc[metadata["trt"].str.upper() == "GFP",  "sample_id"].tolist()
    lox_samples     = metadata.loc[metadata["trt"].str.upper() == "LOX",  "sample_id"].tolist()
    all_samples     = valid_samples
    chassis_samples = gfp_samples + lox_samples

    print(f"  PBS: {len(pbs_samples)}  GFP: {len(gfp_samples)}  LOX: {len(lox_samples)}")

    # ------------------------------------------------------------------
    # Phase A: Native build
    # ------------------------------------------------------------------
    NATIVE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    native_manifest_path = CHECKPOINT_DIR / "native_manifest.csv"

    if cp.get("native_build_done") and native_manifest_path.exists():
        print(f"\n[2a] Native build: SKIPPED (checkpoint) — loading manifest...")
        native_manifest = pd.read_csv(native_manifest_path)
        print(f"  Loaded manifest: {len(native_manifest)} models")
    else:
        print(f"\n[2a] Native build ({len(all_samples)} samples)...")
        native_tax = make_taxonomy_df(genus_table, all_samples, add_bacillus=False)
        native_manifest = build(
            taxonomy   = native_tax,
            model_db   = str(AGORA2_QZA),
            out_folder = str(NATIVE_MODEL_DIR),
            cutoff     = MIN_ABUNDANCE,
            threads    = 1,
            solver     = "gurobi",
        )
        native_manifest.to_csv(native_manifest_path, index=False)
        cp["native_build_done"] = True
        save_checkpoint(cp)
        print(f"  Built {len(native_manifest)} native community models")

    # ------------------------------------------------------------------
    # Phase B: Native grow
    # ------------------------------------------------------------------
    native_exchanges_path    = CHECKPOINT_DIR / "native_exchanges.csv"
    native_growth_rates_path = CHECKPOINT_DIR / "native_growth_rates.csv"

    if (cp.get("native_grow_done")
            and native_exchanges_path.exists()
            and native_growth_rates_path.exists()):
        print(f"\n[2b] Native grow: SKIPPED (checkpoint) — loading results...")
        native_exchanges    = pd.read_csv(native_exchanges_path)
        native_growth_rates = pd.read_csv(native_growth_rates_path)
        print(f"  Loaded: {len(native_exchanges)} exchange rows, "
              f"{len(native_growth_rates)} growth-rate rows")
    else:
        print(f"\n[2b] Native grow ({len(all_samples)} samples)...")
        native_result = grow(
            manifest     = native_manifest,
            model_folder = str(NATIVE_MODEL_DIR),
            medium       = medium_df,
            tradeoff     = tradeoff,
            threads      = 1,
        )
        native_exchanges    = native_result.exchanges
        native_growth_rates = native_result.growth_rates
        native_exchanges.to_csv(native_exchanges_path, index=False)
        native_growth_rates.to_csv(native_growth_rates_path, index=False)
        cp["native_grow_done"] = True
        save_checkpoint(cp)
        print(f"  Native grow complete ({len(native_exchanges)} exchange rows)")

    # ------------------------------------------------------------------
    # Phase C: Chassis build
    # ------------------------------------------------------------------
    CHASSIS_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    chassis_manifest_path = CHECKPOINT_DIR / "chassis_manifest.csv"

    if cp.get("chassis_build_done") and chassis_manifest_path.exists():
        print(f"\n[3a] Chassis build: SKIPPED (checkpoint) — loading manifest...")
        chassis_manifest = pd.read_csv(chassis_manifest_path)
        print(f"  Loaded manifest: {len(chassis_manifest)} models")
    else:
        print(f"\n[3a] Chassis build ({len(chassis_samples)} samples, "
              f"Bacillus at {BSUB_ABUNDANCE*100:.0f}%)...")
        chassis_tax = make_taxonomy_df(genus_table, chassis_samples, add_bacillus=True)
        chassis_manifest = build(
            taxonomy   = chassis_tax,
            model_db   = str(AGORA2_QZA),
            out_folder = str(CHASSIS_MODEL_DIR),
            cutoff     = MIN_ABUNDANCE,
            threads    = 1,
            solver     = "gurobi",
        )
        chassis_manifest.to_csv(chassis_manifest_path, index=False)
        cp["chassis_build_done"] = True
        save_checkpoint(cp)
        print(f"  Built {len(chassis_manifest)} chassis community models")

    # ------------------------------------------------------------------
    # Phase D: Chassis grow
    # ------------------------------------------------------------------
    chassis_exchanges_path    = CHECKPOINT_DIR / "chassis_exchanges.csv"
    chassis_growth_rates_path = CHECKPOINT_DIR / "chassis_growth_rates.csv"

    if (cp.get("chassis_grow_done")
            and chassis_exchanges_path.exists()
            and chassis_growth_rates_path.exists()):
        print(f"\n[3b] Chassis grow: SKIPPED (checkpoint) — loading results...")
        chassis_exchanges    = pd.read_csv(chassis_exchanges_path)
        chassis_growth_rates = pd.read_csv(chassis_growth_rates_path)
        print(f"  Loaded: {len(chassis_exchanges)} exchange rows, "
              f"{len(chassis_growth_rates)} growth-rate rows")
    else:
        print(f"\n[3b] Chassis grow ({len(chassis_samples)} samples)...")
        chassis_result = grow(
            manifest     = chassis_manifest,
            model_folder = str(CHASSIS_MODEL_DIR),
            medium       = medium_df,
            tradeoff     = tradeoff,
            threads      = 1,
        )
        chassis_exchanges    = chassis_result.exchanges
        chassis_growth_rates = chassis_result.growth_rates
        chassis_exchanges.to_csv(chassis_exchanges_path, index=False)
        chassis_growth_rates.to_csv(chassis_growth_rates_path, index=False)
        cp["chassis_grow_done"] = True
        save_checkpoint(cp)
        print(f"  Chassis grow complete ({len(chassis_exchanges)} exchange rows)")

    # ------------------------------------------------------------------
    # Phase E: LOX simulations (per-sample, with per-sample checkpointing)
    # ------------------------------------------------------------------
    lox_partial_path        = CHECKPOINT_DIR / "lox_partial.csv"
    lox_growth_partial_path = CHECKPOINT_DIR / "lox_growth_partial.csv"

    # Load any previously completed LOX samples
    if lox_partial_path.exists():
        existing_lox = pd.read_csv(lox_partial_path)
        lox_flux_records = existing_lox.to_dict("records")
        lox_done = set(existing_lox["sample_id"].tolist())
    else:
        lox_flux_records = []
        lox_done = set()

    if lox_growth_partial_path.exists():
        lox_growth_records = pd.read_csv(lox_growth_partial_path).to_dict("records")
    else:
        lox_growth_records = []

    remaining_lox = [s for s in lox_samples if s not in lox_done]
    print(f"\n[4] LOX simulations: {len(lox_done)} done, "
          f"{len(remaining_lox)} remaining (total {len(lox_samples)})...")
    print(f"    Forced L-lactate uptake = {LOX_LACTATE_FLUX} mmol/gDW/h")

    for i, sid in enumerate(lox_samples):
        if sid in lox_done:
            print(f"  [{i+1}/{len(lox_samples)}] {sid}... [SKIPPED — already done]")
            continue

        print(f"  [{i+1}/{len(lox_samples)}] {sid}...", end=" ", flush=True)
        fluxes, growth = run_lox_simulation(genus_table, sid, medium_df, tradeoff)

        if fluxes is not None:
            fluxes["sample_id"] = sid
            lox_flux_records.append(fluxes)
            for taxon, gr in (growth or {}).items():
                lox_growth_records.append({
                    "sample_id": sid, "sim_type": "with_lox",
                    "taxon": taxon, "growth_rate": gr,
                })
            lox_done.add(sid)
            # Save partial results and update checkpoint after every sample
            pd.DataFrame(lox_flux_records).to_csv(lox_partial_path, index=False)
            pd.DataFrame(lox_growth_records).to_csv(lox_growth_partial_path, index=False)
            cp["lox_done_samples"] = list(lox_done)
            save_checkpoint(cp)
            print("OK")
        else:
            print("FAILED")

    # ------------------------------------------------------------------
    # Compile and save final results
    # ------------------------------------------------------------------
    print(f"\n[5] Compiling results...")

    native_fluxes  = extract_fluxes(native_exchanges)
    chassis_fluxes = extract_fluxes(chassis_exchanges)
    lox_fluxes     = pd.DataFrame(lox_flux_records) if lox_flux_records else pd.DataFrame()

    def add_meta(df, sim_type):
        if df.empty:
            return df
        df = df.merge(
            metadata[["sample_id","trt","tp","subject_id","cumulative_dose_pro",
                       "cumulative_dose_lox"]].rename(
                columns={"trt":"treatment","tp":"timepoint"}),
            on="sample_id", how="left"
        )
        df["sim_type"] = sim_type
        return df

    native_fluxes  = add_meta(native_fluxes,  "native")
    chassis_fluxes = add_meta(chassis_fluxes, "chassis_only")
    lox_fluxes     = add_meta(lox_fluxes,     "with_lox")

    all_fluxes = pd.concat([native_fluxes, chassis_fluxes, lox_fluxes],
                            ignore_index=True)
    all_fluxes.to_csv(RESULTS_DIR / "simulation_results.csv", index=False)
    print(f"  simulation_results.csv: {len(all_fluxes)} rows")

    def grow_to_records(grow_df, sim_type):
        if grow_df is None or grow_df.empty:
            return []
        records = []
        for _, row in grow_df.iterrows():
            if row.get("taxon") == "medium":
                continue
            records.append({
                "sample_id":   row.get("sample_id"),
                "sim_type":    sim_type,
                "taxon":       row.get("taxon"),
                "growth_rate": row.get("growth_rate"),
            })
        return records

    all_growth_records = (
        grow_to_records(native_growth_rates,  "native") +
        grow_to_records(chassis_growth_rates, "chassis_only") +
        lox_growth_records
    )
    growth_df = pd.DataFrame(all_growth_records)
    if not growth_df.empty:
        growth_df = growth_df.merge(
            metadata[["sample_id","trt","tp","subject_id"]].rename(
                columns={"trt":"treatment","tp":"timepoint"}),
            on="sample_id", how="left"
        )
        growth_df.to_csv(RESULTS_DIR / "growth_rates.csv", index=False)
        print(f"  growth_rates.csv: {len(growth_df)} rows")

    log = [
        f"Simulation run: {datetime.now()}",
        f"Tradeoff: {tradeoff}",
        f"Diet: EU average",
        f"B. subtilis abundance: {BSUB_ABUNDANCE*100:.0f}%",
        f"LOX flux constraint: {LOX_LACTATE_FLUX} mmol/gDW/h",
        "",
        f"Native:       {len(native_fluxes)} samples",
        f"Chassis only: {len(chassis_fluxes)} samples",
        f"With LOX:     {len(lox_flux_records)} samples",
        "",
        "Flux summary (native, mean net flux mmol/gDW/h):",
    ]
    if not native_fluxes.empty:
        for col in [c for c in native_fluxes.columns if c.startswith("net_")]:
            vals = native_fluxes[col].dropna()
            if len(vals):
                log.append(f"  {col}: {vals.mean():.4f} ± {vals.std():.4f}")
    (RESULTS_DIR / "simulation_log.txt").write_text("\n".join(log))

    print(f"\n[DONE] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  *** CHECKPOINT: Review simulation_results.csv before Step 4 ***")


if __name__ == "__main__":
    main()
