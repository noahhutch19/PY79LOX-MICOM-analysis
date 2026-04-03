#!/usr/bin/env python3
"""
Analysis 2, Step 5: Comparative Analysis of MICOM Flux Predictions
====================================================================
Between-group comparisons using linear mixed-effects models (matching
manuscript statistical framework) and temporal analysis.

Analyses:
  1. Between-group: PBS vs GFP vs LOX at each timepoint (LME)
  2. Within-group temporal: LOX group flux trajectory over time
  3. Per-taxon butyrate contribution: which taxa produce butyrate?
  4. Net lactate balance: community lactate with vs without LOX

Input:
  - analysis_2_micom/results/simulation_results.csv
  - analysis_2_micom/results/growth_rates.csv
  - Sample metadata

Output:
  - analysis_2_micom/results/lme_flux_results.csv
  - analysis_2_micom/results/temporal_flux_summary.csv
  - analysis_2_micom/results/butyrate_taxa_contributions.csv
  - analysis_2_micom/results/comparative_summary.txt
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

try:
    import statsmodels.formula.api as smf
    from statsmodels.stats.multitest import multipletests
except ImportError:
    print("[ERROR] statsmodels not installed.")
    raise

# =============================================================================
# CONFIGURATION
# =============================================================================
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
METADATA_FILE = DATA_DIR / "16s" / "Lox_mapping_file.csv"

SIMULATION_FILE = RESULTS_DIR / "simulation_results.csv"
GROWTH_FILE = RESULTS_DIR / "growth_rates.csv"

TIMEPOINT_NUMERIC = {"Baseline": 0, "0h": 0, "Early": 1, "24h": 1,
                      "Mid": 2, "72h": 2, "Late": 3, "D7": 3}

# Target metabolites (column names in simulation_results.csv)
TARGET_FLUXES = [
    "net_lac_L", "net_lac_D", "net_pyr",
    "net_but", "net_ac", "net_ppa",
    "net_succ", "net_for",
]


def compute_cohens_d(g1, g2):
    """Cohen's d between two groups."""
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return np.nan
    pooled_std = np.sqrt(((n1-1)*g1.var() + (n2-1)*g2.var()) / (n1+n2-2))
    if pooled_std == 0:
        return np.nan
    return (g1.mean() - g2.mean()) / pooled_std


def run_flux_lme(sim_df, metadata, flux_col):
    """Run LME model for a single metabolite flux.

    Model 1: flux ~ lox_present + tp_days + (1 | subject_id)  [all groups]
    Model 2: flux ~ cumulative_dose_pro + cumulative_dose_lox + tp_days + (1 | subject_id)  [all groups]
      - dose_pro: effect of probiotic chassis (identified from GFP vs PBS)
      - dose_lox: LOX-specific effect above chassis (identified from LOX vs GFP)
      - tp_days: coded as 0/1/3/7 for better separation from dose
    """
    TIMEPOINT_DAYS = {"0h": 0, "24h": 1, "72h": 3, "D7": 7}

    # Use only "native" simulations for between-group comparison
    df = sim_df[sim_df["sim_type"] == "native"].merge(
        metadata, on="sample_id", suffixes=("", "_meta"))

    if flux_col not in df.columns or df[flux_col].isna().all():
        return None

    df["lox_present"] = (df["treatment"].str.upper() == "LOX").astype(int)
    df["tp_days"] = df["timepoint"].map(TIMEPOINT_DAYS)
    df = df.dropna(subset=[flux_col, "tp_days", "subject_id"])

    if len(df) < 6:
        return None

    result = {"metabolite": flux_col}

    # Model 1: group indicator
    model = smf.mixedlm(
        f"{flux_col} ~ lox_present + tp_days",
        data=df, groups=df["subject_id"])
    fit = None
    for method in ("lbfgs", "powell", "nm"):
        try:
            fit = model.fit(reml=True, method=method)
            result["optimizer"] = method
            break
        except Exception:
            continue
    if fit is not None:
        result["lox_coef"] = fit.params.get("lox_present", np.nan)
        result["lox_pval"] = fit.pvalues.get("lox_present", np.nan)
        result["tp_coef"] = fit.params.get("tp_days", np.nan)
        result["tp_pval"] = fit.pvalues.get("tp_days", np.nan)
        result["converged"] = True
    else:
        result["lox_coef"] = np.nan
        result["lox_pval"] = np.nan
        result["converged"] = False

    # Cohen's d
    lox_vals = df[df["lox_present"] == 1][flux_col].dropna()
    ctrl_vals = df[df["lox_present"] == 0][flux_col].dropna()
    result["cohens_d"] = compute_cohens_d(lox_vals, ctrl_vals)

    # Model 2: dose decomposition (all groups, active dosing window only — exclude D7 washout)
    if "cumulative_dose_lox" in df.columns and "cumulative_dose_pro" in df.columns:
        df_active = df[df["timepoint"] != "D7"]
        model_d = smf.mixedlm(
            f"{flux_col} ~ cumulative_dose_pro + cumulative_dose_lox + tp_days",
            data=df_active, groups=df_active["subject_id"])
        fit_d = None
        for method in ("lbfgs", "powell", "nm"):
            try:
                fit_d = model_d.fit(reml=True, method=method)
                break
            except Exception:
                continue
        if fit_d is not None:
            result["dose_pro_coef"] = fit_d.params.get("cumulative_dose_pro", np.nan)
            result["dose_pro_pval"] = fit_d.pvalues.get("cumulative_dose_pro", np.nan)
            result["dose_lox_coef"] = fit_d.params.get("cumulative_dose_lox", np.nan)
            result["dose_lox_pval"] = fit_d.pvalues.get("cumulative_dose_lox", np.nan)
        else:
            result["dose_pro_coef"] = np.nan
            result["dose_pro_pval"] = np.nan
            result["dose_lox_coef"] = np.nan
            result["dose_lox_pval"] = np.nan

    # Model 3: biological trajectory — native at 0h, with_lox at 24h+72h (LOX group only)
    # Mirrors actual biology: pre-treatment baseline → active LOX dosing window
    native_lox = sim_df[
        (sim_df["treatment"].str.upper() == "LOX") & (sim_df["sim_type"] == "native")
    ].merge(metadata, on="sample_id", suffixes=("", "_meta"))
    withlox_lox = sim_df[
        (sim_df["treatment"].str.upper() == "LOX") & (sim_df["sim_type"] == "with_lox")
    ].merge(metadata, on="sample_id", suffixes=("", "_meta"))

    if len(native_lox) > 0 and len(withlox_lox) > 0 and flux_col in native_lox.columns:
        bl = native_lox[native_lox["timepoint"] == "0h"][["subject_id", "timepoint", flux_col]].copy()
        active = withlox_lox[withlox_lox["timepoint"].isin(["24h", "72h"])][
            ["subject_id", "timepoint", flux_col]].copy()
        traj = pd.concat([bl, active], ignore_index=True)
        traj["tp_days"] = traj["timepoint"].map(TIMEPOINT_DAYS)
        traj = traj.dropna(subset=[flux_col, "tp_days", "subject_id"])

        # Model 3a: trajectory (tp_days as continuous predictor)
        if len(traj) >= 6 and traj["subject_id"].nunique() >= 3:
            m3 = smf.mixedlm(f"{flux_col} ~ tp_days", data=traj, groups=traj["subject_id"])
            fit3 = None
            for method in ("lbfgs", "powell", "nm"):
                try:
                    fit3 = m3.fit(reml=True, method=method)
                    break
                except Exception:
                    continue
            if fit3 is not None:
                result["traj_tp_coef"] = fit3.params.get("tp_days", np.nan)
                result["traj_tp_pval"] = fit3.pvalues.get("tp_days", np.nan)

        # Model 3b: direct paired comparison native vs with_lox at 24h+72h
        paired = native_lox[native_lox["timepoint"].isin(["24h", "72h"])][
            ["sample_id", "subject_id", "timepoint", flux_col]].copy()
        paired = paired.rename(columns={flux_col: f"{flux_col}_native"})
        withlox_active = withlox_lox[withlox_lox["timepoint"].isin(["24h", "72h"])][
            ["sample_id", flux_col]].copy()
        withlox_active = withlox_active.rename(columns={flux_col: f"{flux_col}_withlox"})
        paired = paired.merge(withlox_active, on="sample_id")
        if len(paired) >= 4:
            from scipy import stats as scipy_stats
            t, p = scipy_stats.ttest_rel(
                paired[f"{flux_col}_withlox"], paired[f"{flux_col}_native"])
            result["paired_lox_coef"] = (paired[f"{flux_col}_withlox"] -
                                          paired[f"{flux_col}_native"]).mean()
            result["paired_lox_pval"] = p
            result["mean_flux_withlox"] = paired[f"{flux_col}_withlox"].mean()
            result["mean_flux_native_active"] = paired[f"{flux_col}_native"].mean()

    # Model 4: with_lox vs chassis_only at 24h+72h (LOX group only)
    # Isolates the LOX enzymatic effect from the probiotic chassis effect
    chassis_lox = sim_df[
        (sim_df["treatment"].str.upper() == "LOX") & (sim_df["sim_type"] == "chassis_only")
    ].merge(metadata, on="sample_id", suffixes=("", "_meta"))
    if len(chassis_lox) > 0 and len(withlox_lox) > 0 and flux_col in chassis_lox.columns:
        chassis_active = chassis_lox[chassis_lox["timepoint"].isin(["24h", "72h"])][
            ["sample_id", flux_col]].copy()
        chassis_active = chassis_active.rename(columns={flux_col: f"{flux_col}_chassis"})
        withlox_m4 = withlox_lox[withlox_lox["timepoint"].isin(["24h", "72h"])][
            ["sample_id", flux_col]].copy()
        withlox_m4 = withlox_m4.rename(columns={flux_col: f"{flux_col}_withlox"})
        paired_m4 = chassis_active.merge(withlox_m4, on="sample_id")
        if len(paired_m4) >= 4:
            from scipy import stats as scipy_stats
            t4, p4 = scipy_stats.ttest_rel(
                paired_m4[f"{flux_col}_withlox"], paired_m4[f"{flux_col}_chassis"])
            result["lox_vs_chassis_coef"] = (
                paired_m4[f"{flux_col}_withlox"] - paired_m4[f"{flux_col}_chassis"]).mean()
            result["lox_vs_chassis_pval"] = p4

    return result


def temporal_analysis(sim_df, metadata):
    """Analyze flux trajectories over time within each treatment group."""
    df = sim_df[sim_df["sim_type"] == "native"].merge(
        metadata, on="sample_id", suffixes=("", "_meta"))
    df["tp_num"] = df["timepoint"].map(TIMEPOINT_NUMERIC)
    df["treatment_upper"] = df["treatment"].str.upper()

    results = []
    for treatment in ["PBS", "GFP", "LOX"]:
        for tp_num in sorted(df["tp_num"].unique()):
            subset = df[(df["treatment_upper"] == treatment) & (df["tp_num"] == tp_num)]
            if len(subset) == 0:
                continue
            row = {
                "treatment": treatment,
                "timepoint_num": tp_num,
                "n_samples": len(subset),
            }
            for flux_col in TARGET_FLUXES:
                if flux_col in subset.columns:
                    vals = subset[flux_col].dropna()
                    row[f"{flux_col}_mean"] = vals.mean() if len(vals) > 0 else np.nan
                    row[f"{flux_col}_sem"] = vals.sem() if len(vals) > 1 else np.nan
            results.append(row)

    return pd.DataFrame(results)


def butyrate_taxon_analysis(sim_df, growth_df):
    """Identify per-taxon contributions to butyrate production."""
    # Look for per-taxon butyrate flux columns
    but_cols = [c for c in sim_df.columns
                if c.startswith("flux_butyrate_") and c != "flux_butyrate"]

    if not but_cols:
        print("  [NOTE] Per-taxon butyrate fluxes not available in results.")
        print("  This may require re-running simulations with per-taxon extraction.")
        return pd.DataFrame()

    results = []
    for sim_type in ["native", "with_lox"]:
        subset = sim_df[sim_df["sim_type"] == sim_type]
        for col in but_cols:
            taxon = col.replace("flux_butyrate_", "")
            vals = subset[col].dropna()
            if len(vals) > 0:
                results.append({
                    "taxon": taxon,
                    "sim_type": sim_type,
                    "mean_butyrate_flux": vals.mean(),
                    "std_butyrate_flux": vals.std(),
                    "n_samples": len(vals),
                })

    return pd.DataFrame(results)


def main():
    print("=" * 70)
    print("ANALYSIS 2.5: Comparative Analysis of MICOM Predictions")
    print("=" * 70)

    # Check files
    if not SIMULATION_FILE.exists():
        print(f"\n[ERROR] Simulation results not found: {SIMULATION_FILE}")
        print("Run 03_build_and_simulate.py first.")
        return

    # Load data
    print("\n[1] Loading data...")
    sim_df = pd.read_csv(SIMULATION_FILE)
    metadata = pd.read_csv(METADATA_FILE) if METADATA_FILE.exists() else None
    print(f"  {len(sim_df)} simulation results loaded")

    # Identify available flux columns
    flux_cols = [c for c in sim_df.columns if c.startswith("flux_")]
    community_flux_cols = [c for c in flux_cols
                           if not any(c.endswith(f"_{t}") for t in
                                      sim_df.get("treatment", pd.Series()).unique())]
    print(f"  {len(flux_cols)} flux columns found")

    # Between-group LME analysis
    if metadata is not None:
        print("\n[2] Running LME models (between-group)...")
        lme_results = []
        for fc in TARGET_FLUXES:
            if fc in sim_df.columns:
                r = run_flux_lme(sim_df, metadata, fc)
                if r:
                    lme_results.append(r)
                    status = "OK" if r.get("converged", False) else "FAIL"
                    print(f"  {fc}: {status}, "
                          f"LOX coef={r.get('lox_coef', np.nan):.4f}, "
                          f"p={r.get('lox_pval', np.nan):.4f}")

        if lme_results:
            lme_df = pd.DataFrame(lme_results)
            # FDR correction
            pvals = lme_df["lox_pval"].dropna()
            if len(pvals) > 1:
                _, fdr, _, _ = multipletests(pvals, method="fdr_bh")
                lme_df.loc[pvals.index, "lox_fdr"] = fdr
            lme_df.to_csv(RESULTS_DIR / "lme_flux_results.csv", index=False)
            print(f"\n  Saved: lme_flux_results.csv")
    else:
        print("\n[2] Skipping LME (no metadata)")

    # Temporal analysis
    if metadata is not None:
        print("\n[3] Temporal flux analysis...")
        temporal_df = temporal_analysis(sim_df, metadata)
        temporal_df.to_csv(RESULTS_DIR / "temporal_flux_summary.csv",
                           index=False)
        print(f"  Saved: temporal_flux_summary.csv ({len(temporal_df)} rows)")

    # Butyrate per-taxon
    print("\n[4] Butyrate taxon contribution analysis...")
    growth_df = pd.read_csv(GROWTH_FILE) if GROWTH_FILE.exists() else None
    but_df = butyrate_taxon_analysis(sim_df, growth_df)
    if len(but_df) > 0:
        but_df.to_csv(RESULTS_DIR / "butyrate_taxa_contributions.csv",
                       index=False)
        print(f"  Saved: butyrate_taxa_contributions.csv")

    # Summary report
    print("\n[5] Generating summary report...")
    report = [
        "=" * 70,
        "MICOM Flux Prediction — Comparative Analysis Summary",
        "=" * 70,
        "",
    ]

    # LOX effect summary (with_lox vs native for LOX samples)
    lox_native = sim_df[
        (sim_df["treatment"].str.upper() == "LOX") & (sim_df["sim_type"] == "native")]
    lox_modeled = sim_df[
        (sim_df["treatment"].str.upper() == "LOX") & (sim_df["sim_type"] == "with_lox")]

    if len(lox_native) > 0 and len(lox_modeled) > 0:
        report.append("LOX Modeling Effect (with_lox vs native community):")
        for fc in TARGET_FLUXES:
            if fc in lox_native.columns and fc in lox_modeled.columns:
                native_mean = lox_native[fc].mean()
                lox_mean = lox_modeled[fc].mean()
                if native_mean != 0:
                    pct = (lox_mean - native_mean) / abs(native_mean) * 100
                    report.append(f"  {fc}: native={native_mean:.4f}, "
                                  f"LOX={lox_mean:.4f}, change={pct:+.1f}%")
        report.append("")

    report_file = RESULTS_DIR / "comparative_summary.txt"
    with open(report_file, "w") as f:
        f.write("\n".join(report))
    print(f"  Saved: {report_file}")

    print("\n[DONE] Comparative analysis complete.")
    print("  Proceed to 05_visualize.py for publication-ready figures.")


if __name__ == "__main__":
    main()
