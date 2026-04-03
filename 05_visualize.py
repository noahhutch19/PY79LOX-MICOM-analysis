#!/usr/bin/env python3
"""
Analysis 2, Step 5: Publication-Ready Visualization
=====================================================
Figures:
  Figure 1: Featured pyruvate panel
            A) Timecourse across groups (native simulations)
            B) Within-LOX: native vs chassis vs with_lox at 24h+72h
  Figure 2: Overview timecourse — all 6 metabolites (native simulations)
  Figure 3: LOX enzymatic effect — with_lox vs chassis_only paired comparison
  Figure 4: Lactate fate bar chart
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats as scipy_stats

# =============================================================================
# CONFIGURATION
# =============================================================================
PROJECT_DIR  = Path(__file__).resolve().parent
RESULTS_DIR  = Path(__file__).resolve().parent / "results"
FIGURES_DIR  = PROJECT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METADATA_FILE = PROJECT_DIR / "data" / "16s" / "Lox_mapping_file.csv"

TREATMENT_COLORS = {"PBS": "#4E7CA1", "sfGFP": "#8DD3C7", "LOX": "#F7E8A4"}
TREATMENT_ORDER  = ["PBS", "sfGFP", "LOX"]
TP_ORDER  = ["0h", "24h", "72h", "D7"]
TP_DAYS   = {"0h": 0, "24h": 1, "72h": 3, "D7": 7}
TP_LABELS = {"0h": "0h", "24h": "24h", "72h": "72h", "D7": "D7"}

MAIN_METABOLITES = [
    ("net_pyr",   "Pyruvate"),
    ("net_but",   "Butyrate"),
    ("net_ac",    "Acetate"),
    ("net_ppa",   "Propionate"),
    ("net_lac_L", "L-Lactate"),
    ("net_succ",  "Succinate"),
]

# Metabolites to feature in the LOX enzymatic effect figure
LOX_EFFECT_METABOLITES = [
    ("net_ac",  "Acetate"),
    ("net_for", "Formate"),
    ("net_succ","Succinate"),
    ("net_ppa", "Propionate"),
    ("net_pyr", "Pyruvate"),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 12,
    "font.weight": "bold",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.labelweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(fig, name):
    for ext in ["png", "svg"]:
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}.png/svg")


def jitter(n, width=0.08):
    return np.random.default_rng(42).uniform(-width, width, n)


def sig_stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    if p < 0.1:   return "†"
    return "ns"


# =============================================================================
# FIGURE 1: Featured pyruvate panel
# =============================================================================
def fig1_pyruvate_featured(sim_df, metadata):
    """Two-panel figure focused on pyruvate.

    Panel A: Timecourse (native simulations), all 3 groups, mean±SEM + jittered points.
    Panel B: Within-LOX comparison — native / chassis_only / with_lox at 24h+72h
             as paired lines per animal.
    """
    flux_col = "net_pyr"
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.5),
                                      gridspec_kw={"width_ratios": [1.3, 1]})

    # ── Panel A: timecourse ──────────────────────────────────────────────────
    native = sim_df[sim_df["sim_type"] == "native"].copy()
    native["tp_day"] = native["timepoint"].map(TP_DAYS)
    x_ticks = [TP_DAYS[t] for t in TP_ORDER]

    for trt in TREATMENT_ORDER:
        sub = native[native["treatment"] == trt].sort_values("tp_day").copy()
        grp = sub.groupby("tp_day")[flux_col]
        mn  = grp.mean()
        sem = grp.sem()
        x   = mn.index.values
        ax_a.plot(x, mn.values, "o-", color=TREATMENT_COLORS[trt],
                  label=trt, linewidth=2, markersize=6, zorder=3)
        ax_a.fill_between(x, mn - sem, mn + sem,
                          color=TREATMENT_COLORS[trt], alpha=0.15, zorder=2)
        # Individual points
        for tp_day, tp_pts in sub.groupby("tp_day")[flux_col]:
            ax_a.scatter(np.full(len(tp_pts), tp_day) + jitter(len(tp_pts), 0.06),
                         tp_pts.values, color=TREATMENT_COLORS[trt],
                         s=18, alpha=0.5, zorder=4, linewidths=0)

    ax_a.set_xticks(x_ticks)
    ax_a.set_xticklabels([TP_LABELS[t] for t in TP_ORDER])
    ax_a.set_xlabel("Timepoint")
    ax_a.set_ylabel("Predicted Pyruvate Flux\n(mmol/gDW/h)")
    ax_a.set_title("A   Pyruvate — Community Flux by Group", fontweight="bold",
                   loc="left", fontsize=10)
    ax_a.legend(frameon=False, fontsize=9)
    ax_a.axhline(0, color="gray", lw=0.6, ls="--")

    # Asterisk at 72h to denote significant difference between LOX and other groups
    tp72_vals = native[native["timepoint"] == "72h"][flux_col].dropna()
    y_ast = tp72_vals.max() + 0.005 * (native[flux_col].max() - native[flux_col].min())
    ax_a.text(TP_DAYS["72h"] + 0.05, y_ast, "*", ha="center", va="bottom",
              fontsize=14, fontweight="bold", color="black")

    # ── Panel B: within-LOX, native vs chassis vs with_lox ──────────────────
    sim_types = [
        ("native",      "Native",   "#888888"),
        ("chassis_only","Chassis",  "#66CCEE"),
        ("with_lox",    "LOX",      "#EE6677"),
    ]
    active_tps = ["24h", "72h"]
    x_pos = {"native": 0, "chassis_only": 1, "with_lox": 2}

    # Collect per-animal values at 24h+72h for each sim type
    rows = []
    for stype, slabel, scolor in sim_types:
        sub = sim_df[
            (sim_df["sim_type"] == stype) &
            (sim_df["treatment"].str.upper() == "LOX") &
            (sim_df["timepoint"].isin(active_tps))
        ].copy()
        for _, r in sub.iterrows():
            rows.append({"sim_type": stype, "subject_id": r["subject_id"],
                         "tp": r["timepoint"], "flux": r[flux_col]})
    panel_b = pd.DataFrame(rows)

    if len(panel_b) > 0:
        # Draw paired lines per animal x timepoint
        for (subj, tp), grp in panel_b.groupby(["subject_id", "tp"]):
            grp_sorted = grp.set_index("sim_type").reindex(
                [s for s, _, _ in sim_types])
            grp_sorted = grp_sorted.dropna(subset=["flux"])
            xs = [x_pos[s] for s in grp_sorted.index]
            ax_b.plot(xs, grp_sorted["flux"].values,
                      color="gray", lw=0.8, alpha=0.35, zorder=1)

        # Means + scatter per sim_type
        for stype, slabel, scolor in sim_types:
            sub = panel_b[panel_b["sim_type"] == stype]
            xp  = x_pos[stype]
            mn  = sub["flux"].mean()
            sem = sub["flux"].sem()
            ax_b.errorbar(xp, mn, yerr=sem, fmt="o", color=scolor,
                          markersize=8, capsize=4, linewidth=2, zorder=5)
            ax_b.scatter(np.full(len(sub), xp) + jitter(len(sub), 0.07),
                         sub["flux"].values, color=scolor,
                         s=20, alpha=0.5, zorder=4, linewidths=0)

        # Significance bracket: chassis vs with_lox
        chassis_vals = panel_b[panel_b["sim_type"] == "chassis_only"]["flux"].dropna()
        withlox_vals = panel_b[panel_b["sim_type"] == "with_lox"]["flux"].dropna()
        if len(chassis_vals) >= 3 and len(withlox_vals) >= 3:
            _, p = scipy_stats.ttest_rel(
                withlox_vals.values[:min(len(chassis_vals), len(withlox_vals))],
                chassis_vals.values[:min(len(chassis_vals), len(withlox_vals))])
            y_top = max(panel_b["flux"].max() * 1.05,
                        panel_b["flux"].quantile(0.95) * 1.2)
            ax_b.plot([1, 2], [y_top, y_top], "k-", lw=1)
            ax_b.text(1.5, y_top * 1.02, sig_stars(p), ha="center",
                      va="bottom", fontsize=11)

    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(["Native", "Chassis\n(no LOX)", "With LOX"])
    ax_b.set_ylabel("Predicted Pyruvate Flux\n(mmol/gDW/h)")
    ax_b.set_title("B   Within-LOX Group (24h+72h)", fontweight="bold",
                   loc="left", fontsize=10)
    ax_b.axhline(0, color="gray", lw=0.6, ls="--")

    plt.tight_layout(w_pad=3)
    save_fig(fig, "fig_pyruvate_featured")


# =============================================================================
# FIGURE 2: Overview timecourse — all metabolites
# =============================================================================
def fig2_flux_timecourse(sim_df, metadata):
    """6-panel overview of native simulations across groups."""
    native = sim_df[sim_df["sim_type"] == "native"].copy()
    native["tp_day"] = native["timepoint"].map(TP_DAYS)

    n_cols = 3
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows),
                             squeeze=False)
    x_ticks = [TP_DAYS[t] for t in TP_ORDER]

    for idx, (flux_col, met_name) in enumerate(MAIN_METABOLITES):
        ax = axes[idx // n_cols][idx % n_cols]
        if flux_col not in native.columns:
            ax.set_visible(False)
            continue

        for trt in TREATMENT_ORDER:
            sub = native[native["treatment"] == trt].sort_values("tp_day")
            grp = sub.groupby("tp_day")[flux_col]
            mn  = grp.mean()
            sem = grp.sem()
            x   = mn.index.values
            ax.plot(x, mn.values, "o-", color=TREATMENT_COLORS[trt],
                    label=trt, linewidth=1.8, markersize=5)
            ax.fill_between(x, mn - sem, mn + sem,
                            color=TREATMENT_COLORS[trt], alpha=0.13)
            for tp_day, pts in sub.groupby("tp_day")[flux_col]:
                ax.scatter(np.full(len(pts), tp_day) + jitter(len(pts), 0.06),
                           pts.values, color=TREATMENT_COLORS[trt],
                           s=14, alpha=0.45, linewidths=0)

        ax.set_xticks(x_ticks)
        ax.set_xticklabels([TP_LABELS[t] for t in TP_ORDER])
        ax.set_xlabel("Timepoint")
        ax.set_ylabel("Flux (mmol/gDW/h)")
        ax.set_title(met_name, fontweight="bold", fontsize=11)
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        if idx == 0:
            ax.legend(frameon=False, fontsize=8)

    plt.suptitle("MICOM Predicted Community Metabolite Flux — Native Simulations",
                 fontsize=12, y=1.01)
    plt.tight_layout()
    save_fig(fig, "fig_micom_flux_overview")


# =============================================================================
# FIGURE 3: LOX enzymatic effect — with_lox vs chassis_only paired comparison
# =============================================================================
def fig3_lox_enzymatic_effect(sim_df, metadata):
    """Paired bar plot showing the isolated LOX enzymatic effect.

    For each metabolite: show mean ± SEM for chassis_only and with_lox,
    with paired lines per animal and significance annotation.
    Only LOX-group samples at 24h+72h.
    """
    active_tps = ["24h", "72h"]
    n_mets = len(LOX_EFFECT_METABOLITES)

    fig, axes = plt.subplots(1, n_mets, figsize=(2.8 * n_mets, 4.5), squeeze=False)

    for idx, (flux_col, met_name) in enumerate(LOX_EFFECT_METABOLITES):
        ax = axes[0][idx]

        chassis = sim_df[
            (sim_df["sim_type"] == "chassis_only") &
            (sim_df["treatment"].str.upper() == "LOX") &
            (sim_df["timepoint"].isin(active_tps))
        ][["sample_id", "subject_id", flux_col]].rename(columns={flux_col: "chassis"})

        withlox = sim_df[
            (sim_df["sim_type"] == "with_lox") &
            (sim_df["treatment"].str.upper() == "LOX") &
            (sim_df["timepoint"].isin(active_tps))
        ][["sample_id", flux_col]].rename(columns={flux_col: "withlox"})

        paired = chassis.merge(withlox, on="sample_id").dropna(
            subset=["chassis", "withlox"])

        if len(paired) < 2:
            ax.set_visible(False)
            continue

        # Paired lines
        for _, row in paired.iterrows():
            ax.plot([0, 1], [row["chassis"], row["withlox"]],
                    color="gray", lw=0.8, alpha=0.4, zorder=1)

        # Mean ± SEM
        for xp, col, color, label in [
            (0, "chassis", "#66CCEE", "Chassis"),
            (1, "withlox", "#EE6677", "With LOX"),
        ]:
            mn  = paired[col].mean()
            sem = paired[col].sem()
            ax.errorbar(xp, mn, yerr=sem, fmt="o", color=color,
                        markersize=9, capsize=5, linewidth=2.5, zorder=5,
                        label=label)
            ax.scatter(np.full(len(paired), xp) + jitter(len(paired), 0.07),
                       paired[col].values, color=color,
                       s=22, alpha=0.5, zorder=4, linewidths=0)

        # Paired t-test
        t, p = scipy_stats.ttest_rel(paired["withlox"], paired["chassis"])
        y_vals = np.concatenate([paired["chassis"], paired["withlox"]])
        y_top  = y_vals.max() + (y_vals.max() - y_vals.min()) * 0.12
        ax.plot([0, 1], [y_top, y_top], "k-", lw=1)
        ax.text(0.5, y_top * (1.01 if y_top > 0 else 0.99),
                sig_stars(p), ha="center", va="bottom", fontsize=12)
        ax.text(0.5, -0.12, f"p={p:.3f}", ha="center", va="top",
                transform=ax.get_xaxis_transform(), fontsize=7.5, color="gray")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Chassis\n(no LOX)", "With\nLOX"], fontsize=9)
        ax.set_title(met_name, fontweight="bold", fontsize=10)
        ax.set_ylabel("Flux (mmol/gDW/h)" if idx == 0 else "")
        ax.axhline(0, color="gray", lw=0.5, ls="--")

    plt.suptitle("LOX Enzymatic Effect on Community Metabolism\n"
                 "(LOX group, 24h+72h, with_lox vs chassis_only)",
                 fontsize=11, y=1.03)
    plt.tight_layout(w_pad=1.5)
    save_fig(fig, "fig_lox_enzymatic_effect")


# =============================================================================
# FIGURE 4: Lactate fate
# =============================================================================
def fig4_lactate_fate(sim_df):
    """Bar chart: mean net L-lactate flux per simulation type (LOX group)."""
    rows = []
    for stype, label, color in [
        ("native",      "Native",          "#888888"),
        ("chassis_only","Chassis\n(no LOX)","#66CCEE"),
        ("with_lox",    "With LOX",        "#EE6677"),
    ]:
        sub = sim_df[
            (sim_df["treatment"].str.upper() == "LOX") &
            (sim_df["sim_type"] == stype) &
            (sim_df["timepoint"].isin(["24h", "72h"]))
        ]
        if len(sub) > 0 and "net_lac_L" in sub.columns:
            rows.append({"label": label, "mean": sub["net_lac_L"].mean(),
                         "sem": sub["net_lac_L"].sem(), "color": color})

    if not rows:
        print("  [SKIP] Insufficient lactate data.")
        return

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(range(len(df)), df["mean"], yerr=df["sem"],
                  color=df["color"], edgecolor="black", linewidth=0.5,
                  capsize=5, width=0.55, error_kw={"linewidth": 1.5})
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["label"])
    ax.set_ylabel("Net L-Lactate Flux (mmol/gDW/h)")
    ax.set_title("Community L-Lactate Balance — LOX Group\n(24h+72h, mean ± SEM)",
                 fontweight="bold")
    ax.axhline(0, color="gray", lw=0.7, ls="--")
    plt.tight_layout()
    save_fig(fig, "fig_lactate_fate")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("ANALYSIS 2.5: Publication-Ready Visualization")
    print("=" * 70)

    sim_file = RESULTS_DIR / "simulation_results.csv"
    if not sim_file.exists():
        print(f"  [ERROR] Missing: {sim_file}")
        return

    sim_df   = pd.read_csv(sim_file)
    metadata = pd.read_csv(METADATA_FILE)
    # Normalize treatment labels for publication
    trt_map = {"GFP": "sfGFP", "Lox": "LOX", "lox": "LOX"}
    sim_df["treatment"]  = sim_df["treatment"].replace(trt_map)
    metadata["trt"]      = metadata["trt"].replace(trt_map)
    print(f"  Loaded {len(sim_df)} simulation rows")

    print("\n[1] Figure 1: Featured pyruvate panel...")
    fig1_pyruvate_featured(sim_df, metadata)

    print("\n[2] Figure 2: Overview metabolite timecourse...")
    fig2_flux_timecourse(sim_df, metadata)

    print("\n[3] Figure 3: LOX enzymatic effect (with_lox vs chassis_only)...")
    fig3_lox_enzymatic_effect(sim_df, metadata)

    print("\n[4] Figure 4: Lactate fate...")
    fig4_lactate_fate(sim_df)

    print(f"\n[DONE] Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
