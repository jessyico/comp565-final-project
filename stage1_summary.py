import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

scenarios = ["shared_effects", "ancestry_dependent", "locus_varying", "nonlinear_link"]
sources = ["EUR", "AFR", "EAS", "SAS", "AMR"]

# Keep each scenario's (10, 5, 6) array for the paired comparison at the end
all_values = {}

for scenario in scenarios:

    base = Path("results/stage1") / scenario

    print(f"\n========== {scenario} ==========")

    # Load all 10 transfer matrices
    tables = [
        pd.read_csv(
            base / f"rep{r}" / "transfer_matrix.csv",
            index_col=0
        )
        for r in range(10)
    ]

    # Shape: (10, 5, 6)
    values = np.stack([t.to_numpy() for t in tables])
    all_values[scenario] = values

    # Mean transfer accuracy
    mean = values.mean(axis=0)

    # Standard error across replicates
    se = values.std(axis=0, ddof=1) / np.sqrt(10)

    # Convert to DataFrames
    mean_df = pd.DataFrame(
        mean,
        index=tables[0].index,
        columns=tables[0].columns
    )

    se_df = pd.DataFrame(
        se,
        index=tables[0].index,
        columns=tables[0].columns
    )

    # Combine mean ± SE for reporting
    combined_df = mean_df.copy().astype(str)

    for row in mean_df.index:
        for col in mean_df.columns:
            combined_df.loc[row, col] = (
                f"{mean_df.loc[row, col]:.4f} ± "
                f"{se_df.loc[row, col]:.4f}"
            )

    print("Mean incremental R²:")
    print(mean_df.round(4))

    print("\nStandard error:")
    print(se_df.round(4))

    mean_df.to_csv(base / f"{scenario}_mean.csv")
    se_df.to_csv(base / f"{scenario}_se.csv")
    combined_df.to_csv(base / f"{scenario}_combined.csv")

    # ---- Portability statistics ----
    # Each statistic is computed within a replicate first,
    # then averaged over the 10 replicates with its standard error.
    rows = list(tables[0].index)       # source PRS
    cols = list(tables[0].columns)     # transfer cohorts

    # Ancestry-matched entries (EUR row / EUR column, etc.)
    diagonal = np.stack(
        [values[:, rows.index(p), cols.index(p)] for p in sources],
        axis=1
    ).mean(axis=1)

    # Off-diagonal entries: a source scored in a different ancestry
    off_diagonal = np.stack(
        [values[:, rows.index(p), cols.index(c)]
         for p in sources for c in sources if c != p],
        axis=1
    ).mean(axis=1)

    eur_in_eur = values[:, rows.index("EUR"), cols.index("EUR")]
    eur_in_afr = values[:, rows.index("EUR"), cols.index("AFR")]

    # Best any source does in NAT (no matched source) and in admixed AMR
    nat_best = values[:, :, cols.index("NAT")].max(axis=1)
    amr_best = values[:, :, cols.index("AMR")].max(axis=1)

    stats = {
        "diagonal_mean": diagonal,
        "off_diagonal_mean": off_diagonal,
        "diagonal_minus_off_diagonal": diagonal - off_diagonal,
        "EUR_in_EUR": eur_in_eur,
        "EUR_in_AFR": eur_in_afr,
        "EUR_AFR_over_EUR_ratio": eur_in_afr / eur_in_eur,
        "NAT_best_source": nat_best,
        "AMR_cohort_best_source": amr_best,
    }

    stats_df = pd.DataFrame({
        "statistic": list(stats.keys()),
        "mean": [v.mean() for v in stats.values()],
        "se": [v.std(ddof=1) / np.sqrt(10) for v in stats.values()],
    })

    print("\nPortability statistics:")
    print(stats_df.round(4).to_string(index=False))

    stats_df.to_csv(base / f"{scenario}_portability_stats.csv", index=False)

    # ---- Sanity checks written by stage1_run.py ----
    checks = []
    for r in range(10):
        log = json.loads((base / f"rep{r}" / "fit_log.json").read_text())
        checks.append({"replicate": r, "tau_e": log["tau_e"], **log["checks"]})

    pd.DataFrame(checks).to_csv(base / f"{scenario}_sanity_checks.csv", index=False)

    # ---- Heatmap of mean ± SE ----
    fig, ax = plt.subplots(figsize=(6.5, 4))
    im = ax.imshow(mean, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel("Transfer cohort")
    ax.set_ylabel("Source PRS")

    for i in range(len(rows)):
        for j in range(len(cols)):
            color = "white" if mean[i, j] > 0.6 * mean.max() else "black"
            ax.text(j, i, f"{mean[i, j]:.3f}\n±{se[i, j]:.3f}",
                    ha="center", va="center", fontsize=7, color=color)

    ax.set_title(f"{scenario}: mean ± SE over 10 replicates", fontsize=10)
    fig.colorbar(im, ax=ax, label="Incremental R² (over age, sex)")
    fig.tight_layout()
    fig.savefig(base / f"{scenario}_transfer_heatmap.png", dpi=150)
    plt.close(fig)


# ---- shared_effects minus ancestry_dependent ----
# Matched by replicate index. Replicates are simulated separately in each
# scenario, so the pairing only shares the transfer-cohort genotypes.
diff = all_values["shared_effects"] - all_values["ancestry_dependent"]

diff_mean = diff.mean(axis=0)
diff_se = diff.std(axis=0, ddof=1) / np.sqrt(10)

diff_df = pd.DataFrame(diff_mean, index=tables[0].index, columns=tables[0].columns).astype(str)

for i, row in enumerate(diff_df.index):
    for j, col in enumerate(diff_df.columns):
        diff_df.loc[row, col] = f"{diff_mean[i, j]:.4f} ± {diff_se[i, j]:.4f}"

print("\n========== shared_effects minus ancestry_dependent ==========")
print(diff_df.to_string())

diff_df.to_csv(Path("results/stage1") / "shared_minus_ancestry_dependent.csv")
