import numpy as np
import pandas as pd
from pathlib import Path

scenario = "shared_effects"
base = Path("results/stage1") / scenario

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