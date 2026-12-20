"""Stage 1: fit our own VIPRS per discovery source, score the target cohort,
and measure transfer to the six held-out cohorts.

Uses the adapted Assignment 1 VIPRS in viprs_a1.py, with h2 fixed at the
published simulation value and residual precision tau_e = 1 / (1 - h2).

    python stage1_run.py                                   # all scenarios, all replicates
    python stage1_run.py data/shared_effects --replicates 0 1

Writes, for each scenario and replicate, results/stage1/<scenario>/rep<r>/:
    viprs_weights.npz    five (1000,) weight vectors plus normalization parameters
    target_scores.csv    iid, EUR_viprs, AFR_viprs, EAS_viprs, SAS_viprs, AMR_viprs
    transfer_matrix.csv  5 source rows x 6 transfer-cohort columns, incremental R2
    fit_log.json         settings, runtime and sanity checks
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from harness import Dataset, SCENARIOS
from stages.stage1_fit import SOURCES, transfer_table
from viprs_a1 import viprs

H2 = 0.6                   # published simulation heritability (data/README.md)
TAU_E = 1.0 / (1.0 - H2)   # residual precision on the standardized scale (= 2.5)


def fit_sources(d, h2=H2):
    """One VIPRS weight vector per discovery source, from that source's
    summary statistics and LD only. No target data is used."""
    weights, seconds = {}, {}
    for pop in SOURCES:
        s = d.sumstats(pop)
        t0 = time.time()
        weights[pop] = viprs(s["beta"], d.ld(pop), s["n"],
                             block_of_snp=s["block_of_snp"], h2=h2)
        seconds[pop] = round(time.time() - t0, 2)
    return weights, seconds


def score_target(d, weights):
    """Apply the weights to the target cohort.

    The weights are on the standardized-genotype scale, so genotypes are
    standardized first. Genotype and score means/SDs are learned on TRAINING
    individuals only and reused unchanged on validation and test.
    """
    x = d.dosage.astype(float)
    mu = x[d.idx_train].mean(0)
    sd = x[d.idx_train].std(0)
    sd[sd < 1e-8] = 1.0
    raw = np.column_stack([((x - mu) / sd) @ weights[pop] for pop in SOURCES])
    smu = raw[d.idx_train].mean(0)
    ssd = raw[d.idx_train].std(0)
    ssd[ssd < 1e-8] = 1.0
    return (raw - smu) / ssd, dict(genotype_mean=mu, genotype_sd=sd,
                                   score_mean=smu, score_sd=ssd)


def sanity_checks(d, weights, scores):
    """Variant order / allele orientation / scaling checks against the
    supplied VIPRS panel. A strong positive correlation means the same
    variant order and orientation; a negative one would mean flipped alleles."""
    out = {}
    for k, pop in enumerate(SOURCES):
        j = d.panel.index(f"{pop}_viprs")
        out[f"{pop}_weight_corr_supplied"] = round(float(
            np.corrcoef(weights[pop], d.source_weights[j])[0, 1]), 4)
        out[f"{pop}_score_corr_supplied"] = round(float(
            np.corrcoef(scores[:, k], d.S[:, j])[0, 1]), 4)
    tr = scores[d.idx_train]
    out["train_score_mean_max_abs"] = float(np.abs(tr.mean(0)).max())
    out["train_score_sd_max_dev"] = float(np.abs(tr.std(0) - 1).max())
    out["all_finite"] = bool(np.isfinite(scores).all())
    return out


def run_one(scenario_dir, replicate, out_root):
    d = Dataset(scenario_dir, replicate)
    out = Path(out_root) / d.scenario / f"rep{replicate}"
    out.mkdir(parents=True, exist_ok=True)

    weights, seconds = fit_sources(d)
    scores, norm = score_target(d, weights)

    frame = pd.DataFrame(scores, columns=[f"{p}_viprs" for p in SOURCES])
    frame.insert(0, "iid", np.arange(len(scores)))
    frame.to_csv(out / "target_scores.csv", index=False)

    np.savez(out / "viprs_weights.npz", populations=np.array(SOURCES),
             weights=np.vstack([weights[p] for p in SOURCES]),
             **{p: weights[p] for p in SOURCES}, **norm)

    tab = transfer_table(d, weights)
    tab.to_csv(out / "transfer_matrix.csv")

    checks = sanity_checks(d, weights, scores)
    log = {"scenario": d.scenario, "replicate": replicate,
           "method": "viprs_a1.viprs (adapted Assignment 1 VIPRS)",
           "h2": H2, "tau_e": TAU_E, "fit_seconds": seconds,
           "transfer_covariates": ["age", "sex"],
           "checks": checks}
    (out / "fit_log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(f"{d.scenario} rep{replicate}: fit {sum(seconds.values()):.1f}s, "
          f"weight corr vs supplied "
          f"{[checks[f'{p}_weight_corr_supplied'] for p in SOURCES]}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenarios", nargs="*",
                    default=[f"data/{s}" for s in SCENARIOS])
    ap.add_argument("--replicates", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--out", default="results/stage1")
    a = ap.parse_args()
    for sc in a.scenarios:
        for r in a.replicates:
            run_one(sc, r, a.out)