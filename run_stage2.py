"""Stage 2 study: four required methods on every replicate and training size.

For each replicate and nested training size (250, 500, 1000, 2000), calls the
provided stage2_baselines.run with our Stage 1 VIPRS scores, then scores the
validation predictions: incremental R2, MSE, calibration slope, and R2 within
terciles of estimated EUR ancestry and of PC1 (the harness.diagnose proxy).
Fitting checks (finite gate weights that
sum to one, likelihood trace) are recorded alongside.

    python run_stage2.py data/shared_effects
    python run_stage2.py data/shared_effects --replicates 0 1 --sizes 2000
    python run_stage2.py data/shared_effects --rescore   # metrics only, no refit
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from harness import Dataset
from models import incremental_r2
from stage2_baselines import load_experts, run

SIZES = [250, 500, 1000, 2000]
METHODS = ['best_single', 'multiprs', 'genotype_ridge', 'stage2_moe']
# Single-ancestry transfer cohorts used as admixture references (AMR is admixed).
REFERENCE_POPS = ['AFR', 'EUR', 'EAS', 'SAS', 'NAT']


def reference_frequencies(d):
    """Allele frequency of each typed variant in each reference cohort, (M, P)."""
    return np.column_stack([d.eval_cohort(p)['dosage'].mean(0) / 2
                            for p in REFERENCE_POPS])


def ancestry_proportions(dosage, F):
    """Supervised admixture estimate: non-negative least squares of each
    person's dosage/2 on the reference frequencies, rescaled to sum to one.
    No phenotype enters, so it is safe to use on validation and test."""
    Q = np.array([nnls(F, g / 2)[0] for g in dosage.astype(float)])
    return Q / np.maximum(Q.sum(1, keepdims=True), 1e-12)


def calibration_slope(y, pred):
    """Slope of observed on predicted."""
    pc = pred - pred.mean()
    return float(pc @ (y - y.mean()) / max(pc @ pc, 1e-12))


def score_run(d, out, eur):
    """Validation metrics for every method in one run directory."""
    Sv, _, Cv, yv, iv = d.part('val')
    pred = pd.read_csv(out / 'validation_predictions.csv').set_index('iid').loc[iv]
    base = pd.read_csv(out / 'validation_metrics.csv')
    cuts = np.quantile(eur, [1 / 3, 2 / 3])
    tercile = np.digitize(eur, cuts)  # 0 = least European third
    # PC1 terciles exactly as harness.diagnose defines them (the course proxy).
    pc1 = Cv[:, d.cov_names.index('PC1')]
    pc1_tercile = np.digitize(pc1, np.quantile(pc1, [1 / 3, 2 / 3]), right=True)
    gate = pd.read_csv(out / 'validation_gate_weights.csv')[d.panel].to_numpy()
    trace = pd.read_csv(out / 'moe_training_loglik.csv')['training_log_likelihood'].to_numpy()
    config = json.loads((out / 'stage2_config.json').read_text())
    rows = []
    for m in METHODS:
        p = pred[m].to_numpy()
        row = {'method': m, 'n_train': config['n_train'],
               'val_incr_r2': incremental_r2(yv, p, Cv),
               'val_mse': float(np.mean((yv - p) ** 2)),
               'calibration_slope': calibration_slope(yv, p),
               'best_single_source': base['best_single_source'].iloc[0]}
        for t in range(3):
            k = tercile == t
            row[f'val_incr_r2_eur_tercile{t + 1}'] = incremental_r2(yv[k], p[k], Cv[k])
        for t in range(3):
            k = pc1_tercile == t
            row[f'val_incr_r2_pc1_tercile{t + 1}'] = incremental_r2(yv[k], p[k], Cv[k])
        rows.append(row)
    checks = {'gate_finite': bool(np.isfinite(gate).all()),
              'gate_nonnegative': bool((gate >= 0).all()),
              'gate_max_sum_error': float(np.abs(gate.sum(1) - 1).max()),
              'em_iterations': config['n_iter'],
              'loglik_first': float(trace[0]), 'loglik_final': float(trace[-1]),
              'loglik_decreases': int((np.diff(trace) < 0).sum())}
    frame = pd.DataFrame(rows)
    for k, v in checks.items():
        frame[k] = v
    return frame


def main(data, replicates, sizes, out_root, scores_root, rescore=False):
    scenario = Path(data).name
    frames = []
    F = None
    for r in replicates:
        scores = Path(scores_root) / scenario / f'rep{r}' / 'target_scores.csv'
        d = load_experts(Dataset(data, r), str(scores))
        if F is None:
            F = reference_frequencies(d)
        Q = ancestry_proportions(d.dosage[d.idx_val], F)
        eur = Q[:, REFERENCE_POPS.index('EUR')]
        for n in sizes:
            out = Path(out_root) / scenario / f'rep{r}' / f'n{n}'
            print(f'== {scenario} rep{r} n={n}', flush=True)
            if not rescore:
                run(data, out, scores=str(scores), train_size=n, replicate=r)
            frame = score_run(d, out, eur)
            frame.insert(0, 'replicate', r)
            frame.insert(0, 'scenario', scenario)
            frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    path = Path(out_root) / scenario / 'stage2_metrics.csv'
    result.to_csv(path, index=False)
    print('Wrote', path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('data', nargs='?', default='data/shared_effects')
    ap.add_argument('--replicates', type=int, nargs='+', default=list(range(10)))
    ap.add_argument('--sizes', type=int, nargs='+', default=SIZES)
    ap.add_argument('--out', default='results/stage2')
    ap.add_argument('--scores', default='results/stage1',
                    help='root of the Stage 1 target_scores.csv exports')
    ap.add_argument('--rescore', action='store_true',
                    help='skip fitting; recompute metrics from saved predictions')
    a = ap.parse_args()
    main(a.data, a.replicates, a.sizes, a.out, a.scores, a.rescore)
