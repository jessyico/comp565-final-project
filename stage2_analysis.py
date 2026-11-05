"""Stage 2 analysis: paired tables, learning curves, gate plots, fit checks.

Reads results/stage2/<scenario>/stage2_metrics.csv written by run_stage2.py.
All numbers are VALIDATION metrics; test labels are never available here.

    python stage2_analysis.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('results/stage2')
SCENARIOS = ['shared_effects', 'ancestry_dependent', 'locus_varying', 'nonlinear_link']
METHODS = ['best_single', 'multiprs', 'genotype_ridge', 'stage2_moe']
LABELS = {'best_single': 'Best single PRS', 'multiprs': 'MultiPRS',
          'genotype_ridge': 'Genotype ridge', 'stage2_moe': 'Stage 2 MoEPRS'}
# Reference categorical palette, fixed order (dataviz skill palette.md).
COLORS = {'best_single': '#2a78d6', 'multiprs': '#eb6834',
          'genotype_ridge': '#1baf7a', 'stage2_moe': '#eda100'}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
EXPERTS = ['EUR_viprs', 'AFR_viprs', 'EAS_viprs', 'SAS_viprs', 'AMR_viprs']
INCUMBENT_N = 2000
# EUR terciles: estimated EUR ancestry (tercile1 = least European).
# PC1 terciles: harness.diagnose convention (tercile1 = lowest PC1).
TERCILE_METRICS = [f'val_incr_r2_{fam}_tercile{t}' for fam in ('eur', 'pc1') for t in (1, 2, 3)]


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def size_axis(ax):
    ax.set_xscale('log'); ax.minorticks_off()
    ax.set_xticks([250, 500, 1000, 2000]); ax.set_xticklabels(['250', '500', '1000', '2000'])


def paired(frame, metric, candidate, baseline, sign=1):
    """Mean and SE of sign*(candidate - baseline), paired within replicate."""
    wide = frame.pivot_table(index='replicate', columns='method', values=metric)
    diff = sign * (wide[candidate] - wide[baseline]).dropna()
    se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
    return diff.mean(), se, int((diff > 0).sum()), len(diff)


def mean_se(x):
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def tables(df):
    rows = []
    for (s, n), g in df.groupby(['scenario', 'n_train']):
        for base in ['best_single', 'multiprs', 'genotype_ridge']:
            r2 = paired(g, 'val_incr_r2', 'stage2_moe', base)
            mse = paired(g, 'val_mse', 'stage2_moe', base, sign=-1)
            row = {'scenario': s, 'n_train': n, 'baseline': base,
                   'delta_incr_r2': r2[0], 'se_incr_r2': r2[1],
                   'moe_wins_incr_r2': f'{r2[2]}/{r2[3]}',
                   'mse_reduction': mse[0], 'se_mse_reduction': mse[1]}
            for metric in TERCILE_METRICS:
                t = paired(g, metric, 'stage2_moe', base)
                row['delta_' + metric[4:]], row['se_' + metric[4:]] = t[0], t[1]
            rows.append(row)
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(ROOT / 'stage2_paired_contrasts.csv', index=False)

    metrics = ['val_incr_r2', 'val_mse', 'calibration_slope'] + TERCILE_METRICS
    rows = []
    for (s, n, m), g in df.groupby(['scenario', 'n_train', 'method']):
        row = {'scenario': s, 'n_train': n, 'method': m}
        for k in metrics:
            row[k], row[k + '_se'] = mean_se(g[k])
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(ROOT / 'stage2_method_summary.csv', index=False)

    picks = (df[df.method == 'best_single']
             .groupby(['scenario', 'n_train']).best_single_source
             .value_counts().unstack(fill_value=0))
    picks.to_csv(ROOT / 'stage2_best_single_choices.csv')

    moe = df[df.method == 'stage2_moe']
    checks = moe.groupby(['scenario', 'n_train']).agg(
        runs=('replicate', 'size'),
        gate_finite=('gate_finite', 'all'),
        gate_nonnegative=('gate_nonnegative', 'all'),
        gate_max_sum_error=('gate_max_sum_error', 'max'),
        em_iterations_max=('em_iterations', 'max'),
        runs_hitting_em_cap=('em_iterations', lambda x: int((x >= 40).sum())),
        loglik_decrease_steps=('loglik_decreases', 'sum'))
    checks.to_csv(ROOT / 'stage2_fit_checks.csv')
    return contrasts, summary, checks


def learning_curves(summary, contrasts):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=False)
    for ax, s in zip(axes, SCENARIOS):
        g = summary[summary.scenario == s]
        for m in METHODS:
            h = g[g.method == m].sort_values('n_train')
            ax.errorbar(h.n_train, h.val_incr_r2, yerr=h.val_incr_r2_se, color=COLORS[m],
                        lw=2, marker='o', ms=5, capsize=2, label=LABELS[m])
        size_axis(ax)
        ax.set_title(s, fontsize=10, color=INK); ax.set_xlabel('training size', fontsize=8, color=MUTED)
        style(ax)
    axes[0].set_ylabel('validation incremental R² (mean ± SE, 10 reps)', fontsize=8, color=MUTED)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(ROOT / 'learning_curves.png', dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, s in zip(axes, SCENARIOS):
        g = contrasts[contrasts.scenario == s]
        for base in ['best_single', 'multiprs', 'genotype_ridge']:
            h = g[g.baseline == base].sort_values('n_train')
            ax.errorbar(h.n_train, h.delta_incr_r2, yerr=h.se_incr_r2, color=COLORS[base],
                        lw=2, marker='o', ms=5, capsize=2, label=f'MoE − {LABELS[base]}')
        ax.axhline(0, color=MUTED, lw=1)
        size_axis(ax)
        ax.set_title(s, fontsize=10, color=INK); ax.set_xlabel('training size', fontsize=8, color=MUTED)
        style(ax)
    axes[0].set_ylabel('paired Δ validation incremental R²', fontsize=8, color=MUTED)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(ROOT / 'paired_differences.png', dpi=150); plt.close(fig)


def gate_plots(replicate=0, n=INCUMBENT_N):
    for s in SCENARIOS:
        gate = pd.read_csv(ROOT / s / f'rep{replicate}' / f'n{n}' / 'validation_gate_weights.csv')
        fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), sharex=True, sharey=True)
        for ax, e in zip(axes, EXPERTS):
            sc = ax.scatter(gate.PC1, gate.PC2, c=gate[e], cmap='Blues', vmin=0, vmax=1,
                            s=9, linewidths=0)
            ax.set_title(f'{e}  (mean {gate[e].mean():.2f})', fontsize=9, color=INK)
            ax.set_xlabel('PC1', fontsize=8, color=MUTED)
            style(ax); ax.grid(False)
        axes[0].set_ylabel('PC2', fontsize=8, color=MUTED)
        cb = fig.colorbar(sc, ax=axes, fraction=0.015, pad=0.01)
        cb.set_label('gate weight', fontsize=8, color=MUTED); cb.ax.tick_params(labelsize=7)
        fig.suptitle(f'{s}: Stage 2 gate weights on validation individuals (rep {replicate}, n={n})',
                     fontsize=10, color=INK)
        fig.savefig(ROOT / f'gate_weights_{s}.png', dpi=150, bbox_inches='tight'); plt.close(fig)


def loglik_plot(n=INCUMBENT_N):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, s in zip(axes, SCENARIOS):
        for r in range(10):
            t = pd.read_csv(ROOT / s / f'rep{r}' / f'n{n}' / 'moe_training_loglik.csv')
            ax.plot(t.iteration, t.training_log_likelihood - t.training_log_likelihood.iloc[0],
                    color=COLORS['stage2_moe'], lw=1, alpha=0.7)
        ax.set_title(s, fontsize=10, color=INK); ax.set_xlabel('EM iteration', fontsize=8, color=MUTED)
        style(ax)
    axes[0].set_ylabel('log-likelihood − initial', fontsize=8, color=MUTED)
    fig.tight_layout(); fig.savefig(ROOT / 'moe_loglik_traces.png', dpi=150); plt.close(fig)


def freeze_incumbent():
    entries = {s: {f'rep{r}': {'test_predictions': str(ROOT / s / f'rep{r}' / f'n{INCUMBENT_N}' / 'stage2_moe_predictions.csv'),
                               'config': str(ROOT / s / f'rep{r}' / f'n{INCUMBENT_N}' / 'stage2_config.json')}
                   for r in range(10)} for s in SCENARIOS}
    (ROOT / 'stage2_incumbent.json').write_text(json.dumps({
        'model': 'provided compact MoEPRS (moeprs.py), unchanged',
        'settings': {'n_pc': 10, 'l2_gate': 0.01, 'gate': 'linear', 'expert': 'linear',
                     'n_em': 40, 'seed': 0},
        'experts': EXPERTS, 'expert_scores': 'results/stage1/<scenario>/rep<r>/target_scores.csv',
        'training': f'full training split (n={INCUMBENT_N})',
        'runs': entries}, indent=2) + '\n')


if __name__ == '__main__':
    df = pd.concat([pd.read_csv(ROOT / s / 'stage2_metrics.csv') for s in SCENARIOS], ignore_index=True)
    df.to_csv(ROOT / 'stage2_all_metrics.csv', index=False)
    contrasts, summary, checks = tables(df)
    learning_curves(summary, contrasts)
    gate_plots()
    loglik_plot()
    freeze_incumbent()
    pd.set_option('display.width', 200)
    print(checks.to_string())
    print(contrasts[contrasts.n_train == INCUMBENT_N].round(4).to_string(index=False))
