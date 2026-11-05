# Stage 2 notes: personalized mixture of fixed VIPRS experts

All numbers are **validation** metrics: 800 fixed individuals per replicate, 10 replicates per scenario.
Differences are paired within replicate and reported as mean ± SE over the 10 replicates. Test labels were never used.

## Reproduce

```bash
python run_stage2.py data/<scenario>      # once per scenario; 10 replicates × 4 training sizes
python stage2_analysis.py                 # tables, plots, incumbent manifest
```

## Declared implementation

- **Model**: the provided compact `moeprs.py`, used unchanged: `MoEPRS(n_pc=10, l2_gate=0.01)` with a linear gate and linear experts, `n_em=40`, `seed=0`.
- **Experts**: our five Stage 1 A1-VIPRS scores (`results/stage1/<scenario>/rep<r>/target_scores.csv`), standardized on training individuals. The supplied panel is not used.
- **Baselines**: from `stage2_baselines.py`, all tuned with 3-fold training CV (`random_state=0`).
  - **Best single PRS**: chosen by CV MSE.
  - **MultiPRS**: ridge stacking of covariates + 5 scores, α tuned over 10^[-1, 3].
  - **Genotype ridge**: on covariates + 1,000 dosages, α tuned over 10^[1, 5], with scaling refit inside each fold.
- **Training sizes**: nested subsets of 250, 500, 1000 and 2000. Each is a prefix of one seeded permutation of the training split. All methods see the same rows; the validation and test individuals stay fixed.
- **Frozen incumbent**: MoEPRS trained on the full training split (n = 2000). Its manifest is `stage2_incumbent.json`, and its test predictions are `<scenario>/rep<r>/n2000/stage2_moe_predictions.csv`.

## Model and EM, in brief

### What the model predicts

Each expert k is a fixed source PRS S_k, multiplied by a learned scalar calibration γ_k. Every individual shares one global adjustment a0 + cᵀα, where c is age, sex and PC1–PC10. A softmax gate π(g) mixes the experts using the person's PC1–PC10 only; age and sex cannot enter the gate.

The covariate adjustment and the gate play different roles. The covariate adjustment shifts the mean. The gate decides how much each source score is trusted for this person's ancestry.

### E-step

For each training individual i, the responsibility r_ik is proportional to π_k(g_i) · N(y_i; a0 + c_iᵀα + γ_k S_ik, σ²). It combines two things:

- the prior belief from the gate;
- how well expert k explains the person's actual phenotype.

### M-step

Given the responsibilities:

- each γ_k is a responsibility-weighted least-squares slope;
- α is refit by least squares on the phenotype minus the mixed expert term;
- σ² is the responsibility-weighted residual variance;
- the gate θ is refit as an L2-penalized (λ = 0.01) multinomial logistic regression of the soft targets r on the PCs. It takes 120 Adam steps per EM iteration.

### Training responsibilities vs prediction gate

Responsibilities use y, so they exist only for training individuals. Prediction for a new person uses the gate probabilities π(g) alone, because their phenotype is unknown.

## Fitting checks (`stage2_fit_checks.csv`, `moe_loglik_traces.png`)

- **Gate weights**: across all 160 fits, the validation gate weights are finite and non-negative, and sum to one (maximum error 7e-16).
- **Likelihood**: the recorded training log-likelihood never decreased in any fit.
- **Convergence**: every fit used the full 40 EM iterations, so the relative-tolerance stop (1e-6) was never reached. The traces are flat by the end, but this is a fixed iteration budget, not certified convergence.

## Results at n = 2000 (`stage2_method_summary.csv`, `stage2_paired_contrasts.csv`)

### Validation incremental R² (mean ± SE)

| scenario | best single | MultiPRS | genotype ridge | MoEPRS |
|---|---|---|---|---|
| shared_effects | 0.099 ± 0.008 | 0.139 ± 0.011 | 0.077 ± 0.007 | **0.145 ± 0.012** |
| ancestry_dependent | 0.034 ± 0.007 | 0.058 ± 0.009 | 0.054 ± 0.008 | **0.064 ± 0.009** |
| locus_varying | 0.059 ± 0.013 | 0.088 ± 0.014 | 0.081 ± 0.009 | **0.097 ± 0.014** |
| nonlinear_link | 0.058 ± 0.009 | 0.083 ± 0.009 | 0.039 ± 0.004 | **0.086 ± 0.010** |

### Paired Δ incremental R², MoEPRS − baseline (wins out of 10)

| scenario | vs best single | vs MultiPRS | vs genotype ridge |
|---|---|---|---|
| shared_effects | +0.045 ± 0.006 (10) | +0.006 ± 0.002 (9) | +0.067 ± 0.006 (10) |
| ancestry_dependent | +0.030 ± 0.004 (10) | +0.006 ± 0.002 (8) | +0.010 ± 0.007 (7) |
| locus_varying | +0.038 ± 0.006 (10) | +0.009 ± 0.003 (9) | +0.016 ± 0.009 (7) |
| nonlinear_link | +0.028 ± 0.004 (10) | +0.004 ± 0.002 (7) | +0.047 ± 0.007 (10) |

Validation MSE moves in the same direction in every scenario. The full table has MSE reductions with SEs.

### Calibration

Calibration slopes are close to 1 for MoEPRS (0.96–1.01) and MultiPRS. Genotype ridge is miscalibrated: its slope is 0.79–0.89 in three scenarios and 1.41 in nonlinear_link.

### Ancestry terciles

The data contain no true ancestry proportions, and the project description does not say how to obtain them. We report two groupings of the 800 validation individuals:

- **PC1 terciles** follow the course convention: they are computed exactly as in `harness.diagnose` (tercile 1 = lowest PC1), and our values match its output to 1e-16.
- **EUR terciles** use our own estimate of each person's EUR ancestry proportion (tercile 1 = least European). The estimate is a supervised non-negative least-squares (NNLS) projection of each person's genotypes onto allele frequencies of the AFR, EUR, EAS, SAS and NAT transfer cohorts; no phenotypes are used.

The two groupings are not interchangeable. PC1 is not a European axis: it correlates about 0.5–0.6 with estimated EUR ancestry and about −0.75 with NAT, while AFR loads mainly on PC2. Only 57% of individuals fall in the same tercile under both groupings (rep 0). PC1 tercile 1 is low-European (mean estimated EUR ≈ 0.11) but mostly **NAT (≈ 0.43) and EAS (≈ 0.26)**, the ancestry with no source score at all. This direction is consistent across the replicates we checked.

**Paired Δ incremental R², MoEPRS − MultiPRS, at n = 2000**

| scenario | PC1 tercile 1 | PC1 tercile 2 | PC1 tercile 3 | EUR tercile 1 (least EUR) |
|---|---|---|---|---|
| shared_effects | +0.006 ± 0.004 | +0.004 ± 0.003 | +0.010 ± 0.003 | +0.012 ± 0.003 |
| ancestry_dependent | −0.002 ± 0.004 | +0.009 ± 0.005 | +0.010 ± 0.004 | +0.009 ± 0.002 |
| locus_varying | +0.003 ± 0.004 | +0.005 ± 0.004 | +0.018 ± 0.004 | +0.008 ± 0.003 |
| nonlinear_link | −0.001 ± 0.002 | +0.003 ± 0.002 | +0.007 ± 0.004 | +0.001 ± 0.003 |

- **Grouped by estimated EUR ancestry**, MoEPRS beats MultiPRS in the least-European third in every scenario. The gain is clear in three scenarios and essentially zero in nonlinear_link.
- **Grouped by PC1**, the gain is concentrated in the high-PC1 third. In the low-PC1 (NAT/EAS-leaning) third it is indistinguishable from zero in every scenario, and slightly negative in ancestry_dependent and nonlinear_link.
- **Combined reading**: personalization helps people whose ancestry is represented by a source score. It does not help, but also does not measurably hurt, the NAT-leaning group, which no expert was trained on. The gate can only reweight existing experts; it cannot create a NAT score.
- Every method is still weakest in the least-European EUR tercile.
- At n = 250, MoEPRS is below MultiPRS in every tercile under both groupings, consistent with the overall small-sample result.

## Learning curves (`learning_curves.png`, `paired_differences.png`)

- **Gating needs data.** At n = 250 and 500, MoEPRS is clearly *worse* than MultiPRS. At n = 250 the gap is −0.026 to −0.035 in shared_effects, locus_varying and nonlinear_link; ancestry_dependent is milder (−0.008 ± 0.005, 4/10 wins). The gap shrinks to about zero at n = 1000 and becomes a small, consistent gain at n = 2000. With few labels, the 55 gate parameters overfit, and a single global stacking is safer.
- **Reuse beats refitting at every size we tried.** MoEPRS beats genotype ridge at all four sizes in all scenarios. The margin shrinks as n grows in ancestry_dependent (+0.031 → +0.010) and locus_varying (+0.031 → +0.016), where ridge is catching up. At n = 250, ridge is near zero (0.007–0.026).
- **The best single PRS barely moves with n**, as expected, since nothing beyond source selection is learned. Its chosen source tracks the scenario:
  - EUR in shared_effects and nonlinear_link (largest discovery GWAS, effects shared);
  - mostly AMR in locus_varying and ancestry_dependent at larger n (best ancestry match to the admixed target).

## Gate plots (`gate_weights_<scenario>.png`, rep 0, n = 2000)

- The gate keeps genuine mixtures. No expert takes all of the weight, and the mean weights are 0.18–0.22.
- The weights still vary along PC1/PC2. For example, in ancestry_dependent:
  - EUR weight is highest in the upper-right of PC space;
  - EAS and SAS weights rise toward the left;
  - AMR weight rises toward the lower region.
- That is the intended ancestry-dependent reweighting, though modest in size.

## Caveats

- **Tuning-noise floor.** Gains over MultiPRS at n = 2000 (0.004–0.009) are the same order as the between-method differences the data README warns about (0.003–0.007). They are consistent in sign (7–9 of 10 replicates) but small.
- **Single validation split.** These are scores on one validation set per replicate. Instructor test scores may differ; that gap should be reported, not hidden.
- **nonlinear_link.** The linear model is misspecified, so MoEPRS's small edge there is not evidence that the gate fixes the link. That is a Stage 3 question.
