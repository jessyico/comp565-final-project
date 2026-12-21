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
- **Experts**: our five Stage 1 A1-VIPRS scores (`results/stage1/<scenario>/rep<r>/target_scores.csv`, from `stage1_run.py` with h² = 0.6 and τ_e = 1/(1 − h²) = 2.5), standardized on training individuals. The supplied panel is not used, although our weights correlate 0.999–1.0 with the supplied VIPRS weights (`fit_log.json`).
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
| shared_effects | 0.086 ± 0.007 | 0.125 ± 0.010 | 0.077 ± 0.007 | **0.130 ± 0.011** |
| ancestry_dependent | 0.025 ± 0.006 | 0.046 ± 0.008 | **0.054 ± 0.008** | 0.053 ± 0.009 |
| locus_varying | 0.043 ± 0.010 | 0.073 ± 0.013 | **0.081 ± 0.009** | 0.080 ± 0.013 |
| nonlinear_link | 0.053 ± 0.008 | 0.078 ± 0.009 | 0.039 ± 0.004 | **0.078 ± 0.010** |

### Paired Δ incremental R², MoEPRS − baseline (wins out of 10)

| scenario | vs best single | vs MultiPRS | vs genotype ridge |
|---|---|---|---|
| shared_effects | +0.044 ± 0.005 (10) | +0.005 ± 0.002 (9) | +0.053 ± 0.005 (10) |
| ancestry_dependent | +0.028 ± 0.004 (10) | +0.007 ± 0.002 (9) | −0.001 ± 0.008 (5) |
| locus_varying | +0.037 ± 0.005 (10) | +0.007 ± 0.002 (9) | −0.000 ± 0.009 (5) |
| nonlinear_link | +0.026 ± 0.004 (10) | +0.000 ± 0.003 (6) | +0.039 ± 0.008 (10) |

### Paired MSE reduction, baseline − MoEPRS (frozen predictions; positive = MoEPRS better)

| scenario | vs best single | vs MultiPRS | vs genotype ridge |
|---|---|---|---|
| shared_effects | +0.011 ± 0.002 | +0.0014 ± 0.0005 | +0.027 ± 0.003 |
| ancestry_dependent | +0.013 ± 0.002 | +0.0033 ± 0.0012 | +0.023 ± 0.006 |
| locus_varying | +0.014 ± 0.002 | +0.0027 ± 0.0010 | +0.017 ± 0.003 |
| nonlinear_link | +0.010 ± 0.002 | +0.0003 ± 0.0011 | +0.031 ± 0.003 |

- **MoEPRS vs MultiPRS**: a small, consistent gain in shared_effects, ancestry_dependent and locus_varying (+0.005 to +0.007, 9/10 replicates), and **no gain in nonlinear_link** (+0.000 ± 0.003, 6/10).
- **MoEPRS vs genotype ridge**: in ancestry_dependent and locus_varying the two now **tie on incremental R²** (5/10). This is where effects diverge across ancestries or loci, so ridge's ability to refit target-specific effects pays off at n = 2000. But MoEPRS still has clearly lower MSE there (+0.023 and +0.017), because ridge is miscalibrated (next section). Incremental R² recalibrates on the evaluation labels; MSE does not.

### Calibration

Calibration slopes are close to 1 for MoEPRS (0.96–1.02) and MultiPRS (0.98–1.03). Genotype ridge is miscalibrated: its slope is 0.79–0.89 in three scenarios (predictions too extreme) and 1.41 in nonlinear_link (too conservative).

### Ancestry terciles

The data contain no true ancestry proportions, and the project description does not say how to obtain them. We report two groupings of the 800 validation individuals:

- **PC1 terciles** follow the course convention: they are computed exactly as in `harness.diagnose` (tercile 1 = lowest PC1), and our values match its output to 1e-16.
- **EUR terciles** use our own estimate of each person's EUR ancestry proportion (tercile 1 = least European). The estimate is a supervised non-negative least-squares (NNLS) projection of each person's genotypes onto allele frequencies of the AFR, EUR, EAS, SAS and NAT transfer cohorts; no phenotypes are used.

The two groupings are not interchangeable. PC1 is not a European axis: it correlates about 0.5–0.6 with estimated EUR ancestry and about −0.75 with NAT, while AFR loads mainly on PC2. Only 57% of individuals fall in the same tercile under both groupings (rep 0). PC1 tercile 1 is low-European (mean estimated EUR ≈ 0.11) but mostly **NAT (≈ 0.43) and EAS (≈ 0.26)**, the ancestry with no source score at all. This direction is consistent across the replicates we checked.

**Paired Δ incremental R², MoEPRS − MultiPRS, at n = 2000**

| scenario | PC1 tercile 1 | PC1 tercile 2 | PC1 tercile 3 | EUR tercile 1 (least EUR) |
|---|---|---|---|---|
| shared_effects | +0.006 ± 0.004 | +0.001 ± 0.004 | +0.009 ± 0.003 | +0.013 ± 0.002 |
| ancestry_dependent | +0.002 ± 0.003 | +0.005 ± 0.003 | +0.011 ± 0.004 | +0.007 ± 0.002 |
| locus_varying | +0.005 ± 0.003 | +0.003 ± 0.004 | +0.013 ± 0.003 | +0.006 ± 0.003 |
| nonlinear_link | −0.002 ± 0.004 | −0.003 ± 0.002 | +0.004 ± 0.004 | −0.003 ± 0.003 |

- **Grouped by estimated EUR ancestry**: in the three scenarios where MoEPRS gains overall, it also gains in the least-European third (+0.006 to +0.013), so the average gain does not come at that group's expense. In nonlinear_link the least-European third is slightly negative (−0.003 ± 0.003), but this is within noise.
- **Grouped by PC1**: the gain is largest in the high-PC1 third (+0.009 to +0.013 in the first three scenarios). In the low-PC1 (NAT/EAS-leaning) third it is small (−0.002 to +0.006) and within 2 SE of zero in every scenario.
- **Combined reading**: personalization helps most where ancestry is represented by a source score. It helps little, but also does not measurably hurt, the NAT-leaning group, which no expert was trained on. The gate can only reweight existing experts; it cannot create a NAT score.
- Every PRS-based method is weakest in the least-European EUR tercile. In ancestry_dependent, for example, MoEPRS reaches 0.040 there versus 0.085 in the most-European third.
- At n = 250, MoEPRS is below MultiPRS in both the least-European EUR tercile and the lowest PC1 tercile in every scenario, consistent with the overall small-sample result.

## Learning curves (`learning_curves.png`, `paired_differences.png`)

- **Gating needs data.** At n = 250, MoEPRS is clearly *worse* than MultiPRS: −0.020 to −0.034 in shared_effects, locus_varying and nonlinear_link; ancestry_dependent is milder (−0.006 ± 0.003, 2/10 wins). The gap shrinks with n.
  - In ancestry_dependent and locus_varying it turns into a small gain from n = 1000 (+0.002 and +0.004, within noise) and becomes consistent at n = 2000.
  - In shared_effects it is about zero at n = 1000 and a small gain at n = 2000.
  - In nonlinear_link it never becomes a gain.

  With few labels, the 55 gate parameters overfit, and a single global stacking is safer.
- **Reuse vs refitting depends on n and scenario.**
  - In shared_effects and nonlinear_link, MoEPRS beats genotype ridge at every size (10/10 at n = 2000).
  - In ancestry_dependent and locus_varying, the margin shrinks steadily: ancestry_dependent goes from +0.021 at n = 250 to −0.001 at n = 2000, and locus_varying from +0.024 to −0.000. By n = 2000 ridge has caught up on R². With effect divergence, refitting directly on target genotypes becomes competitive once there are about 2,000 labels.
  - At n = 250, ridge is near zero (0.007–0.026).
- **The best single PRS barely moves with n**, as expected, since nothing beyond source selection is learned. Training CV now picks EUR in most replicates in every scenario (6–9 of 10 at n = 2000), because EUR has by far the largest discovery GWAS. AMR, the best ancestry match to the admixed target, is chosen in about 3 of 10 replicates in ancestry_dependent and in 1–4 of 10 in locus_varying below n = 2000, but never in shared_effects or nonlinear_link, since its 1,000-person GWAS gives noisy weights.

## Gate plots (`gate_weights_<scenario>.png`, rep 0, n = 2000)

- The gate keeps genuine mixtures. No expert takes all of the weight, and the mean weights are 0.19–0.22.
- The weights follow ancestry structure. For example, in ancestry_dependent:
  - EUR weight is highest in the upper-right of PC space;
  - AFR weight rises toward low PC2, which is the AFR axis (estimated AFR ancestry correlates −0.97 with PC2);
  - EAS and AMR weights rise toward low PC1, the NAT/EAS-leaning region;
  - SAS weight stays nearly flat.
- That is the intended ancestry-dependent reweighting, though modest in size.

## Caveats

- **Tuning-noise floor.** Gains over MultiPRS at n = 2000 (0.005–0.007 where present) are the same order as the between-method differences the data README warns about (0.003–0.007). They are consistent in sign (9 of 10 replicates) but small.
- **Sensitivity to the Stage 1 VIPRS setting.** An earlier run used experts fitted with τ_e = 1 instead of 1/(1 − h²). Those scores correlated only about 0.7 with the current ones and gave every PRS-based method 0.005–0.016 higher validation R² at n = 2000. The qualitative ordering of MoEPRS > MultiPRS > best single held in both runs, but the MoEPRS-vs-ridge comparison in ancestry_dependent and locus_varying flipped from a gain to a tie. We use τ_e = 2.5 because it is the correct residual precision for a standardized phenotype with h² = 0.6, and because it matches the course reference VIPRS. We did not choose it by validation performance.
- **Single validation split.** These are scores on one validation set per replicate. Instructor test scores may differ; that gap should be reported, not hidden.
- **nonlinear_link.** The linear model is misspecified, so MoEPRS's small edge there is not evidence that the gate fixes the link. That is a Stage 3 question.
