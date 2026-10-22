# PRSAgents simulated data

Simulated genotypes and phenotypes for building and combining polygenic risk
scores across ancestries. Everything here is synthetic. No real individual's
data is present.

The question the data is built to ask: **you have a small, multi-ancestry
target cohort and a handful of polygenic scores that were already fitted in
other populations. How should you combine them?**

---

## 1. Layout

```
release/
├── README.md                  this file
├── common/                    shared by all four scenarios
│   ├── eval_genotypes.npz     six held-out cohorts for transfer assessment
│   └── ld_{EUR,AFR,EAS,SAS,AMR}.npz
├── shared_effects/            scenario 1
├── ancestry_dependent/        scenario 2
├── locus_varying/             scenario 3
└── nonlinear_link/            scenario 4
```

Each scenario folder holds the same ten files:

| file | contents |
|---|---|
| `genotypes.npz` | target cohort genotypes |
| `scores.npz` | **S**, the ten source PRS per individual |
| `window_scores.npz` | **Z**, locus-level score contrasts |
| `source_weights.npz` | the per-variant weights behind the ten scores |
| `covariates.npz` | age, sex, PC1-PC10 |
| `labels.npz` | phenotypes and the train/validation/test split |
| `sumstats.npz` | GWAS summary statistics from the five discovery cohorts |
| `eval_phenotypes.npz` | phenotypes for the six transfer cohorts |
| `windows.json` | which variant belongs to which LD block |
| `scenario.json` | metadata and a plain description of the scenario |

Total 130 MB.

---

## 2. The four scenarios

All four share the same populations, the same LD structure and the same
heritability (h² = 0.6). They differ only in how causal effects relate across
ancestries, which changes what kind of model should win.

| folder | what varies | what should work |
|---|---|---|
| `shared_effects` | nothing: causal effects are **identical** in every ancestry (r_g = 1) | one fixed linear combination of the sources |
| `ancestry_dependent` | effects differ across ancestries (r_g = 0.25) | mixing weights that depend on each person's ancestry |
| `locus_varying` | r_g = 0.97 on even LD blocks, 0.10 on odd ones | source weights that vary along the genome |
| `nonlinear_link` | effects nearly shared (r_g = 0.95) but the trait is a non-linear function of genetic liability | a non-linear link applied to the combined score |

`shared_effects` is the instructive one. Causal effects are the same everywhere,
yet a score fitted in Europeans still loses most of its accuracy in Africans.
That loss comes entirely from allele frequency and LD differences, not from the
effects themselves. Effect divergence, in `ancestry_dependent`, makes it worse
but is not the origin.

In `nonlinear_link` the phenotype is built from

```
z  = standardised genetic value
gl = z + 0.40 (z² − 1) + 0.50 · z · age
```

so a linear mixture of scores is misspecified no matter how well it is weighted.

---

## 3. Replicates

Every array has a **leading replicate axis of length 10**.

```python
dosage = np.load("shared_effects/genotypes.npz")["dosage"]   # (10, 4000, 1000)
dosage[3]                                                    # replicate 3
```

The ten replicates are **ten independently simulated worlds**: different causal
variants, different effect sizes, different individuals, different discovery
cohorts, different fitted source weights. Nothing is shared between them except
the founder haplotype library and the LD reference.

**They are not cross-validation folds.** CV folds partition one dataset and are
statistically dependent. These are independent samples, which is what lets you
put a standard error on a comparison.

This matters more than it sounds. The differences between methods here are
roughly 0.003 to 0.007 in incremental R², and the standard error on a single
replicate is about the same size. A method that looks better on one replicate
has told you almost nothing. Compare methods **paired within replicate**, then
report the mean difference across the ten with its standard error:

```python
diff = np.array([r2_method_a[i] - r2_method_b[i] for i in range(10)])
mean, se = diff.mean(), diff.std(ddof=1) / np.sqrt(10)
```

Comparing unpaired averages, or averaging methods that were evaluated on
different subsets of replicates, will mislead you. That is not a hypothetical;
it is the most common way to get a wrong answer from this data.

---

## 4. Files in detail

Shapes below are for one scenario. `R` = 10 replicates, `N` = 4,000
individuals, `M` = 1,000 variants, `K` = 10 source scores, `W` = 10 LD blocks.

### `genotypes.npz`

| key | shape | dtype | meaning |
|---|---|---|---|
| `dosage` | (R, N, M) | int8 | alternate allele count per individual per variant |
| `iid` | (N,) | int64 | individual index, simply 0..3999 |

The target cohort: 4,000 multi-ancestry individuals genotyped at 1,000 variants.
Roughly 60% sit close to a single ancestry and 40% are substantially admixed.

Individuals are **haplotype mosaics**. For each of the ten LD blocks an ancestry
is drawn from that person's own admixture proportions, and the block is copied
from a founder haplotype of that ancestry. This preserves realistic linkage
disequilibrium within each block while producing individuals with genuinely
mixed ancestry.

### `scores.npz` (the main input)

| key | shape | dtype | meaning |
|---|---|---|---|
| `S` | (R, N, K) | float32 | the ten source PRS, one column per score |
| `panel` | (K,) | str | score names, in column order |

**This is what you combine.** `S[r, i, k]` is individual `i`'s polygenic score
under source score `k` in replicate `r`.

The ten scores are five ancestries crossed with two estimators:

```
EUR_viprs  EUR_lasso  AFR_viprs  AFR_lasso  EAS_viprs
EAS_lasso  SAS_viprs  SAS_lasso  AMR_viprs  AMR_lasso
```

Each was fitted **only** on its own discovery cohort, never on the target
cohort. The cohorts are deliberately unequal, which is the real-world situation:

| cohort | discovery sample size |
|---|---|
| EUR | 20,000 |
| AFR | 5,000 |
| EAS | 5,000 |
| SAS | 3,000 |
| AMR | 1,000 |

So the EUR score has the most reliable weights and the worst ancestry match to a
non-European target individual, while the AMR score has the right ancestry and
weights too noisy to use alone. Neither wins outright. That tension is the point.

Each column is standardised to mean 0 and variance 1 within its replicate, so
the scores are on a common scale and their fitted coefficients are comparable.

### `window_scores.npz` (locus-level contrasts)

| key | shape | dtype | meaning |
|---|---|---|---|
| `Z` | (R, N, K·W) | float32 | 100 window contrasts |
| `panel` | (K,) | str | source names |
| `n_windows` | scalar | int | 10 |

This file answers "does source *k* behave unusually in block *w*, for this
person?" It is the locus-aware idea behind BLocPRS.

Construction. Take source *k*'s score computed using **only** the variants in LD
block *w*. Then subtract, for that individual and that source, the average
across all ten blocks. What remains is a **contrast**: positive means source *k*
carries more signal in block *w* than it typically does genome-wide.

Column order is **window-major**:

```python
Z3 = Z.reshape(R, N, W, K)     # Z3[r, i, w, k]  -> window w, source k
# equivalently, flat column index = w * K + k
```

Why contrasts rather than raw partial scores: the genome-wide level is already
in `S`, so the raw partial scores would be largely redundant with it. The
contrast isolates the part that varies along the genome, which is exactly the
signal in the `locus_varying` scenario.

A natural model is unpenalised genome-wide terms in **S** plus a ridge penalty
on the **Z** contrasts, so locus-specific adjustments must earn their place.

If you do not plan to model locus variation, you can ignore this file entirely.

### `source_weights.npz`

| key | shape | dtype | meaning |
|---|---|---|---|
| `weights` | (R, K, M) | float32 | per-variant weight behind each source score |
| `panel` | (K,) | str | source names |
| `block_of_snp` | (M,) | int16 | LD block index 0-9 for each variant |

The weight vectors that produced `S`. You can rebuild the scores yourself:

```python
X = dosage[r].astype(float)
X = (X - X.mean(0)) / (X.std(0) + 1e-9)
S_rebuilt = X @ weights[r].T
S_rebuilt = (S_rebuilt - S_rebuilt.mean(0)) / S_rebuilt.std(0)   # == S[r]
```

The `_viprs` vectors are dense, because a spike-and-slab posterior mean is never
exactly zero. The `_lasso` vectors are sparse, and their sparsity tracks
discovery sample size: roughly 570 to 700 nonzeros for EUR, down to 100 to 300
for AMR, whose discovery cohort is twenty times smaller.

### `covariates.npz`

| key | shape | dtype | meaning |
|---|---|---|---|
| `C` | (R, N, 12) | float32 | covariate matrix |
| `names` | (12,) | str | `age, sex, PC1, ..., PC10` |

`age` is standardised, `sex` is 0/1, and PC1-PC10 are genetic principal
components computed on the founder haplotypes and projected onto these
individuals. The PCs describe ancestry: PC1 and PC2 together separate the main
continental groups, and admixed individuals fall between the extremes rather
than at them.

### `labels.npz`

| key | shape | dtype | meaning |
|---|---|---|---|
| `y` | (R, N) | float32 | phenotype, **NaN for test individuals** |
| `split` | (R, N) | int8 | 0 = train, 1 = validation, 2 = test |

```python
lab   = np.load("shared_effects/labels.npz")
y, sp = lab["y"][r], lab["split"][r]
train, val, test = (np.where(sp == s)[0] for s in (0, 1, 2))
# 2000, 800, 1200
```

The split is fixed and identical for everyone, which is what makes comparisons
between methods legitimate. It is a random partition of the target cohort, not
stratified by ancestry, so each part has the same ancestry composition.

**Test phenotypes are withheld.** `y[test]` is all NaN.

### `sumstats.npz` (the Stage 1 input)

| key | shape | meaning |
|---|---|---|
| `{POP}_beta` | (R, M) | marginal effect estimate per variant |
| `{POP}_se` | (R, M) | its standard error |
| `{POP}_z` | (R, M) | z statistic, `beta / se` |
| `{POP}_maf` | (R, M) | minor allele frequency in that cohort |
| `{POP}_n` | (R,) | discovery sample size |
| `populations` | (5,) | `EUR AFR EAS SAS AMR` |
| `block_of_snp` | (M,) | LD block index |

GWAS summary statistics from each discovery cohort, which is what you would
actually be given in practice. Effects are on the standardised scale, so

```
Xᵀy / n = beta      and      XᵀX / n = R      (the LD matrix)
```

Pair these with `common/ld_{POP}.npz` to fit your own score per ancestry.

### `eval_phenotypes.npz` and `common/eval_genotypes.npz`

Six held-out cohorts of 1,500 individuals each, for measuring how a score
transfers: `AFR`, `EUR`, `SAS`, `EAS`, `NAT`, and an admixed `AMR`.

```python
g  = np.load("common/eval_genotypes.npz")
ep = np.load("shared_effects/eval_phenotypes.npz")
X  = g["dosage_AFR"]       # (1500, 1000)
C  = np.column_stack([g["age_AFR"], g["sex_AFR"]])
y  = ep["y_AFR"][r]        # (1500,)
```

Genotypes are shared across scenarios, phenotypes are per scenario and per
replicate. These cohorts are built from the **target** founder pool, so they
share no haplotype with any discovery cohort.

Note `NAT`: there is no `NAT` discovery cohort, so no source score was ever
fitted in that population. It is the hardest column in any transfer table and it
is there on purpose.

### `common/ld_{POP}.npz`

| key | shape | meaning |
|---|---|---|
| `R` | (M, M) | LD correlation matrix for that population |

The ten blocks are **unlinked by construction**, but these matrices are
*estimated* from genotypes, so entries between blocks are small sampling noise
rather than exactly zero. The noise scales as 1/sqrt(n), so it is larger for the
smaller discovery cohorts:

| population | discovery n | off-block mean \|r\| | off-block max \|r\| | within-block mean \|r\| |
|---|---|---|---|---|
| EUR | 20,000 | 0.006 | 0.035 | 0.067 |
| AMR | 1,000 | 0.026 | 0.160 | 0.076 |

A variational or coordinate-descent fit can therefore sweep **within each block
against that block's 100 × 100 submatrix**. This is correct with respect to the
true structure, discards only noise, and is roughly an order of magnitude faster
than sweeping the full 1000 × 1000 matrix. Do not mistake the off-block entries
for real linkage.

One LD matrix per population, shared by all scenarios and replicates.

### `windows.json`

```json
{"n_windows": 10,
 "window_of_snp": [0, 0, ..., 9],     // length 1000
 "panel": ["EUR_viprs", ...],
 "snp_positions": [...]}              // base-pair positions
```

`window_of_snp` is identical to `block_of_snp` in `source_weights.npz` and
`sumstats.npz`. It appears in three places for convenience; they do not differ.

### `scenario.json`

Metadata: scenario name, a plain description, replicate count, dimensions,
heritability, split sizes and discovery cohort sizes.

---

## 5. Quick start

```python
import numpy as np

root = "ancestry_dependent"
r    = 0                                    # replicate index, 0..9

S   = np.load(f"{root}/scores.npz")["S"][r]            # (4000, 10)
C   = np.load(f"{root}/covariates.npz")["C"][r]        # (4000, 12)
lab = np.load(f"{root}/labels.npz")
y, sp = lab["y"][r], lab["split"][r]
tr, va, te = (np.where(sp == s)[0] for s in (0, 1, 2))

from sklearn.linear_model import LinearRegression
m = LinearRegression().fit(np.column_stack([C[tr], S[tr]]), y[tr])
pred = m.predict(np.column_stack([C[va], S[va]]))
```

### Scoring

The metric throughout is **incremental R²**: the R² of covariates plus your
predictor, minus the R² of covariates alone. It isolates what the genetics adds
over age, sex and ancestry.

```python
def incremental_r2(y, pred, C):
    from sklearn.linear_model import LinearRegression
    base = LinearRegression().fit(C, y).predict(C)
    full = LinearRegression().fit(np.column_stack([C, pred]), y).predict(
           np.column_stack([C, pred]))
    ss = lambda p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return ss(full) - ss(base)
```

Worth reporting alongside the overall number: R² within each tercile of
admixture proportion. A method that improves on average while getting worse for
the least European third is making the original problem worse, and you should
say so.

---

## 6. Things that will trip you up

**Causal variants are not in the data.** The true causal variants were
deliberately placed *outside* the 1,000 typed variants, so every score has to
tag them through its own population's LD. This is the single most important
design choice here. If causal variants were typed, transfer would be nearly
perfect and the problem would disappear. It also means no model can reach the
oracle, and the gap is not a bug.

**`Z` does not sum to zero.** The window contrasts are centred and *then* each
column is standardised, which breaks the exact zero-sum. Per-source sums across
windows come to about 1 in absolute value (0.95 to 1.09 depending on scenario),
not 0.

**`dosage` reaches 3 at nine variants.** The coalescent simulator placed
recurrent mutations at nine of the 1,000 sites, so a haplotype can carry state 2
there and the diploid sum reaches 3. This affects about one entry in 80,000.
It is harmless, since dosages are standardised before use, but an
`assert dosage.max() <= 2` will fail.

**Replicates share a founder pool.** The ten replicates draw their individuals
from one haplotype library simulated once. They are independent draws of causal
variants, effects and individuals, but not of the underlying population history.
Standard errors across replicates are therefore slightly optimistic. "Ten
independent replicates" is a fair description of the sampling; "ten independent
populations" is not.

**LD is shared.** One LD matrix per population serves every replicate, rather
than being re-estimated per cohort. Real analyses would face LD reference
mismatch; this data does not.

**Validation is 800 people.** The standard error of an R² estimated on 800
individuals is comparable to the differences you are trying to detect. Selecting
a model on a single validation split is close to a coin flip between
near-equivalent candidates. If you select, say what you selected on, and prefer
cross-validated or repeated estimates over a single split.

---

## 7. How the data was made

Founder haplotypes come from a coalescent simulation under an out-of-Africa
demography with five populations: AFR, EUR, SAS, EAS and NAT. Pairwise Hudson
F_ST falls in the human continental range (AFR-EUR 0.118, EUR-EAS 0.090) and r²
decays from about 0.51 below 50 kb to 0.03 at 200-600 kb.

Founders are split 70/30 into source and target pools **before** any individual
is synthesised, so no haplotype is shared between a discovery cohort and the
target cohort. Six causal variants per block are drawn from the untyped pool.
Effects across the five ancestries are multivariate normal with the scenario's
correlation structure, scaled to h² = 0.6.

