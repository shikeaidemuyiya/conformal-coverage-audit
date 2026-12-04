# Monitoring Marginal Coverage Is Not Enough: A Layered Conditional-Coverage Audit of Conformal Interval Forecasts for Time Series

**Authors:** Peng Wei\* (weipeng@hrbiit.edu.cn), Hao Jiang (jianghao@hrbiit.edu.cn), Jiaqi Li (lijiaqihxc@163.com), Yunjie Gao (hxcgaoyunjie@163.com), Shiqi Huang (chuyunmu1124@163.com), He Wang (wh059872@163.com)

\* Corresponding author. Affiliation for all authors: Harbin Institute of Information Technology, Harbin 150025, China.

**Status:** Working draft v0.1 (2026-12-03). Target venue: Applied Intelligence (Springer). All numbers sourced from `audit-v4/results/FIRST_RUN_REPORT.md` and the CSVs under `audit-v4/results/`; block length 384 is the primary criterion unless stated otherwise.

---

## Abstract

Conformal prediction is the default tool for distribution-free uncertainty in time-series forecasts, and deployed pipelines monitor one statistic: marginal coverage. We audit what it cannot see, across 16 dataset-backbone combinations (ETT × three backbones; Electricity and Traffic × two) at the 95% level. Coverage is near-nominal everywhere (e.g., 0.968 on ETTh1/DLinear), yet on the same configuration 44% of (channel, horizon) cells reject the conditional-coverage null at FDR 0.05 under a block-384 null band. Across combinations the worst-group gap grows with layer refinement: the (channel,horizon) layer is out-of-band in 12/16 and the large-group layer in 13/16. Four post-hoc corrections, against a static baseline, separate what repair can reach. A fast cell-relative quantile tracker brings the band layer below the static reference band on 16/16 - at smaller width and better Winkler score on the ETT series (width -1.6% to -25.9%, Winkler -22.6% to -43.0%) - while ACI, whose gain lives in the nominal level, closes only the marginal. The cost is measured: the half-width random-walks within a cell (p99/p50 = 2.5-3.0), and decaying gains that stabilize it (width CV 0.46 -> 0.15) pay with the conditional layers. Coverage, at every scale we can certify, is attainable online; what is not certifiable is the width promised for the next window.

**Keywords:** conformal prediction; time-series forecasting; conditional coverage; coverage audit; adaptive conformal inference; high-dimensional time series

---

## 1 Introduction

A production forecasting pipeline does not read papers about conditional coverage. It watches one number: the empirical coverage of the prediction intervals it ships. If that number sits near the nominal level, the pipeline is declared healthy. This paper is about the gap between that declaration and the state of the intervals.

Consider the most benign configuration in our study: ETTh1 with a DLinear backbone and split conformal calibration at the 95% nominal level. Marginal coverage is **0.968** — slightly conservative, comfortably within any monitoring tolerance. On the *same* fitted intervals, **44% of the (channel, horizon) cells reject the conditional-coverage null at FDR 0.05** under a block-bootstrap null band with block length 384 (9× the nominal false-discovery rate) — while the worst-group max statistic at the large-group layer (n≥200) sits *inside* its null band. Nothing about the monitored statistic changes; the unmonitored layer has failed, and the statistic designed to catch the worst group is blind to exactly this kind of diffuse failure. This is not a pathology of one bad dataset: across 16 dataset–backbone combinations spanning four ET series, Electricity (321 channels) and Traffic (862 sensors), with three forecasting backbones, marginal coverage stays within 4 points of nominal in all 16 dataset–backbone combinations while conditional failure at the finer layers is detected in essentially all of them (Section 4).

**Why a ladder, not a single number.** Conditional coverage is not binary; it degrades layer by layer as the conditioning set refines. We organize the audit as a *ladder* of nested group structures over the test stream: L0 (all windows), L1 (by forecast horizon), L2 (by channel), L3 (by channel × horizon cell), L4 (cell × ex-ante volatility band, with two disciplines: all groups with n≥30, and L4big restricted to large groups n≥200). Each layer asks the same question — does the coverage gap of the worst group exceed what sampling noise under a correct method can produce? — and answers it with two complementary statistics: a **max statistic** (worst-group gap vs. a null band) and an **FDR statistic** (how many groups individually reject the null after Benjamini–Hochberg control). The max statistic has no power against diffuse fine structure; the FDR statistic has no notion of "worst cell". The audit needs both, and Section 4 shows the headline conclusions they disagree on and why.

**Why the null band matters.** Comparing a raw gap against the nominal rate 1−α conflates three error sources: finite-sample quantile noise, small-group mechanical amplification, and temporal dependence in the covered/uncovered indicator sequence. We construct a null distribution by circular block bootstrap over calibration scores with **shared resampling indices across all cells** (preserving cross-cell dependence), group-mean-centered p-values, and BH-FDR control; the block length is selected from the fitted integrated autocorrelation time of each configuration (IACT table), and all judgments are reported primarily at block length 384 (4× the 96-step forecast horizon), with block-48 results as sensitivity. A four-scenario self-check (including the dangerous direction — test-stream persistence stronger than the null block length — which inflates FWER to 0.20) documents exactly what the criterion can and cannot be trusted for (Section 4.3).

**Why not a binomial test per cell?** The obvious alternative is an iid binomial test of $\hat{p}_{c,h}=0.95$ with $n$ = windows per cell, plus BH. It rejects almost everything and tells you nothing: with 2,689 windows per cell a two-sided 5% test fires at a gap of 0.8 points, while the observed per-cell gap distribution on ETTh1/DLinear has a standard deviation of 3.4 points and a mean offset of 1.8 points that is *shared* by all cells. The block null puts the L3 threshold at 9.2 points — 11× the iid threshold — because it carries three things the binomial does not: finite-sample quantile noise in $\hat{q}$, temporal dependence in the covered sequence, and the max over 672 groups. The gap between the two thresholds is the whole reason the audit needs a null band, and it is why we report the FDR share next to the max statistic rather than a count of ``significant cells''.

**What corrections do — and do not do.** Given a detected failure, does any off-the-shelf correction fix it? We test four corrections on the *same* forecasts, chosen to span different feedback signals: **ACI** (online, gain carried in the nominal level), **quantile tracking** and a **PI** rule (online, gain carried in each cell's own score scale — the P and P+I core of Conformal PID, Angelopoulos et al. 2023), and a **heteroscedasticity-aware normalized score** (post-hoc, using input-window volatility as an additional signal). The answer is more interesting than the one we expected, and it corrects our own earlier draft: a cell-relative gain drives the worst-cell gap to 0.002–0.009, but by Proposition 1 that only certifies the gain is defined in the right space, not that the interval is calibrated; the load-bearing evidence is the next two layers, where a *fast* cell-relative gain brings the band layer below the static reference band on 16/16 and closes the 384-window block layer to 0.014–0.034, at smaller mean width and a better Winkler score than static. Conditional coverage, as our ladder measures it, is attainable online. What is not attainable is an interval that is trustworthy *at a given time*: the gain needed to close the averages makes the half-width random-walk by a factor of 2.5–3 within a cell, and every column of the ladder — being an average over ≥200 windows — is blind to it. ACI, the method the literature uses, does not even close the level, and no gain fixes that: its gain lives in the nominal level rather than in the score, so a single γ is a different controller in every cell (Section 6.2).

**Wide and wrong.** The natural defense — "the intervals must have been too narrow" — is false in both directions. Per-cell oracle half-widths show static intervals 28–50% wider than oracle on the conservative series and 8–28% narrower on the drifting ones, while at the p90 of cells the oracle needs 1.1–1.6× the static width. Coverage failure is a *shape* error, not a budget error (Section 6.5).

**Contributions.**
1. **An audit instrument**, not just a study: a five-layer ladder with a shared-index block-bootstrap null band, dual max/FDR criteria, block-length selection by IACT, and a self-check suite that quantifies the criterion's own false-positive behavior — reusable on any (score, backbone, stream) triple.
2. **A 16-combination empirical map** of conditional coverage for modern time-series backbones, showing (i) the marginal-to-conditional gap is universal and grows with layer refinement; (ii) marginal direction (over- vs. under-coverage) is decoupled from conditional failure — over-conservative marginals do *not* protect the conditional layer; (iii) in high dimension (321–862 channels), the channel layer jumps from a minor term (gap ≤ 0.09) to the dominant failure mode (0.43–0.72).
3. **A five-method study of what corrections reach — and its cost.** On identical forecasts we show that ACI closes only the marginal layer and does not converge per cell at any of a twenty-fold gain sweep, for a measurable reason (its gain lives in α-space: 4.3–6.9% of q̂ per miss, with a 3.9–6.5× spread across cells), while a cell-relative quantile tracker drives the cell level's worst-cell gap to 0.002–0.009 — a parameterisation check rather than a finding, since by Proposition 1 any correct bounded gain makes it vanish — and, at a faster gain, brings the band and block layers too — at the price of a half-width that random-walks by 2.5–3× within a cell. The invariance is not "corrections relocate": it is that every layer the audit measures is an average over ≥200 windows, and the interval shipped for a given window is not (Section 6). This also retracts our own earlier single-method reading.
4. **A deployability study**: among selection keys computable before deployment, width and marginal-gap keys transfer to test behavior (100% and 89% positive rank-transfer), a width-stability key ranks candidates perfectly (+1.000) while carrying a ≈10% level bias, and conditional-gap keys do not transfer reliably at this scale — reinforcing that conditional health must be *audited*, not *selected for*; a gain-selection budget read off the tracking–stability frontier turns "which gain?" into a measured CV-versus-L4big exchange (Sections 7.1–7.2).

## 2 Related work

**Conformal prediction and the shape of its guarantee.** Split conformal prediction takes a nonconformity score on a held-out calibration set and returns the empirical ⌈(1−α)(n+1)⌉/n quantile as the interval half-width, giving P(Y ∈ C) ≥ 1−α in expectation over the calibration and test draws (Vovk et al. 1999, 2005; Angelopoulos & Bates 2023; Sesia & Favaro 2026). The guarantee is *marginal*: it says nothing about a subgroup, and nothing about a subgroup conditioned on a variable chosen after the fact, even though selection-conditional coverage can be recovered once the focal subgroup is fixed before the data are seen (Jin & Ren 2025). Barber, Candès, Ramdas & Tibshirani (2021) show that distribution-free *conditional* coverage is impossible to guarantee in a precise sense without assumptions on the conditional distribution, and Barber et al. (2023) bound the gap when exchangeability holds only approximately. Our closing thesis sits downstream of that impossibility: what we contribute is not a new theorem but a finite-sample measurement of how far the certifiable *aggregate* layers can be pushed by online correction, and at what cost to the object no aggregate certifies. On the score side, conformalized quantile regression (Romano et al. 2019) adapts the interval to x through a quantile-regression model. Our contribution is neither: we take the guarantee as given and ask how far it degrades as the conditioning set refines — and we measure that against a null distribution rather than against the nominal rate.

**Online and adaptive conformal inference for time series.** EnbPI (Xu & Xie 2021) wraps a bootstrap ensemble and reuses out-of-bag residuals, avoiding data splitting and giving approximately valid marginal coverage under strongly mixing errors. ACI (Gibbs & Candès 2022) updates the nominal level by α_{t+1} = α_t + γ(err_t − α), a scheme with long-run coverage guarantees under arbitrary change; its deterministic variant, DtACI (Gibbs & Candès 2024), removes the stochastic-update variance. Conformal PID (Angelopoulos, Candès & Tibshirani 2023) recasts these as proportional, integral and derivative control, with the gain placed in score space and a scorecaster as the D term. Recent variants adjust the update retrospectively (Jun & Ohn 2026), let ACI operate on confidence predictors rather than point predictors (Hallberg Szabadváry & Löfström 2026), and split the calibration stream for multi-step horizons (Yu et al. 2025; Schlembach et al. 2025); an industrial deployment reports conformal intervals under distribution shift (Zhang & Zhou 2025). A different line conditions the calibration set on the input rather than on past errors: ConForME (Zaffran et al. 2022) reweights calibration scores by the covariates through a monotone network, and HopCPT (Auer et al. 2023) retrieves past regimes through a modern Hopfield network. These methods differ in what they condition on — covariates, past errors, or both — and all of them report marginal coverage as the headline. We audit three of them (ACI, the proportional core of Conformal PID, and its P+I core) precisely because they are the members of the family that are post-hoc and need no auxiliary model beyond the point forecast, so any difference between them is a difference in parametrisation, not in information.

**Multivariate and channel-aware conformal prediction.** Copula-based procedures (Sun & Yu 2024), ellipsoidal sequential procedures (Xu, Jiang & Xie 2024), linear-complementarity regions (Cleaveland et al. 2024) and Euclidean-likelihood regions for multivariate responses (Gan & Liu 2025) build *joint* regions across the dimensions of a multivariate forecast, trading the simplicity of a box for the ability to capture cross-channel dependence. That is the complementary axis to ours. We hold the region shape fixed — per-cell box intervals, the default of every deployed pipeline we know of — and ask whether the *per-cell* coverage is uniform across cells once the marginal level has been set. Section 5 shows why the two questions are not interchangeable: joint coverage over hundreds of cells collapses geometrically for box intervals, and no per-cell scalar can repair it, whereas conditional per-cell failure can be repaired, but only at a measured cost to the interval actually shipped.

**Coverage diagnostics and evaluation.** Testing interval forecasts is an old problem in econometrics: Kupiec's proportion-of-failures test (Kupiec 1995) is the unconditional-coverage test, and Christoffersen's Markov and independence tests (Christoffersen 1998) are the conditional-coverage tests, both formulated for a single univariate sequence. Probabilistic-forecasting methodology (Gneiting & Katzfuss 2014) has long insisted that calibration and sharpness be assessed jointly rather than by one marginal number, and this paper's width analysis (Section 6.5) follows that tradition. What the applied literature usually reports, however, is a single coverage percentage per configuration; where finer structure is examined, it is examined on a handful of subgroups and without a null distribution that accounts for temporal dependence or for the number of groups tested. Two recent strands come closest: the exact sampling distribution of split-conformal coverage (Marques 2025), which characterises the aggregate rather than the conditional layers, and horizon-aware group-conditional audits (Zou et al. 2026), which shrink intervals after the fact without testing which layers fail; recent out-of-distribution work reports conformal performance for time-series classification rather than interval coverage (Nanopoulos & Buza 2025). The instrument here differs on four counts: (i) five nested layers, one of which — the volatility band — is defined *ex ante* from input-window volatility rather than *ex post* from realised error, so it is a deployment-time variable; (ii) a circular block bootstrap with resampling indices shared across all cells, which preserves cross-cell dependence, plus BH-FDR control (Politis & Romano 1992, 1994; Benjamini & Hochberg 1995); (iii) a block length selected from each configuration's fitted integrated autocorrelation time (Geyer 1992) rather than fixed a priori; and (iv) a four-scenario self-check that quantifies the criterion's own false-positive behavior, including the direction where it fails. To our knowledge no prior work reports, for a fixed set of forecasts, both which conditional layers fail and what a correction does to each of them at the price of the shipped interval.

## 3 Setup: the ladder as a data × backbone coordinate system

### 3.1 Protocol

**Data.** Four ET datasets (ETTh1, ETTh2, ETTm1, ETTm2; 7 channels each), Electricity (321 channels, UCI/TSLib preprocessing), Traffic Hourly (862 sensors, Monash/Godahewa et al. 2021, the same source as LSTNet/TSLib traffic). Standard chronological splits with a dedicated calibration segment (ETT: Informer-standard boundaries, ×4 for the minute-level series; Electricity and Traffic per TSLib boundaries; exact boundaries and MD5 checksums in the reproducibility appendix). No shuffling anywhere; the calibration segment precedes the test segment, so cal→test drift is part of the deployed reality we audit.

**Backbones.** DLinear (channel-independent ridge regression, closed form), PatchTST (channel-independent, RevIN instance normalization, seed 0, chronological early stopping), iTransformer (multivariate, channel-token attention). 16 dataset–backbone combinations at 95% nominal (ETT: 4×3; Electricity/Traffic: DLinear + iTransformer each). All conformalization is split (split-conformal) with score s = |y − ŷ|, calibrated at grain "cell (c,h)" — i.e., quantiles per (channel, horizon) cell — unless stated otherwise; we report the calibration grain alongside every cross-method comparison because per-horizon-calibrated methods (CQR/EnbPI family) mechanically fare differently at L3.

**Methods under audit.** Five corrections, all post-hoc on the *same* fitted backbone per combination (so every comparison below holds the forecasts fixed and varies only the interval rule):

1. **Static split conformal** — one quantile per (c,h) cell, frozen after calibration.
2. **ACI** (Gibbs & Candès) — α-space integral control: α_{t+1} = α_t + γ(err_t − α), quantile re-read from a 500-score calibration buffer; γ ∈ {0.01, 0.05, 0.2}.
3. **QT** — quantile tracking, the proportional core of Conformal PID (Angelopoulos, Candès & Tibshirani, NeurIPS 2023): q_t = q_{t−1} + η(err_{t−1} − α) with η = g·q̂_cell, i.e. a gain fixed *relative to each cell's own quantile*; g ∈ {0.01, 0.05, 0.2}.
4. **PI** — the same P term plus the paper's integral term in its small-argument (linearized) regime, Ī_t = (1/t)Σ(err_i − α), added as η·Ī_t. The paper's D term is a scorecaster that must be trained on auxiliary forecasts and would break the "predict once" budget, so we do **not** implement it and we do **not** call the method PID. The saturation in the paper's r_t(S) only engages after the integrator has already pinned the quantile at its clamp; we record that event explicitly and it never occurs here (windup rate 0.000 at every gain and combination), so the linearization is not the operating regime.
5. **A heteroscedasticity-aware normalized score** (Section 6.4).

ACI and QT carry the same nominal speed at the settings we compare: a γ = 0.01 update in α-space moves the quantile by 4.3–6.9% of q̂ per miss (measured, `online_gain_diagnostic.csv`), against QT's 5% at g = 0.05. They differ in *where the gain lives* — a single γ is a different controller in every cell, because the α↦q map depends on the cell's score distribution, whereas g is the same controller in every cell by construction. Section 6.2 shows this is what separates them.

The ladder also runs at 80%/90% nominal for sensitivity; we present 95%.

### 3.2 The ladder

For a nominal level 1−α, define for each group G in layer ℓ the coverage gap Δ(G) = (1−α) − coverage(G). Layers:

- **L0** — all test windows (marginal coverage).
- **L1** — groups = horizons.
- **L2** — groups = channels.
- **L3** — groups = (channel, horizon) cells.
- **L4** — groups = (channel, horizon, volatility band), where the band is assigned *ex ante* from input-window volatility; two disciplines: all groups with n ≥ 30, and **L4big** (n ≥ 200);
- **L4block** — worst contiguous 384-window block of a cell (introduced in Section 6.3 as a temporal-locality probe; a descriptive layer with no null band of its own — see Limitation 4).

Table 1 reports the static-95% grid (from `grid_summary_95.csv`).

**Table 1. Static split conformal at 95% nominal — coverage gap Δ by layer, 16 combinations.** Marg = L0 gap; L1/L2/L3 = worst-group gap at that layer; L4 = worst group with n≥30 (kept for morphology only — small groups mechanically amplify the max); **L4big = worst group with n≥200 — the layer all conditional judgments use**. All values are |coverage − 0.95| on the test segment. The groups the max is taken over are 33.6–71.4% of the (c,h,band) group space but carry 95.8–99.7% of all test units (`l4_group_coverage.csv`), so the max is a worst case over essentially all the data, not over a corner of it.

| Dataset | Backbone | Marg (L0) | L1 | L2 | L3 | L4 (n≥30) | **L4big (n≥200)** |
|---|---|---|---|---|---|---|---|
| ETTh1 | DLinear | 0.018 | 0.023 | 0.047 | 0.050 | 0.155 | **0.059** |
| ETTh1 | PatchTST | 0.020 | 0.025 | 0.049 | 0.052 | 0.335 | **0.070** |
| ETTh1 | iTransformer | 0.019 | 0.025 | 0.048 | 0.052 | 0.258 | **0.067** |
| ETTh2 | DLinear | 0.039 | 0.045 | 0.089 | 0.109 | 0.253 | **0.231** |
| ETTh2 | PatchTST | 0.032 | 0.040 | 0.072 | 0.090 | 0.306 | **0.225** |
| ETTh2 | iTransformer | 0.032 | 0.044 | 0.081 | 0.106 | 0.332 | **0.285** |
| ETTm1 | DLinear | 0.022 | 0.025 | 0.039 | 0.047 | 0.204 | **0.204** |
| ETTm1 | PatchTST | 0.015 | 0.020 | 0.045 | 0.053 | 0.204 | **0.204** |
| ETTm1 | iTransformer | 0.015 | 0.021 | 0.044 | 0.053 | 0.216 | **0.216** |
| ETTm2 | DLinear | 0.033 | 0.043 | 0.080 | 0.102 | 0.540 | **0.341** |
| ETTm2 | PatchTST | 0.028 | 0.035 | 0.064 | 0.075 | 0.360 | **0.297** |
| ETTm2 | iTransformer | 0.025 | 0.031 | 0.063 | 0.074 | 0.812 | **0.372** |
| Electricity | DLinear | 0.027 | 0.030 | 0.429 | 0.493 | 0.873 | **0.493** |
| Electricity | iTransformer | 0.025 | 0.029 | 0.757 | 0.775 | 0.912 | **0.775** |
| Traffic | DLinear | 0.029 | 0.036 | 0.717 | 0.753 | 0.806 | **0.802** |
| Traffic | iTransformer | 0.022 | 0.034 | 0.342 | 0.418 | 0.706 | **0.490** |

Three readings of Table 1, each stated with its scope:

**Two construction facts the L4 column depends on.** (i) *The band boundaries are pooled across channels.* The protocol takes the training-segment quantiles of the trailing-48 volatility after `ravel()`, so a band index is close to a monotone function of the channel's own scale — Spearman between a channel's mean volatility and its mean band index is +0.88 to +1.00 across the 12 combinations in `l4_group_coverage.csv`, and a typical cell occupies only 1–3 of the four bands. The L4 group is still a "(c,h,band)" object and every judgment compares it to its own cell, so the structure of the layer holds; but on Electricity, where the median cell clears n≥200 in a single band, L4big *coincides* with L3 by construction (0.493 = 0.493) and the high-dimensional reading must rest on L2/L3, not on L4. (ii) *This is not a relabeling of L2/L3.* Recomputing the layer with **per-channel** band boundaries — which removes the channel-scale confound entirely — moves the static L4big gap to 0.065 / 0.321 / 0.088 / 0.395 on ETTh1 / ETTh2 / ETTm1 / ETTm2 (vs 0.059 / 0.231 / 0.204 / 0.341 pooled; `l4_band_sensitivity.csv`). The layer is real: on three of the four ET series the per-channel caliber makes the worst band *worse*, and ETTm1 is the one case where it shrinks (0.204 → 0.088).

![Figure 1. Ladder morphology: worst-group coverage gap by layer for the 16 dataset–backbone combinations at 95% nominal (static split conformal). Lines are coloured by dataset and styled by backbone; the thick black line is the median across combinations. L4 (n≥30) documents mechanical small-group amplification; L4big (n≥200) is the layer all conditional judgments use.](latex/figures/fig1_ladder.png)

**Figure 1** plots the same grid as the ladder morphology.

**(R1) The gap grows monotonically with layer refinement — and L4 (n≥30) is mechanically inflated.** The max over more, smaller groups grows partly by construction: on ETTh1/DLinear the L4 = 0.155 jump is contributed entirely by groups with n as low as 39. This is why every conditional judgment in this paper uses **L4big**; L4 appears in Table 1 only to document the amplification, and Section 4.4 quantifies how much of each configuration's L4big gap survives at an information-adjusted granularity (n_eff sensitivity).

**(R2) Marginal direction does not predict conditional failure.** ETTh1/ETTm1 are marginally *conservative* (0.965–0.972); ETTh2/ETTm2 are marginally *under-covering* (0.911–0.925). Yet conditional failure at L3/L4big is detected (Section 4) across both regimes — over-conservative marginals provide no protection at the conditional layer. "Marginal looks fine" is exactly the inference the audit exists to block.

**(R3) The layer structure is a joint property of data × backbone, not of data alone.** Same dataset (ETTm2), same layer (L4big), same correction family: the residual worst-group gap after scale correction is 0.341 / 0.142 / 0.134 across the three backbones (Section 6.4) — a 2.4× spread. We therefore state every conditional result in (layer × dataset × backbone) coordinates, matching the 16-combination grid, rather than in dataset-level generalities. Consistently, backbone effects on *which* cell is worst do not translate into a consistent backbone effect on *repairability*: iTransformer is worse than DLinear on Electricity's conditional layer and better on Traffic's; the only backbone-stable statement is that conditional failure is universal (Section 5).

### 3.3 n_eff sensitivity: how much of the worst-group gap is small-sample amplification?

The L4big discipline (n≥200) already controls group size, but group size in *windows* is not group size in *information* when the covered/uncovered sequence is autocorrelated. We recompute an information-adjusted granularity **L4eff**: per-cell effective sample sizes n_eff(c,h) = windows / IACT(c,h) (Geyer initial-positive estimator on the test covered-indicator sequence, computed *per cell* — the per-cell IACT median on Electricity spans 39–856, so a dataset-level median would overstate n_eff by up to 21×), and take the worst group among groups with n_eff ≥ 5. L4eff is a strict subset statistic of L4big (max over fewer objects), so it can only be used as a **sensitivity probe of mechanical amplification**, never to certify a configuration "in-band" against an L4big null band (its true null band is lower; a max that is in-band at L4big can flip out-of-band at L4eff). Findings, reported as sensitivity only:

- On ETTh2 and Electricity, L4eff ≈ L4big (amplification ≈ 0): the failure lives entirely in large groups.
- On ETTm2/DLinear, L4big 0.341 → L4eff 0.225 (≈ 1/3 of the gap is amplification); on ETTm1, 0.204–0.216 → 0.099–0.147 (≈ 1/2).
- ETTm2/DLinear is the one genuinely criterion-borderline case: at block 384 its L4big max exceeds the null band 1.5×, while its L4eff value 0.225 falls *between* the block-48 (0.187) and block-384 (0.234) null bands — the verdict flips with the criterion. We flag it as **block-level borderline** in every downstream table and never use it as headline evidence.
- Counterexample kept for honesty: on Traffic/iTransformer, L4eff (0.579) *exceeds* L4big (0.490) — the n_eff threshold admits low-window groups whose max is higher; n_eff is a reweighting of "group size" from nominal to information units, not a monotone refinement.

## 4 Significance machinery: null band, dual criteria, self-check

### 4.1 Null distribution

H0: the method is correct and scores are exchangeable in the deployed sense. For each (c,h) cell we resample test-length sequences of calibration scores by **circular block bootstrap**, compute covered = score ≤ q̂, and — critically — use the **same (M, N) resampling indices for all cells**, so cross-cell dependence survives the bootstrap instead of being laundered per-cell (an earlier per-cell version was over-wide exactly because it reused shared noise as if independent; ETTm1 flips from in-band to out-of-band under the corrected shared-index band). Group gaps Δ_k are computed on the shared group structure; per-group p-values are **group-mean-centered** to remove the L0 (cal→test global shift) component and finite-sample quantile bias, then BH-FDR at 0.05 counts significant groups. M = 500 (ETT) / 200 (high-dim).

### 4.2 Block length is a statistical premise, and we select it, not assume it

The null band's validity depends on the block length capturing test-stream persistence. We fit IACT per (c,h) cell (Geyer initial-positive) on both calibration and test covered sequences. Block 48 is conservative-only for ETTh1 (cal IACT ≈ 44–46, test 12–14); for ETTh2/ETTm1/ETTm2/Electricity/Traffic, test-segment IACT p95 exceeds 48 — so **all verdicts below are stated at block 384 (= 4× the 96-step forecast horizon, covering all p95), with block 48/96 as sensitivity**. The danger direction is real and measured: a self-check with test streams bootstrapped at block 384 against a block-48 null inflates FWER to 0.20 (worst replicate: 38% false rejections at L3).

### 4.3 Self-check: the criterion auditing itself

Synthetic data on the real ETTh1 group structure, coverage correct by construction (`fdr_selfcheck.csv`): (A) independent bootstrap replicas of the null mechanism → 0 rejections, FWER 0; (B) iid test resampling from each cell's own calibration pool → 0 rejections (band conservative for iid truth, no false alarms); (C) 30% of cells injected with ×1.5 residual inflation → recall ≈ 74% at L3, ≈ 65% at L4big; (D) the dangerous direction above → FWER 0.20. The criterion has power and is honest about its own failure mode; the operational rule — *choose the block length from the deployment segment's persistence* — is what the IACT table operationalizes.

### 4.4 The verdict: dual criteria, block 384 as primary

**Table 2. Null-band verdicts at block 384 (primary criterion), 95% level, 16 combinations.** For each layer: obs = worst-group gap, q95 = null-band 95th percentile; "out" = obs > q95 (max criterion). FDR = share of groups rejecting H0 at BH-FDR 0.05. Blocks = test windows per cell ÷ block length (2,689/11,329/4,669/1,661 windows for ETTh/ETTm/Electricity/Traffic). Traffic's short stream (4.3 blocks) carries the parallel-criterion caveat of the last bullet. From `null_band_robust.csv`.

| Combination | Blocks | L3 obs/q95 | L3 verdict | L4big obs/q95 | L4big verdict | FDR L3 | FDR L4big |
|---|---|---|---|---|---|---|---|
| ETTh1 / DLinear | 7.0 | 0.050/0.092 | in | 0.059/0.165 | in | 44% | 11% |
| ETTh1 / PatchTST | 7.0 | 0.051/0.097 | in | 0.070/0.165 | in | 44% | **0%** |
| ETTh1 / iTransformer | 7.0 | 0.052/0.097 | in | 0.067/0.161 | in | 52% | 23% |
| ETTh2 / DLinear | 7.0 | 0.109/0.071 | **out (1.5×)** | 0.231/0.128 | **out (1.8×)** | 53% | 35% |
| ETTh2 / PatchTST | 7.0 | 0.090/0.072 | **out** | 0.225/0.147 | **out** | 54% | 32% |
| ETTh2 / iTransformer | 7.0 | 0.106/0.071 | **out (1.5×)** | 0.285/0.167 | **out (1.7×)** | 44% | 32% |
| ETTm1 / DLinear | 29.5 | 0.047/0.051 | in | 0.204/0.184 | edge (1.1×) | 50% | 41% |
| ETTm1 / PatchTST | 29.5 | 0.053/0.044 | edge | 0.204/0.197 | edge (1.04×) | 66% | 57% |
| ETTm1 / iTransformer | 29.5 | 0.053/0.041 | **out (1.3×)** | 0.216/0.188 | edge (1.1×) | 65% | 63% |
| ETTm2 / DLinear | 29.5 | 0.102/0.042 | **out (2.4×)** | 0.341/0.234 | **out (1.5×)** | 69% | 51% |
| ETTm2 / PatchTST | 29.5 | 0.075/0.043 | **out (1.7×)** | 0.297/0.207 | **out (1.4×)** | 75% | 55% |
| ETTm2 / iTransformer | 29.5 | 0.074/0.042 | **out (1.8×)** | 0.372/0.211 | **out (1.8×)** | 76% | 53% |
| Electricity / DLinear | 12.2 | 0.492/0.067 | **out (7.3×)** | 0.492/0.169 | **out (2.9×)** | 53% | 50% |
| Electricity / iTransformer | 12.2 | 0.775/0.064 | **out (12×)** | 0.775/0.176 | **out (4.4×)** | 54% | 51% |
| Traffic / DLinear | 4.3 | 0.752/0.122 | **out (6.2×)** | 0.801/0.251 | **out (3.2×)** | 46% | 25% |
| Traffic / iTransformer | 4.3 | 0.418/0.130 | **out (3.2×)** | 0.490/0.250 | **out (2.2×)** | 45% | 26% |

![Figure 2. The 16-combination grid at the L4big layer (95% nominal, static), overlaying the null-band verdicts of Table 2. Bars are the observed worst-group gap; the horizontal tick on each bar is the block-384 null-band q95 (red: outside the band, blue: inside).](latex/figures/fig3_grid_L4big.png)

Reading Table 2 and **Figure 2**, with the criteria's division of labor made explicit:

- **Max criterion (conservative, headline-compatible).** At block 384: **L3 out-of-band in 12/16** (all three ETTh1 backbones and ETTm1/DLinear in-band; ETTm1/PatchTST edge), **L4big out-of-band in 13/16** (ETTm1's three backbones at 1.04–1.15× = edge). The under-covering quartet (ETTh2/ETTm2/Electricity/Traffic — the drifting datasets) survives the 384-window block (8× the 48-window sensitivity block) everywhere, on both layers and all backbones. ETTh1's conditional failure is **FDR-supported only and decays with block length** (block 48: L3 FDR 80–89%; block 384: 44–52%, still 9–10× nominal — but L4big FDR drops to 0–23% and max falls in-band everywhere). ETTh1 is therefore *never* used as headline evidence; its role is the Section-1 monitoring argument, where 44% at block 384 suffices.
- **FDR criterion (the max statistic's complement).** Across all 16 combinations at block 384, **44–76% of (c,h) groups and 0–63% of L4big groups** reject H0 at FDR 0.05 (the L4big lower endpoint 0% is the ETTh1 decay). Where the max statistic is deaf to diffuse fine structure, the FDR statistic shows the fine structure is real; where FDR decays (ETTh1), the max criterion's conservatism is what keeps the audit honest. Neither criterion alone carries the verdict; Table 2 is their conjunction.
- **Block-48 sensitivity.** At block 48 the same table shifts toward more rejections (e.g., ETTh1 L3 FDR 80–89%; ETTm1 L3 max out-of-band); block 96 is intermediate. We report block 384 as primary precisely because it is the *hardest* criterion we can defend for these streams.
- **Traffic's short stream.** Traffic is the one configuration family where the primary block length leaves few replicates: 1,661 test windows = 4.3 blocks of 384. Re-running its null band at block 192 (8.7 blocks) leaves every verdict unchanged — L3 out at 7.8× (DLinear) and 3.8× (iTransformer), L4big out at 3.7× and 2.1×, FDR 50%/31% — so the two Traffic rows hold under the parallel criterion, not the primary one alone.
- **What centring buys, and what it costs.** p-values are computed against group-mean-centred calibration draws, so the test rejects *relative* structure: a uniform shift of coverage common to all groups is absorbed by the centring, not flagged. This is exactly why ETTh1 can show 44–52% of cells FDR-significant while its worst large group sits in band — its failure is diffuse misalignment between cells, not a level offset — and why the audit is not silently penalising the level that the marginal statistic already watches. A test on uncentred gaps would flag every conservative stream's uniform offset as conditional failure, which is the inference Section 1 exists to block.

## 5 High dimension: the ladder's clearest stage

Two datasets push the audit past the 7-channel ET regime: Electricity (321 channels) and Traffic (862 sensors), each with DLinear and iTransformer.

**The channel layer jumps from minor to dominant.** On the ETT datasets, L2 gaps are 0.039–0.089 — a secondary term. On Electricity, L2 = 0.429 (DLinear) / 0.757 (iTransformer); on Traffic, L2 = 0.717 (DLinear). With hundreds of channels, channel heterogeneity becomes the *primary* conditional failure mode, visible even in the max statistic at every block length (Table 2: L3 out-of-band 3.2–12×).

**High dimension is where the max criterion stops needing the FDR criterion.** On ETTh1, the conditional failure needed the FDR lens to be seen at all. On Electricity and Traffic, the null-band ratios are 3–14× — unambiguous at the max criterion itself. High dimension is not the ladder's failure scenario; it is its cleanest demonstration.

**Marginal coverage still looks fine.** Electricity: marg 0.923/0.925; Traffic: 0.929/0.928. Traffic is the study's sharpest monitoring-visibility datapoint: marginal under-coverage of only −2.1 pt (well inside typical monitoring tolerance) on top of conditional gaps of 0.72–0.81.

**Backbone effects flip; cross-backbone universality does not.** iTransformer — a multivariate backbone with better point accuracy on Traffic (RMSE 0.0306 vs. DLinear's 0.0358; the ordering is seed-stable, Section 8, item 11) — has a *lighter* conditional layer there (L4big 0.490 vs. 0.802) yet a *heavier* one on Electricity (0.775 vs. 0.493). Better point forecasts do not buy conditional coverage (Traffic/iTransformer: marginal 0.928, L4big 0.490, L4big out-of-band 2.2×, FDR 26%); and since the backbone effect's *direction* flips across datasets, the stable conclusion is that conditional failure is backbone-universal, not any capacity ranking. (A clean capacity attribution would require same-architecture ±channel-mixing ablations; we leave it as a limitation.)

**Not one bad channel.** Excluding Electricity's most anomalous sensor (MT_057, an electricity meter whose zero-reading periods misalign between calibration and test — iTransformer drops to 0.193 coverage there), both backbones' channel-level profiles stay at L2 0.282/0.275 — 9.1× and 8.9× the null band (0.031), against 0.429/0.757 before the exclusion — and 12–16 channels still show gaps > 0.1. The high-dimensional failure is broad and cross-backbone, not a single-channel artifact.

![Figure 3. Failure map in null-band-normalized coordinates: x = L2 obs/q95, y = L4big obs/q95 (block-48 null band), 16 combinations; inset zooms the ETT cluster. ETTh1 is the only cluster inside the L4big band; its cross-sectional axis sits at x = 1.18–1.22, marginally outside at block 48 but inside at the block-384 primary criterion. Electricity and Traffic combinations occupy the far right — cross-sectional failure dominates — while ETT-series combinations drift upward-left relative to them (time-coupled failure relatively larger).](latex/figures/fig5_failure_map.png)

**Figure 3** locates all 16 combinations on two null-band-normalized axes (L2 obs/q95 horizontal, L4big obs/q95 vertical). The ETTh1 cluster is the only one inside the L4big band (ratios 0.49–0.56); on the cross-sectional axis it sits at 1.18–1.22 at block 48 — marginally outside — but inside at the block-384 primary criterion. ETTm1 is outside on both axes (2.0, 1.3–1.5); Electricity-iTransformer (24.5, 5.3), Traffic-DLinear (16.5, 3.9), Electricity-DLinear (14.1, 3.3) and Traffic-iTransformer (6.5, 2.2) fail on both dimensions with a dominant cross-sectional component, while the ETT series drift toward the upper-left — relatively more time-coupled.

**Joint coverage.** Under channel-independent backbones, joint coverage over all cells tends to zero as a geometric consequence of cellwise box intervals; a multivariate backbone (iTransformer) does not change this (static-95 ETT joint coverage 0.024–0.154, and exactly 0 on Electricity and Traffic for every method; ladder `joint` column). We report this as background arithmetic, not a finding, and it plays no role in any judgment.

## 6 Corrections × failure types: what each repair can see

### 6.1 Three online controllers, sixteen combinations: the level is reachable

All three online rules see exactly one signal — the realised coverage error err_t of the previous window — and all three are post-hoc on the *same* fitted backbone, so a difference between them is a difference in how the gain is parametrised, never in what they are allowed to see. Table 3 reports, for all 16 combinations, the marginal gap (L0), the cell-level gap (L3, the worst (c,h) cell) and the finest-layer gap (L4big, the worst (c,h,band) group), for static split conformal, ACI(γ=0.01), quantile tracking at g=0.05 and PI at g=0.05.

**Table 3. Correction × layer at 95% nominal, all 16 combinations.** Each cell is **marginal gap (L0) / worst-cell gap (L3) / worst-group gap (L4big)**, all |coverage − 0.95| on the test segment. ACI at its primary γ=0.01; QT and PI at the middle of the swept gain grid, g=0.05; the full gain grid and the 80%/90% levels are in the released ladders. All five methods share one fitted backbone per combination; v2 is reported separately in Table 5.

| Combination | static | ACI $\gamma{=}0.01$ | QT $g{=}0.05$ | PI $g{=}0.05$ |
|---|---|---|---|---|
| ETTh1 / DLinear | 0.968 / 0.050 / 0.059 | 0.937 / 0.149 / 0.148 | 0.953 / 0.007 / 0.049 | 0.951 / 0.004 / 0.046 |
| ETTh1 / PatchTST | 0.970 / 0.051 / 0.070 | 0.938 / 0.189 / 0.184 | 0.953 / 0.008 / 0.054 | 0.951 / 0.004 / 0.051 |
| ETTh1 / iTransformer | 0.969 / 0.052 / 0.067 | 0.940 / 0.160 / 0.158 | 0.953 / 0.008 / 0.049 | 0.951 / 0.005 / 0.046 |
| ETTh2 / DLinear | 0.911 / 0.109 / 0.231 | 0.940 / 0.053 / 0.096 | 0.947 / 0.009 / 0.059 | 0.948 / 0.007 / 0.059 |
| ETTh2 / PatchTST | 0.918 / 0.090 / 0.225 | 0.935 / 0.088 / 0.092 | 0.948 / 0.009 / 0.068 | 0.947 / 0.007 / 0.068 |
| ETTh2 / iTransformer | 0.918 / 0.106 / 0.285 | 0.937 / 0.077 / 0.095 | 0.948 / 0.009 / 0.065 | 0.948 / 0.007 / 0.071 |
| ETTm1 / DLinear | 0.972 / 0.047 / 0.204 | 0.919 / 0.183 / 0.372 | 0.951 / 0.002 / 0.149 | 0.950 / 0.002 / 0.140 |
| ETTm1 / PatchTST | 0.965 / 0.053 / 0.204 | 0.913 / 0.169 / 0.311 | 0.951 / 0.002 / 0.143 | 0.950 / 0.002 / 0.137 |
| ETTm1 / iTransformer | 0.965 / 0.053 / 0.216 | 0.918 / 0.160 / 0.385 | 0.950 / 0.002 / 0.149 | 0.950 / 0.002 / 0.137 |
| ETTm2 / DLinear | 0.917 / 0.102 / 0.341 | 0.940 / 0.050 / 0.068 | 0.951 / 0.003 / 0.052 | 0.951 / 0.002 / 0.048 |
| ETTm2 / PatchTST | 0.922 / 0.075 / 0.297 | 0.939 / 0.051 / 0.104 | 0.951 / 0.005 / 0.055 | 0.951 / 0.003 / 0.055 |
| ETTm2 / iTransformer | 0.925 / 0.074 / 0.372 | 0.939 / 0.044 / 0.129 | 0.952 / 0.007 / 0.051 | 0.951 / 0.003 / 0.051 |
| Electricity / DLinear | 0.923 / 0.492 / 0.492 | 0.939 / 0.432 / 0.432 | 0.947 / 0.022 / 0.141 | 0.948 / 0.020 / 0.143 |
| Electricity / iTransformer | 0.925 / 0.775 / 0.775 | 0.938 / 0.750 / 0.750 | 0.947 / 0.150 / 0.186 | 0.947 / 0.138 / 0.176 |
| Traffic / DLinear | 0.929 / 0.752 / 0.801 | 0.948 / 0.740 / 0.740 | 0.948 / 0.061 / 0.219 | 0.951 / 0.040 / 0.212 |
| Traffic / iTransformer | 0.928 / 0.418 / 0.490 | 0.947 / 0.334 / 0.397 | 0.947 / 0.052 / 0.215 | 0.949 / 0.043 / 0.205 |

Two things happen across the three online rules — and the second is what separates them:

- **The marginal layer closes — and only QT and PI close it cleanly.** Coverages of 0.911–0.972 across the twelve ETT combinations come out at 0.947–0.953 (QT) and 0.947–0.951 (PI), i.e. within 0.3 points of nominal everywhere. ACI lands in 0.913–0.940: it repairs the under-covering series (ETTh2 0.911 → 0.940) but **overshoots the conservative ones** (ETTh1 0.968 → 0.937; ETTm1 0.965–0.972 → 0.913–0.919), turning a conservative marginal into an under-covering one by 3–6 points. Section 6.2 shows this is not a tuning artefact.
- **The cell level closes only if the gain is cell-relative.** QT and PI drive the worst (c,h) cell to within 0.2–0.9 points of nominal on every ETT combination (L3 0.0016–0.0091) and the *spread* of cell coverages to a standard deviation of 0.0005–0.0040 — nine to seventy-seven times tighter than static's own 0.022–0.045 (per-cell coverage s.d. in the released `*_ladder.csv` files). ACI does not: on ETTh1 its L3 *rises* from 0.050 to 0.149 and its cell-coverage s.d. from 0.034 to 0.046; on ETTm2 it improves to 0.050/0.012. The difference is not which layer the rule sees — all three see the cell — it is whether the gain means the same thing in every cell. One caution before this is read as a finding: L3 is the integrator's own remainder, and Proposition 1 makes the reason precise — L3 → 0 certifies that the gain is defined in the right space, not that the interval is conditionally calibrated. The evidence that is not built into the controller is the band and block layers below, which no online rule conditions on.

**Proposition 1 (integrator remainder).** *Let a per-cell quantile tracker update as q_t = q_{t−1} + η_t·(err_t − α) with η_t ≥ η_min > 0 and q_t confined to [q_min, q_max]. Then over a test stream of length T,*
*|coverage_T − (1−α)| ≤ (q_max − q_min) / (T·η_min).*
*For the cell-relative constant gain η_t = g·q̂ and the [q̂/C, C·q̂] clamp used here (C = 20), this reads |coverage_T − (1−α)| ≤ (C − 1/C)/(gT) — i.e. whole-stream per-cell coverage converges at rate O(1/(gT)) for any bounded gain, independently of the data, the backbone and the score.*

*Proof.* Summing the recursion gives q_T − q_0 = Σ_t η_t(err_t − α). Since η_t ≥ η_min, |Σ_t η_t(err_t − α)| ≥ η_min·|Σ_t(err_t − α)| = η_min·T·|miscoverage − α|; since q_T, q_0 ∈ [q_min, q_max], the left side is at most q_max − q_min. Dividing gives the bound. ∎

Two consequences. First, *no* correct integrator can fail the whole-stream cell audit — so an L3 that closes is necessary for a sane controller but not evidence of conditional calibration, and a paper that reports only L3-to-nominal has reported nothing. Second, the rate is quantitative: with the clamp of the released code (q̂/20 to 20q̂, so q_max − q_min = (C − 1/C)q̂ = 19.95 q̂), at T = 2,689 windows and g = 0.20 the bound is 19.95/(0.20·2689) ≈ 3.7 points, loose but not vacuous; the observed L3 of 0.002–0.009 is far tighter because the tracker is also correcting the level, not merely integrating a fixed bias. This is the audit's cleanest load-bearing statement about its own instrument, and it is why every conditional claim in this section rests on L4big and L4block.

So "the worst cell does not move under correction" is not a property of online conformal inference. With a cell-relative gain the worst *cell* moves to nominal on every combination we ran, including the high-dimensional ones (Electricity/DLinear L3 0.4925 → 0.0217) — with three informative exceptions that bound the claim: Traffic/DLinear (L3 0.752 → 0.061 at g=0.05, 0.019 at g=0.20), Traffic/iTransformer (0.418 → 0.052/0.037) and Electricity/iTransformer (0.775 → 0.150/0.124). These are five- to forty-fold improvements that are not convergence, and they share a property: a cell population heterogeneous enough — 862 channels × 96 horizons, or 321 channels under a multivariate backbone — that a single gain cannot equalise it. A cell-relative gain is necessary and not sufficient, and this is where the limit of the whole family is visible. Section 6.3 shows that a fast enough gain moves the two layers below it as well. What does not move is the single interval a deployment ships, and Section 6.3 measures that too.

### 6.2 Why ACI stops at the marginal — and it is not a tuning problem

A γ in α-space is not a gain in score space: the quantile responds to an α update through the cell's own calibration distribution, so the loop gain is a property of the cell. Measured on the calibration segment (`online_gain_diagnostic.csv`), one γ=0.01 update moves the quantile by 4.35–6.89% of the cell's own q̂ at the median cell — comparable to QT's 5% at g=0.05 — but the p10–p90 range spans 3.9–6.5× across cells, i.e. a single γ is a four-fold faster controller in one cell than in its neighbour, and the α↦q map is convex (widening slope / narrowing slope 1.00–1.48), which biases the limit cycle. A twenty-fold γ sweep on ETTh1 (0.0005, 0.001, 0.002, 0.005, 0.01) leaves the per-cell picture untouched — L3 0.153 / 0.145 / 0.141 / 0.143 / 0.149, cell s.d. 0.051 / 0.049 / 0.046 / 0.045 / 0.046 — while the slowest setting lands exactly on the marginal target (0.9501). ACI delivers what it guarantees: long-run *marginal* coverage. The per-cell spread is not part of that guarantee and is not delivered. QT's gain is g·q̂_cell, identical in every cell by construction (spread 1.0), and it converges.

This corrects a reading we carried into earlier drafts: we had described ACI's ETTh1 degradation as "the temporal repair overshoots on conservative streams". It does overshoot, but the overshoot is a property of the parametrisation, not of temporal repair — a differently parametrised temporal repair does not overshoot at all, it converges, and it does so with a *smaller* width (ETTh1 10.28 → 9.35, −9%; ETTm1 8.64 → 7.72, −11%).

The bipartite mechanism is still visible against a *real* (not synthetic) drift: amplifying test-segment forecast errors around their pre-deployment mean by factor k ∈ {1.5, 2, 3} on ETTh1/DLinear degrades static marginal coverage 0.968 → 0.927 → 0.881 → 0.778. At k=3, ACI repairs part of the marginal failure (0.815) and substantially improves efficiency (Winkler 70.7 → 52.0) but remains 13.5 points under-covering and *worse* than static at L4big (0.636 vs. 0.380): the injected drift is a pure level effect, and the temporal controller that cannot converge on the level leaves it where it is (**Figure 4**).

![Figure 4. Real variance-drift probe on ETTh1/DLinear, abrupt injection (amplification factor k ∈ {1, 1.5, 2, 3} around the pre-deployment mean; k = 1 is the undrifted baseline): panels give marginal coverage, the L4big worst-group gap, and the Winkler score. ACI recovers part of the marginal loss at severe drift and improves Winkler efficiency, but L4big worsens relative to static at every k — the repair moves only the component it can converge on.](latex/figures/fig4_var_drift.png)


### 6.3 How far a cell-relative gain reaches — and what it costs

The cell level is not the bottom of the ladder. Two questions follow, and both have answers that surprised us.

**How far down does it reach?** All the way, if the gain is fast enough. The band layer (L4big) and a purely temporal layer we did not previously measure — the worst contiguous **384-window block** of each cell (L4block, the same block length the audit's null band uses as its primary premise) — both fall under a cell-relative tracker. Table 4 gives the three ETT series at two gains.

**Table 4. How far a cell-relative gain reaches, and what it costs (95%, DLinear).** L3 = worst whole-stream cell; L4block = worst 384-window block of a cell; L4big = worst (c,h,band) group; width CV = coefficient of variation of the half-width over the test stream, median over cells; p99/p50 = 99th/50th percentile of the half-width within a cell; Winkler in the row's native units.

| Series | Method | L3 | L4block | L4big | Width | Winkler | width CV | p99/p50 |
|---|---|---|---|---|---|---|---|---|
| ETTh1 | static | 0.050 | 0.109 | 0.059 | 10.28 | 14.14 | 0 (fixed) | 1.00 |
| ETTh1 | ACI γ=0.01 | 0.149 | 0.299 | 0.149 | 9.19 | 12.22 | — | — |
| ETTh1 | QT g=0.05 | 0.007 | 0.040 | 0.049 | 9.35 | 11.98 | 0.32 | 1.82 |
| ETTh1 | QT g=0.20 | 0.002 | 0.014 | 0.035 | 8.90 | 10.95 | 0.42 | 2.50 |
| ETTm1 | static | 0.047 | 0.182 | 0.204 | 8.64 | 11.85 | 0 (fixed) | 1.00 |
| ETTm1 | ACI γ=0.01 | 0.183 | 0.497 | 0.372 | 6.24 | 9.18 | — | — |
| ETTm1 | QT g=0.05 | 0.002 | 0.091 | 0.149 | 7.72 | 9.74 | 0.40 | 2.37 |
| ETTm1 | QT g=0.20 | 0.001 | 0.029 | 0.072 | 6.40 | 7.37 | 0.51 | 2.94 |
| ETTm2 | static | 0.102 | 0.656 | 0.341 | 10.29 | 18.94 | 0 (fixed) | 1.00 |
| ETTm2 | ACI γ=0.01 | 0.050 | 0.299 | 0.068 | 10.31 | 13.42 | — | — |
| ETTm2 | QT g=0.05 | 0.003 | 0.093 | 0.052 | 11.00 | 13.20 | 0.39 | 2.16 |
| ETTm2 | QT g=0.20 | 0.004 | 0.034 | 0.041 | 9.59 | 11.05 | 0.46 | 2.62 |

Four conclusions, in decreasing order of how much we liked them:

1. **The layers the controller does not target fall too — and they, not L3, carry the claim.** Because L3 is the integrator's own remainder (Section 6.1), the reachability evidence must come from the band and block layers, which no online rule conditions on. At g=0.20 a cell-relative tracker brings L4big **below the static reference band** — the block-384 band of Section 4.4, used here as a reference and not a test, since Limitation 1 applies to every comparison in this section — on **all sixteen combinations**: ETT 0.032–0.082 (bands 0.128–0.234), Electricity 0.095/0.124 (band 0.176), Traffic 0.134/0.188 (band 0.250), with L4block ≤ 0.034 at block 384 on the three series where that layer was computed. (L3 lands at 0.001–0.019 on fourteen of the sixteen, Traffic/iTransformer 0.037, Electricity/iTransformer 0.124 — reported as a parameterisation check, not as evidence.) On the twelve ETT combinations this comes at a *smaller* mean width than static (−1.6% to −25.9%) with a better Winkler score everywhere (−22.6% to −43.0%; ETTh1 10.28→8.90 and 14.14→10.95; ETTm1 8.64→6.40 and 11.85→7.37; ETTm2 10.29→9.59 and 18.94→11.05). On Electricity and Traffic the mean width is 16–19% *larger* than static while Winkler still improves (Electricity/DLinear 2188.7→1618.3; Traffic/DLinear 0.22→0.20): those are the configurations where being right in the tail costs width, and that is the trade an adaptive interval is supposed to make. The conditional failure documented in Section 4.4 is therefore not an unattainable ideal; it is a reachable target, and the earlier version of this study was wrong to describe it as immobile. What was immobile was ACI.
2. **But every statistic in the ladder is an average over ≥200 windows, and a controller that pins an average will pass all of them.** The gain needed to do this is large, and a large gain turns the half-width into a random walk: at g=0.20 the within-cell coefficient of variation of the half-width is 0.42–0.51 and the p99/p50 ratio is 2.5–2.9, with p1/p50 at 0.20–0.37 — the width the interval promises in a given window ranges from about a fifth to three times the cell's median. The coverage *average* is right at every scale this audit can measure; what no statistic a pipeline currently monitors reports is the width promised for the next window, and no column of Tables 1–3 can see that, because all of them average.
3. **Among constant gains, the dial has no stable end — and a decaying gain only redraws the frontier, it does not remove it.** On ETTh1 and ETTm1, slowing the gain from g=0.20 to g=0.05 makes the conditional gaps 2–3× larger while the width CV is still 0.32–0.40 and p99/p50 still 1.8–2.4 (on ETTm2 the L3 remainder is flat in g, as the O(1/(gT)) reading predicts, but the band and block gaps still grow). We then swept decaying gains, η_t = η_0·t^{−β} (β ∈ {0.3, 0.5}, replayed on all 16 combinations; `decay_front.csv`; cf. decaying-step-size controllers Angelopoulos, Barber & Bates 2024, and the regret-based experts of Bhatnagar et al. 2023): the stability gain is real — median within-cell width CV falls 0.46 → 0.27 → 0.15 across the ETT combinations (p99/p50 2.57 → 1.61 → 1.29) — but every point of it is paid in conditional gap, and the payment is monotone: median L4big rises 0.041 → 0.081 → 0.151 and median L4block96 rises 0.13 → 0.46 → 0.71 (static: 0.64). At β = 0.5 the tracker is nearly static again (L4block96 0.71 vs. static 0.64), with the width merely jittering around the static value instead of holding it. Tracking and stability cannot be jointly optimised from this signal family: any controller that keeps the coverage averages right must move, and any controller that stops moving loses the conditional layers — first the finest, then the coarsest. We report the frontier rather than a chosen point (**Figure 5**). This is also where the decaying-step-size literature lands: Angelopoulos, Barber & Bates (2024) show that when the distribution is stable, a decaying step size keeps coverage close to nominal *at every time point*, not merely on average; under drift, the same stabilising move is what we measure as a purchase — decaying the gain shrinks width variability only by widening the conditional gap. The two are consistent: pointwise stability is cheap when the target is stationary and expensive when it is not.

![Figure 5. The tracking–stability frontier: each grey line is one ETT combination traced through four operating points in (within-cell width CV, worst-group gap L4big) space — static, then decaying gains β=0.5/0.3, then constant gains g=0.05/0.20; the bold red line is the median frontier. Every line moves down-right, so the direction of the trade is universal, while its slope (the price of stability) varies by a factor of 3–5 across combinations; static sits at CV = 0 with the worst conditional gap.](latex/figures/fig6_frontier.png)

4. **And "every scale we can measure" has a floor.** The 96-window block layer — 96 contiguous forecast windows, i.e. one horizon of start times and about two horizons of target span under the stride-1 protocol — is the finest granularity we ran: static fails it badly (median 0.64, max 0.95 across the ETT combinations) and the fast tracker cuts it by 3.4–6.4× on the ETT series (0.10–0.15) — but no reference band exists at that scale, and on Electricity and Traffic even the fast tracker sits at 0.29–0.78. Below the audit's primary granularity, coverage improves relatively and is certified by no one; what *is* certified, everywhere we can compute a band, is the object we keep returning to.

The level/shape vocabulary is still what separates the two families. Writing L3 = max_{c,h}|cov_cell − (1−α)| for the **level** and L4shape = max_{c,h,b}|cov_group − cov_cell| for the **shape** (then L4big ≤ L3 + L4shape), static's finest-layer gap on the two stationary series is nearly all shape (ETTh1 0.040 of 0.059; ETTm1 0.196 of 0.204), and a slow tracker leaves that shape almost exactly where it was (ETTh1 0.040→0.046; ETTm1 0.196→0.147 while L3→0.002). It is the *fast* tracker that eats into shape, and it does so by chasing the band within the cell rather than by knowing what a band is. So shape is not a coordinate that online feedback cannot span — it is a coordinate that online feedback spans *only by becoming fast enough to follow it in time*, which is the same statement as (2): what a controller cannot do is be both fast and stable.

### 6.4 The other coordinate: a score that sees scale (v2)

The first referee question this audit invites: "you audited the crudest score, |y−ŷ| — maybe conditional failure is just a scale artifact." We answer with a normalized-score baseline, built carefully because the obvious implementation fails dangerously. A first version with σ̂ = input-window std collapsed on ETT's constant segments (σ̂→floor → scores explode → widths swinging 61×); it is **retracted in full** and documented as a warning: a broken implementation must not be used to indict a score family. Version 2 (used everywhere below): per (c,h), fit |resid| = a + b·σ_in on calibration residuals (b clipped at 0), floor σ̂ at the calibration p10, conformalize the normalized scores per cell, and report width percentiles (means are hostage to explosive cells).

v2's feedback signal is the input-window volatility — the same variable that *defines* the band — so it is the one correction in our set that targets shape rather than level, and its signature is the mirror image of the online family's:

- **Shape falls, level does not.** ETTm2/PatchTST L3 0.075 → 0.073 (flat) while L4big 0.297 → 0.142; ETTm2/iTransformer L3 0.074 → 0.072 with L4big 0.372 → 0.134; ETTh2/PatchTST L3 0.090 → 0.071 with L4big 0.225 → 0.126. Compare QT on the same combinations (Table 3): the level moves to 0.009 and the band gap stays at 0.05–0.07. The two corrections close different coordinates of the same matrix.
- **Where σ_in carries no signal, it changes nothing.** ETTm1: L3 0.047 → 0.046 and L4big 0.204 → 0.204 on all three backbones — the exact band structure that survives QT. Its fitted slope there is **weak but not zero** (within-cell σ̂ p90/p10 = 1.07–1.40: ETTm2-D 1.17, Elec-D 1.20, Traffic-D 1.07, ETTh1 1.32–1.40), i.e. a real but small signal that nudges typical cells without moving the worst group. The ETTm1 band failure is not σ_in-driven, and no correction in this paper sees it.
- **Cross-sectionally it is the only repair that works where the signal exists.** Electricity/iTransformer L3 0.775 → 0.301 and L4big 0.775 → 0.388; ETTh2/PatchTST L3 0.090 → 0.071 and ETTh2/iTransformer 0.106 → 0.078 — while ETTh2/DLinear goes the other way (L3 0.109 → 0.133, L4big 0.231 → 0.201). The direction again tracks the backbone, and the honest summary is that a scale-aware score is a repair for channel-heterogeneous configurations with a multivariate or patch backbone, not a general one. Winkler scores stay at static levels (ETTh2-D 25.1 → 24.5), so this is not bought with width, and bucket-level checks show no low-volatility collapse (the v1 artifact).

The distribution-level evidence survives the reframing: on L4big group sets, static → v2 gap statistics are (max / mean / p90) ETTm2-D 0.341/0.062/0.157 → 0.341/0.054/0.103; ETTm2-P 0.297/0.053/0.116 → 0.138/0.036/0.067; ETTm2-iT 0.372/0.055/0.119 → 0.134/0.035/0.063; Elec-D 0.493/0.041/0.094 → 0.493/0.032/0.068. Mean and p90 improve in the same direction on all backbones (−13% to −47%) while the max diverges — a *max-identity effect*: v2 rewrites the gap distribution but not always the identity of the worst group, so we report the row as an observation, not a mechanism. The identity of the residual worst group is nevertheless structured: against the block-384 L4big null bands (ETTh2 0.128/0.147/0.167; ETTm2 0.234/0.207/0.211 for DLinear/PatchTST/iTransformer), v2 brings the worst group inside its band on all four attention-backbone cases (ETTh2/PatchTST 0.225→0.126; ETTh2/iTransformer 0.285→0.156; ETTm2/PatchTST 0.297→0.142; ETTm2/iTransformer 0.372→0.134) and on neither DLinear case (ETTh2/DLinear 0.231→0.201 against 0.128; ETTm2/DLinear 0.341→0.341). So the max-identity effect is not random — it tracks the backbone — and we flag it as a candidate mechanism rather than an explanation.

### 6.5 Wide and wrong

The defense "failures must come from too-narrow intervals" fails in both directions (`width_gap.csv`, half-width convention, ratio = per-cell oracle / static): the median ratio is **0.666–0.779** on the conservative datasets (ETTh1, ETTm1 — the static interval is 28–50% *wider* than an oracle interval that would have hit nominal), **1.08–1.28** on the under-covering ones (8–28% too narrow), while at the p90 of cells the oracle needs **1.09–1.63×** the static width everywhere. On ETTh1 — the most conservative configuration — intervals are 41–50% too wide *and* 44–52% of cells are FDR-significant. Coverage failure is a shape error: wide where width is wasted, narrow where it was needed.

### 6.6 Closing proposition

Table 5 collates the four corrections across the layers the audit measures.

**Table 5. What each correction closes, and what it costs (95%, all 16 combinations; v2 is measured on a subset).** L4block = worst 384-window contiguous block of a cell; stability columns are the within-cell variation of the half-width over the test stream (Table 4).

| Correction | Marginal (L0) | Cell level (L3) | Band (L4big) | Block-384 (L4block) | Shipped-width stability |
|---|---|---|---|---|---|
| none — static | 0.911–0.972 | 0.047–0.775 | 0.059–0.802 | 0.109–0.656† | fixed by construction |
| ACI, γ ∈ {0.01,0.05,0.2} | not cleanly (0.882–0.948) | non-convergent (0.044–0.756; cell s.d. 0.012–0.048) | 0.058–0.756, can worsen on ETTm1 | **worse than static** (0.299–0.497) | near-static (q moves slowly) |
| QT / PI, g=0.05 | **closed** (0.947–0.953) | 0.0016–0.009 on 12 of 16; 0.02–0.15 on Electricity and Traffic | 0.046–0.219, below the static reference band on 15 of 16 | −55 to −85% (0.034–0.093) | CV 0.32–0.40; p99/p50 1.8–2.4 |
| QT, g=0.20 | **closed** (0.949–0.952) | 0.001–0.124, ≤0.02 on 14 of 16 | 0.032–0.188, **below the static reference band on 16 of 16** | 0.014–0.034 | CV 0.42–0.51; p99/p50 2.5–2.9 |
| v2 normalized score | 0.914–0.970 | untouched on ETT (ETTm2-P 0.075→0.073) | −50% where σ_in has signal (0.297→0.142) | not measured | scale-driven, not adaptive |

The pattern is not "corrections relocate failure". It is that **every layer the ladder measures is an aggregate over at least 200 windows, and a correction can pin an aggregate** — with the marginal as the trivial case, the cell level as the case that needs a cell-relative gain, and the band and block layers as the case that additionally needs a fast one. What no correction in this paper pins is the object that is *not* an aggregate:

> **The audit's layers bound how wrong a static interval's coverage is, and a correction can move all of them. What it cannot move is the width the interval promises in a given window: at the gain that closes the conditional gaps, the half-width swings by a factor of 2.5–3 within a cell (p99/p50 = 2.5–2.9, p1/p50 = 0.20–0.37), and no statistic the ladder computes — and no statistic a pipeline currently monitors — reports it.**

That is the sharpest form of this study's thesis, and it is also a warning about the audit itself: the 384-window null band that makes the verdicts in Section 4 defensible presumes a stationarity that a corrected interval does not have. An audit of a *corrected* pipeline would need a null band built on the corrected interval's own variability, which we have not done and flag as the main open problem (Section 8).

This replaces the closing proposition of the earlier version of this paper — "the correction decides where the failure moves to, but the worst cell stays where it is". That statement was an artefact of testing a single online method: with a cell-relative gain the worst cell moves to nominal on every ETT combination, and with a fast gain so do the band and block layers. We state the retraction explicitly rather than silently, because the error is instructive: the invariance we thought we had found was a property of ACI's parametrisation, and a one-method study cannot tell a property of a method from a property of a family.

## 7 Discussion: everything a statistic sees improves; the width the interval promises does not hold still

Five results in this study point at the same sentence:

> **Everything that a monitored statistic sees improves under correction; the object that no statistic sees — the width the interval promises for the next window — does not hold still.**

- **Marginal coverage** (the deployed statistic) looks perfect — 0.968 on ETTh1/DLinear — while 44% of the same configuration's cells are FDR-significant at block 384 (Sections 1 and 4.4).
- **Every layer of the ladder is an average over ≥200 windows, and cell-relative online control closes the ones the controller does not target**: the band layer to 0.032–0.188 (below the static reference band on 16/16) and the 384-window block layer to 0.014–0.093, on the combinations where those layers were computed (Section 6.3). L3 itself falls to 0.001–0.019 — but L3 is the integrator's own remainder, so we report it as a parameterisation check, not as the finding (Section 6.1). A correction that sees the average wins the averages — completely, and at smaller mean width.
- **The shipped interval is not an average.** At the gain that closes those layers the within-cell half-width has a coefficient of variation of 0.42–0.51 and a p99/p50 ratio of 2.5–2.9 (Section 6.3), and no column of Tables 1–6 can express that.
- **Joint coverage is not an average over cells** either: it is exactly 0 on Electricity and Traffic for every method, and the corrections that close the conditional layers drive it to 0 on the ET series as well (ETTh1/DLinear static-95 0.036 → QT g=0.20 0.000; ladder `joint` column), because per-cell box intervals cannot be made jointly valid by any per-cell scalar (Section 5).
- **Median interval width** is already within a factor of 1.5 of the per-cell oracle, while the tail of cells needs 1.1–1.6× (Section 6.5) — the static interval is inefficient and wrong at the same time, and correction fixes neither the tail nor the joint structure.

We state this as a consistency, not a mechanism: a statistic that is fed back into a controller becomes a statistic that looks good, because the controller's objective *is* that statistic. What the audit adds is the enumeration of what the statistic does not span — and, in Section 6.3, the demonstration that closing one more layer costs a factor of 2.5–3 in the only object a deployment actually ships. The operational reading is unchanged from the first draft and is now better supported: **practitioners monitor marginal coverage, and improvements land precisely where they are not looking — while the width of the interval actually delivered stays unmonitored and unstable at exactly the gain that makes the monitors happy.**

### 7.1 What is deployable before deployment

Selection among (dataset, backbone, method) candidates using only calibration-segment statistics (cal split A/B, `selection_deployable.csv`), rank-transfered to test behavior over 27 (ds, backbone, level) groups × 4 methods:

**Table 6. Deployable selection keys: rank-transfer to test behavior (27 groups; positive = cal ranking agrees with test ranking).**

| Selection key | Rank-transfer mean | median | share positive | verdict |
|---|---|---|---|---|
| Width (efficiency) | +0.889 | +1.000 | **100%** | reliable pillar |
| Marginal gap | +0.607 | +0.600 | **89%** | reliable pillar |
| Width stability (cal-CV → test-CV, online methods, within-combination ranks; `width_stability_key.csv`) | **+1.000** | **+1.000** | **100% (16/16)** | strongest pillar — but see caveat below |
| Conditional gap (cal_L4 → test_L4big) | +0.071 | +0.400 | 63% | **not decidable at this scale** — supporting role only |

Width and marginal keys transfer; the width-stability key transfers rank-perfectly (the controller's width variability is a deterministic replay of the calibration stream, so the ordering a deployment would see on new data of similar character is reproduced exactly). Its *level*, however, is biased: over the 64 (combination, method) rows of `width_stability_key.csv`, the relative error of cal-CV against test-CV is **mean −9.9%, median −10.1%, range −56.9% to +21.4%, and 45/64 (70%) of rows miss by more than 10%** — calibration-segment CV systematically under-predicts test-segment CV. So the key is a *ranking* instrument, not a threshold: it orders candidates correctly, but an absolute budget must be applied to the test-time quantity after a ≈10% upward correction. That is the same pattern as the rest of the paper — the ordering (an aggregate) transfers, the level (a point quantity) does not. The conditional key fails for identifiable reasons (it compares a worst-small-group quantity to a worst-large-group quantity — different populations; 27 groups × 4 methods is underpowered; and it half-agrees with the oracle-best count, 4/9 hits vs. 2.25/9 expected, which would otherwise be double-counted as signal). The practical reading matches the discussion's thesis: **you can select for efficiency, marginal health, and width stability before deployment — the last as a ranking, with a measured ≈10% level bias — while whether the resulting width variability is tolerable, and whether conditional coverage holds, can only be audited.** Recent proposals sit on either side of that line — coverage-distribution theory (Marques 2025) and horizon-aware conditional shrinkage (Zou et al. 2026) — but neither reports, for the same forecasts, which layers fail and what each correction does to the shipped width.

### 7.2 A gain-selection budget

The decaying-gain frontier of Section 6.3 turns "which gain?" into a budget question. Read off the ETT medians (`decay_front.csv`), the exchange rate between the two things a deployment can trade is steep, and — as the four-segment read-off below shows — not constant:

**Table 7. The tracking–stability budget (ETT medians, 95%).** The frontier is bent: per 0.1 of width CV the price of L4big runs 0.020, 0.022, 0.058, 0.047 along the four segments; static sits at CV = 0 with the worst conditional gap.

| Operating point | Median width CV | Median L4big |
|---|---|---|
| static | 0.00 | 0.221 |
| qtd.5 (β=0.5) | 0.15 | 0.151 |
| qtd.3 (β=0.3) | 0.27 | 0.081 |
| qt.05 (constant g=0.05) | 0.38 | 0.057 |
| qt.20 (constant g=0.20) | 0.46 | 0.041 |

A pipeline that can tolerate width CV ≤ 0.15 keeps L4big near 0.15; requiring L4big ≤ 0.05 forces CV ≥ 0.46. But the frontier is *bent*, not linear: the first 0.08 of CV (0.46 → 0.38) buys only 0.016 of L4big, while the stretch 0.27 → 0.15 (ΔCV 0.12) buys 0.070 — per 0.1 of CV the price runs **0.020, 0.022, 0.058, 0.047** along the four segments, a 3× spread on the same curve. So "how expensive stability is" has two layers: it varies along the frontier (the cheap width is at the stable end), and it varies across datasets — the per-combination product CV × L4big spans a 3.3–5.0× range within each method. We give the frontier rather than a recommended point, because the tolerable CV is a deployment decision this audit cannot make; what the audit can say is that no point on the frontier dominates, and that static sits at CV = 0 with the worst conditional gap.

### 7.3 A minimum reporting set

The audit is diagnostic; the applied question is what a paper should report so that its own claims can be checked. Four numbers, all derivable from artifacts a careful author already has, would have made every failure in this study visible at submission time: **(1)** marginal coverage *and* a dependence-aware interval for it (a block bootstrap, not an i.i.d. binomial band); **(2)** the worst-group gap at the finest defensible conditioning layer, reported against a block-bootstrap null band that states its block length and the stream's integrated autocorrelation time; **(3)** the same at the coarsest group layer, so that the audit's two ends are both public; and **(4)** the within-cell width coefficient of variation (or the p99/p50 ratio), because that is the quantity that does not average away. One premise accompanies them: the block length is part of the result, not a hyperparameter to be omitted — every conditional verdict in this paper changes with it (Section 4.4). A paper that reports these four numbers, and says which block length its band assumes, can be audited by a reader in an afternoon; a paper that reports only marginal coverage cannot be audited at all, because — by Proposition 1 — the one number it reports is the one a correct tracker cannot get wrong.

## 8 Limitations

1. **The null band is built for static intervals, not corrected ones.** Every verdict in Section 4 is a verdict about a frozen set of intervals whose covered-indicator sequence is (under H0) stationary within a block. A corrected interval is not: its half-width moves, so its covered sequence is non-stationary by construction, and the same block-bootstrap null would be too wide for it. We therefore make **no significance claims in Section 6** — all comparisons there are raw-gap comparisons against the same frozen baseline. Building a null band for adaptively-controlled intervals (bootstrap the score stream, replay the controller inside each replicate) is the main open problem this paper leaves, and we flag it rather than paper over it.
2. **The PI rule is the P+I core, not full PID.** The D term of Conformal PID is a *scorecaster* — an auxiliary forecaster of the score — which breaks the "predict once" budget that makes our five-way comparison possible on one backbone. We implement the paper's tan-saturating integrator in its small-argument (linearized) regime; the saturation never engages (windup rate 0.000) so this is not the operating regime, but it does mean our PI is a lower bound on how aggressive PID can be. Gains are three fixed values per method, not tuned per dataset; Section 6.3 shows the gain matters a great deal, so "the best a correction can do" is a *lower* bound on what a tuned controller achieves.
3. **The L4 band caliber is pooled across channels.** As a consequence the band index is close to a monotone function of channel scale (Spearman +0.88 to +1.00), most cells occupy 1–3 of four bands, and on Electricity the layer coincides with L3 by construction (Section 3.2). The per-channel-band sensitivity is computed for static only (`l4_band_sensitivity.csv`); a per-channel-band version of every number in Section 6 is not run.
4. **L4block is descriptive, and its 96-window extension doubly so.** The 384-window block layer of Section 6.3 is introduced to test whether the correction's gains are whole-stream artefacts; it has no null band and no FDR machinery behind it, and we make no significance claim on it. The 96-window extension (Section 6.3, conclusion 4) has neither a band nor an FDR control and small-block amplification is uncorrected there, which is precisely why we report relative comparisons only. The decaying-gain sweep is two points (β ∈ {0.3, 0.5}), enough to establish the direction of the frontier, not to fit it; and the width-stability selection key certifies the reproducibility of the controller's variability, not the acceptability of its level.
5. **Score family scope.** The headline uses the absolute-residual score; v2 bounds what a scale-aware family can repair, but CQR and richer families are only argued to be same-family (Section 6.4), not exhaustively audited. The block layer L4block is computed for the online family only; v2 is not replayed there because its widths are scale-driven rather than controller-driven, so a within-cell width CV would not measure the same object.
6. **Capacity attribution.** Backbone effects flip direction across datasets; a clean statement of *why* requires same-architecture ±channel-mixing ablations we have not run.
7. **Criterion-dependence at the boundary.** ETTm2/DLinear's verdict is block- and granularity-borderline (Sections 4.3 and 4.4); we flag it wherever it appears and never use it as headline evidence.
8. **ETTh1's conditional evidence decays with block length** (44–52% FDR at block 384 vs. 80–89% at block 48; L4big max in-band) — the monitoring-visibility argument survives, but ETTh1 must not be cited as an out-of-band headline.
9. **Block length is a premise.** The self-check shows mis-set block lengths can inflate FWER to 0.20; the IACT table operationalizes the remedy, but streams with persistence beyond all tested blocks would need longer blocks and correspondingly lower power.
10. **Selection pillars.** The conditional selection key is undecidable at 27 groups; the width/marginal pillars transfer ranks, not guarantees.
11. **Seeds.** DLinear is a closed-form ridge solution, so its six combinations have no seed variation by construction. The ten torch-backed combinations were retrained with two additional seeds (1, 2) and the full audit replayed on each (`multiseed.csv`): **no verdict crosses from in-band to out-of-band in any of the 20 re-runs** — all 30 (combination, seed) runs agree with seed 0 on both the (channel,horizon) and large-group layers (ETTh1 in-band on both; ETTh2/ETTm1/ETTm2/Electricity/Traffic out-of-band on both) — with two ETTm1 edge verdicts at seed 0 resolving to clear out-of-band under the new seeds (same direction, not a reversal). The per-seed statistics stay close to seed 0 (Electricity/iT worst-cell gap 0.7757/0.7769 vs. 0.7752; Traffic/iT L4big FDR 0.258/0.260 vs. 0.26). The seed spread of RMSE is 0.6–5% relative (median 1.9%); the backbone RMSE comparison in Section 5 is directional across seeds, not a precision claim.
12. **Relation to impossibility results.** Our closing thesis — every certifiable layer is an aggregate, and per-window width stability cannot be certified alongside coverage — is the finite-sample empirical form of the conditional-coverage impossibility results of Barber, Candès, Ramdas & Tibshirani (2021, Information and Inference), not a new theorem. What we add is the ladder measurement of *how much* the aggregate layers gain under correction and *what* that costs in the unmeasurable object.
13. **One claim from the earlier version of this study is withdrawn.** See Section 6.6: "the worst cell stays where it is" was a property of ACI's parametrisation, not of online correction, and a single-method comparison could not have detected the difference.

## 9 Data and reproducibility

- **Data.** ETT four-piece (Informer repository as citation source; obtained via hf-mirror `ailuntz/ETT-small`; row counts 17,420/69,680 verified; MD5 per file in the appendix). Electricity: TSLib standard `electricity.csv` (26,304 × 321, byte-exact checksum; citation source UCI dataset 321). Traffic: Monash Traffic Hourly (Zenodo 4656132; Godahewa et al. 2021), TSLib 70/20/10 boundaries.
- **Splits.** ETTh/h2 (0, 8640)/(8640, 11520)/(11520, 14400); ETTm ×4; Electricity TSLib (0, 18412)/(18412, 21444)/(21444, 26304). Chronological only; no shuffling.
- **Code.** Audit instrument (`null_band.py`, shared-index block bootstrap; `metrics.py`, `protocol.py`), backbones (`patchtst.py`, `itransformer.py`, `torch_backbone.py`), runners for every table, self-checks (`run_fdr_selfcheck.py`), and all CSVs (`grid_summary_95.csv`, `null_band.csv`/`null_band_robust.csv` 16×3 block lengths, `fdr_selfcheck.csv`, `autocorr_block.csv`, `width_gap.csv`, `gap_p90_check.csv`, `l4eff_*.csv`, `selection_*.csv`, `decay_front.csv`, `width_stability_key.csv`, `multiseed.csv`, 16 ladders + 16 hetnorm ladders) released with the paper. Figures: fig1 (ladder morphology), fig3 (16-combination L4big grid), fig4 (variance-drift probe), fig5 (failure map, null-band-normalized coordinates), fig6 (tracking–stability frontier, CV × L4big).

---

## Declarations

- **Author contributions:** P.W.: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing—original draft, Writing—review and editing, Visualization, Supervision, Project administration. H.J.: Methodology, Software, Validation, Writing—review and editing. J.L.: Software, Data curation, Investigation, Visualization. Y.G.: Formal analysis, Validation, Writing—review and editing. S.H.: Data curation, Investigation, Visualization. H.W.: Resources, Supervision, Writing—review and editing. All authors read and approved the final manuscript.
- **Funding:** No funding received.
- **Competing interests:** None declared.
- **Ethics approval:** Not applicable. Only publicly available, de-identified benchmark datasets were used; no human participants or animals were involved.
- **Consent to participate:** Not applicable.
- **Consent for publication:** Not applicable.
- **Data availability:** All datasets public (Section 9). Code, result tables and per-configuration CSVs: https://github.com/shikeaidemuyiya/conformal-coverage-audit, archived at https://doi.org/10.5281/zenodo.24808403.
- **Code availability:** The audit instrument, backbone implementations, runners and every table/figure script are archived with the results at https://doi.org/10.5281/zenodo.24808403.
- **Use of AI:** AI tools were used for language editing and code assistance only. All data and experimental results are real empirical measurements; all figures are deterministic plots of the measured results, produced by the archived scripts, and no image was generated or altered by AI. The authors reviewed, verified, and edited all such output and take full responsibility for the content.

---

### Appendix references (bibliography file is authoritative; `main.pdf` is the submission copy)

- Vovk et al., algorithmic learning in a random world (split conformal).
- Angelopoulos & Bates, conformal prediction: a gentle introduction.
- Gibbs & Candès, adaptive conformal inference under distribution shift.
- Romano et al., conformalized quantile regression (CQR).
- Barber et al., conformal prediction beyond exchangeability (weighted CP context).
- Benjamini & Hochberg, FDR control.
- Politis & Romano, circular block bootstrap.
- Geyer, initial positive sequences for MCMC/IACT.
- Zeng et al., DLinear/patch-family backbones (Are Transformers Effective for Time Series Forecasting?).
- Nie et al., PatchTST.
- Liu et al., iTransformer.
- Zhou et al., Informer / ET datasets.
- Godahewa et al., Monash time-series forecasting archive (Traffic Hourly).
- Lai et al., LSTNet (traffic provenance, SIGIR 2018).
- CopulaCPTS (ICLR 2024), HopCPT (NeurIPS 2023), MultiDimSPCI (ICML 2024, PMLR 235) — related multivariate/channel-aware CP for time series; code availability verified per FIRST_RUN_REPORT §9.
- Sesia & Favaro, Elements of conformal prediction (Annual Review of Statistics and Its Application, 2026).
- Jin & Ren, Confidence on the focal: conformal prediction with selection-conditional coverage (JRSS-B, 2025).
- Jun & Ohn, Online conformal inference with retrospective adjustment for faster adaptation to distribution shift (Pattern Recognition, 2026).
- Hallberg Szabadváry & Löfström, Beyond conformal predictors: ACI with confidence predictors (Pattern Recognition, 2026).
- Yu et al., Dual-splitting conformal prediction for multi-step time series forecasting (Applied Soft Computing, 2025).
- Schlembach et al., Conformal multistep-ahead multivariate time-series forecasting (Machine Learning, 2025).
- Zhang & Zhou, Uncertainty quantification based on conformal prediction for industrial time series with distribution shift (IEEE TII, 2025).
- Cleaveland et al., Conformal prediction regions for time series using linear complementarity programming (AAAI 2024).
- Gan & Liu, Conformal prediction for multivariate responses with Euclidean likelihood (JMVA, 2025).
- Marques, Universal distribution of the empirical coverage in split conformal prediction (Statistics & Probability Letters, 2025).
- Zou et al., Horizon-aware group-conditional conformal prediction: post-hoc shrinkage for sparse multi-horizon coverage auditing (Machine Learning with Applications, 2026).
- Nanopoulos & Buza, Conformal prediction for out-of-distribution time-series classification (Applied Intelligence, 2025).


