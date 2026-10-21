# Growth-law decoding — closed (D-024)

**Date.** 2026-10-21. **Status. Final.** Not a lock headline.
H1 was not retrained. `h1_final_best` was not opened. SHA256 remains
`2498d033ea02e2df1e312a58179226b649a9d3d5c7143b2d040fc9341ef86222`.

D-024 asked whether the locked encoder’s z0 can be read out as
per-track Gompertz parameters `(r, K, λ)` under the existing
reconstruction loss. HINTS (arXiv:2507.06336) is the prior
differentiable growth-curve parameter model. This arm uses that idea
as a decoder on the locked H1 z0. It does not claim a new growth form.

The head reads z0 after `normalize_z0`. Six outputs: `r` = softplus,
reported per day as `24r`; `K` = softplus in px/4 with no network
ceiling; `λ` = unbounded Zwietering lag in hours. A `SizeResidualMLP`
on `(z_t, t_norm)` is added to the z-scored curve. Its last layer is
initialized at zero, so step 0 is the closed form. The ODE remains
`StableSigmoidalODEFunc`. `gompertz_readout` defaults off.

## Outcome

**Cell: arm closed.** E1 failed and E2 failed. The matrix was
pre-registered in `research/log/d024_design.md`: both gates failing
closes the arm. No retune. Bars unchanged.

### E1 — prefix-60 tail

Bar: 3-seed mean prefix-60 tail test MSE `< 1.869` (lock ODE, D-016).
LSTM tail mean 1.014 is a stretch comparison and is not the bar.

| Seed | Tail test MSE | Tail test MAE |
|---|---|---|
| 0 | 2.394 | 1.383 |
| 1 | 2.402 | 1.386 |
| 2 | 2.398 | 1.384 |
| Mean | **2.398** | 1.384 |

**E1 failed.** The three seeds agree in the third digit. Prefix-60
validation MSE at epoch 399 is 0.0543 / 0.0544 / 0.0554. That number
is the training horizon, not the held-out tail.

### E2 — Spearman against the offline fits

Bar: Spearman `> 0.5` on `r` and on `K`, both channels, all
successfully fit tracks (`n = 100`). Test-only `n = 15` is reported
and is not the gate.

| Seed | r width | K width | r height | K height |
|---|---|---|---|---|
| 0 | 0.013 | −0.118 | 0.162 | 0.058 |
| 1 | −0.098 | 0.015 | 0.132 | 0.047 |
| 2 | −0.012 | 0.014 | 0.077 | −0.039 |
| Mean | **−0.032** | **−0.030** | **0.124** | **0.022** |

**E2 failed.** Seed 2 is in `figures/d024/phaseb.json`. It does not
move the means. Test-only Spearman (`n = 15`) is also under 0.5 on
every channel. The largest test-only value is seed 2, r width, 0.464.

### Reporting, no gate change

| Quantity | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| In-window test MSE | 0.829 | 0.862 | 0.882 |
| z0 cosine mean (median) | 0.884 (0.944) | 0.781 (0.885) | 0.827 (0.922) |
| 3-seed min/max coverage | 0.0 | 0.0 | 0.0 |

Coverage is one number for the three prefix-60 seeds: fraction of
held-out tail observations inside the cross-seed min/max band. It is
0.0.

Source: `figures/d024/phaseb.json`. Training commit
`d595adea892b01ff9b14cd5291c6de543a152fc5`, dirty false. Jobs:
in-window 29978232 / 29978235 / 29978236 (seeds 0 / 1 / 2); prefix-60
29978237 / 29978238 / 29978261. Checkpoints
`checkpoints/h1_d024_seed{0,1,2}/best.ckpt` and
`checkpoints/h1_d024_seed{0,1,2}_extrap60/best.ckpt`.

Epoch-399 training logs, in-window:

| Seed | `train_dz_dt_size_std` | Accel. ratio | Val track MSE | r/day std | K std | NFE mean (peak) |
|---|---|---|---|---|---|---|
| 0 | 0.00514 | 0.773 | 0.592 | 0.929 | 0.029 | 64 (70) |
| 1 | 0.00378 | 0.791 | 0.615 | 0.815 | 0.053 | 64 (94) |
| 2 | 0.01144 | 0.728 | 0.625 | 0.538 | 0.033 | 64 (82) |

`ode_nfe` never exceeded 150 (in-window peaks 70 / 94 / 82; prefix-60
peaks ≤ 64). No `NFE_PAUSE`.

## The head never left initialization

Offline Gompertz, all 200 series (`figures/d024/summary.json`,
`figures/d024/curve_fits.csv`): median `K` 1302 px/4 (σ_w 1327, σ_h
1289), median `r` 0.0279 / day on σ_w and 0.0273 / day on σ_h.

The trained head, epoch 399, in-window:

| Seed | K mean, epoch 0 → 399 (px/4) | r mean, epoch 0 → 399 (/day) |
|---|---|---|
| 0 | 0.756 → 0.810 | 14.8 → 13.4 |
| 1 | 0.679 → 0.713 | 16.3 → 14.1 |
| 2 | 0.673 → 0.696 | 16.6 → 14.4 |

Prefix-60 ends at K 0.834 / 0.756 / 0.784 and r 10.3 / 12.6 / 11.7
per day. Across-track K std stays ~0.02–0.05. The head’s outputs at
the end of training sit in the same softplus neighborhood as epoch 0.
They are about 10³ below the offline median `K` and about 10³ above
the offline median `r`.

Size velocity did not pick up the missing curve.
`train_dz_dt_size_std` at epoch 399 is 0.005 / 0.004 / 0.011, the lock
scale. The fit that did occur is in the residual path: acceleration
ratio (second-half size change over first-half size change) is ~0.004
at epoch 0 and 0.73–0.79 at epoch 399, while `K` is still under 1 px/4.
A closed form with that `K` is a near-immediate plateau next to a train
σ mean of ~78 px/4. The second-half growth in the prediction is the
residual.

## Why the zero-init residual is a bypass

The residual’s last layer starts at zero, so the size channels begin
as the z-scored Gompertz curve. That curve does not have to stay the
size channels. The residual is a function of `(z_t, t_norm)` and the
reconstruction loss is on the sum. Nothing in the loss penalizes a
nonzero residual or rewards agreement with the offline `(r, K)`. The
head reads a z0 whose off-diagonal cosine is still 0.78–0.88 (medians
0.89–0.94), so one hundred tracks do not present one hundred parameter
vectors. The residual can match size without them. It did.

This is the decoder-side form of H-enc-2. The reconstruction objective
is indifferent between a per-track growth law and a shared latent plus
a flexible correction. The correction won.

## K was already outside the window

Phase A, before any training: median `K / y_max = 9.67`. Of the
Gompertz fits, 0.475 sit on the 12× offline ceiling (0.48 on σ_w, 0.47
on σ_h). Carrying capacity is not identified inside the observed
canopy. An E2 failure on `K` was pre-attributed to that, and the
Spearman bar was left at 0.5. The run went further. `K` did not vary
across tracks, and `r` failed the same bar. The identifiability
precondition explains why a decoded `K` could not have matched the
offline fits. The untouched head explains why neither parameter moved.

## Where the idea remains viable

Per-track parameters decoded from z0 are closed on this split. The
level at which a shared growth law can still be estimated is a
**species-level** parameter in H2: one `(r, K, λ)` for a species, not
one vector per collapsed z0. D-020 is unwritten. No H2 training was
started. If a species-level Gompertz fails on a morphology, the
comparators already named in the design note are von Bertalanffy and
Richards, and the Tjørve & Tjørve (2017, PLoS ONE 12:e0178691)
reparameterization if the bottleneck is interpreting the form.

## Three-arm chain

D-019 rejected the embedding shortcut. H-enc-1 failed: the lock already
runs without track embeddings, and z0 cosine stays ~0.996 (stab seed 0
probe 0.964 mean / 0.981 median). A track-ID table was not what kept
the encoder collapsed. H-enc-2 was left open in
`research/conclusions/encoder.md`.

D-023 rejected the starvation account. Nine frames of context raise
early-window track ID from 0.118 to 0.297. Late-phenotype val R² stays
negative at K=3, 6, and 9. The trained K=9 model misses the LSTM band
(3-seed mean in-window test MSE 0.334 vs [0.194, 0.246]) and z0 cosine
stays ~0.95 (`research/conclusions/contextceiling.md`).

D-024 is the decoder-side confirmation. The parameter head never left
softplus initialization. The zero-init residual met the reconstruction
loss. E1 mean tail MSE 2.398 against a bar of 1.869. E2 Spearman means
are −0.032 / −0.030 / 0.124 / 0.022 against a bar of 0.5. Outcome cell:
arm closed.

**Confirmed mechanism: objective indifference.** Under a reconstruction
objective, per-track interpretability is unreachable from z0. A probe
can read identity in the frames. The loss does not have to store it,
and a flexible decoder does not have to recover it.
