# D-027 — Residual-regularization pilot (CHEAL only)

**Status.** Spec only. Written 2026-10-29, before any D-027 code, smoke, or `sbatch`. `ode/`, `scripts/`, and `eval/` are unchanged by this file. Approval of this file is the gate for those edits. The numeric β values are not in this file; the preflight below computes them once and the receipt freezes them before `sbatch`.

**Date.** 2026-10-29.

## Hypothesis

Penalizing residual usage forces `species_law` to train toward the offline 24 h Gompertz parameters, and the held-out size cost of that pressure stays inside the guardrail below.

The counterfactual already showed the capacity. On the 25 base-wave checkpoints, swapping in the offline `(r, K, λ)` and zeroing the residual last layer lowered validation size MSE on every seed (mean drop 0.132). Leaving the trained residual on that same offline law raised size MSE into 1.361–1.600 (mean rise about 0.84). Source: `checkpoints/h2/counterfactual.json`, `mean_pure_size_drop` and `offline_plus_residual_size_mse`. That score is the shared-grid validation call. It is not recomputed here, and it is not the pilot's denominator. The failure it established is incentive: the law head can represent the offline curves, and the trained residual is what suppresses them.

## Literature, and what is borrowed

Zou & Tian (arXiv:2505.18996, ICLR 2026) sparsify hybrid mechanistic NODEs with an L1 penalty on edge weights and an L2 penalty on decoder parameters. This pilot borrows the two penalty shapes, applied to the size residual rather than to a graph. It does not implement their graph reduction.

Sampson & Melchior (arXiv:2410.08923) set the path-penalty weight by equating an early reconstruction loss to the penalty term, and they treat a factor of ten around that match as the relevant scale. This pilot borrows that weighting. It does not add their latent path-length penalty. The existing H1 path-length arm stays closed (D-016).

## Control

The control is the finished base-wave CHEAL checkpoints, `checkpoints/h2/loso_CHEAL/seed{0,1,2,3,4}/`. They are not rerun. The held-out guardrail uses the published own-timestamps five-seed mean 1.4829 (`figures/d026/base_CHEAL.json`, job `30847467`). `checkpoints/h2/` and `checkpoints/h2_lawinit/` are read-only for this pilot.

## Treatments

One fold: CHEAL held out. Initialization is the base-wave initialization: `species_law` zeros, residual last layer zeros, held-out row frozen at zero. The offline law is not loaded. `--init-offline-law` is refused. Residual warmup is off. The question is whether the penalty alone moves the law.

Twelve jobs: 2 arms × 2 β levels × seeds 0, 1, 2.

| Arm | Penalty | Where it acts |
|---|---|---|
| A | L1 on the residual last layer | `SizeResidualMLP.fc2` weight and bias |
| B | L2 on residual output, summed over the predicted trajectory | the size-residual tensor inside the horizon the loss sees |

β levels are `β*` and `10 β*`, with `β*` defined below. One `β*` per arm, shared by all three seeds. Jobs do not recompute it.

### Penalty definitions

`hybrid_loss` is not edited. Masking, `color_mask`, and the physiology block stay as they are. The penalty is added after `hybrid_loss` returns, inside `OverfitLightning._step` (`ode/training_loop.py`), and only on the train prefix. Validation loss and `val_full_horizon_mse` stay unpenalized, so checkpoint selection matches the base wave.

Let `fc2` be `model.size_residual.fc2`.

**Arm A.**

```
penalty_A = fc2.weight.abs().sum() + fc2.bias.abs().sum()
```

`fc1` is not in the penalty. The counterfactual zeros `fc2` only, and driving `fc2` to zero zeros the residual output.

**Arm B.** Recompute `residual = model.size_residual(aux.ht, t_norm)` so the graph includes the residual MLP. Shape matches the loss tensor after the permute in `_step`: `(batch, horizon_T, 2)`. Restrict to the same horizon slice and the same `pad_mask` the size loss uses at that step. Do not include padded frames.

```
per_frame = residual.pow(2).sum(dim=-1)          # (B, T_h)
penalty_B = (per_frame * pad_mask.float()).sum(dim=-1).mean()
```

That is the sum of squared residual outputs along each track's scored frames, then the mean across tracks in the batch.

**Train objective.**

```
total_loss = total_loss + beta * penalty
```

Logged keys, both unweighted and weighted: `train_residual_penalty`, `train_residual_penalty_term`. The term is `beta * penalty`. The mode defaults to off. Every current trainer leaves it off.

### Magnitude-matched β

`SizeResidualMLP.__init__` sets `fc2.weight` and `fc2.bias` to zero (`ode/gompertz_head.py`). At that initialization both penalties are identically zero, so `β = L0 / penalty` is undefined. The match therefore uses a reference last layer that is not installed for training.

**L0**, the reconstruction scale. Mean of `geo_size_loss` over the full CHEAL training loader (nine species; CHEAL excluded), one pass, batch 32, the epoch-0 horizon fraction 0.3, log-size loss with `log_eps = 1e-4`, pad mask on, `xy` weight 0. Size channels are the z-scored Gompertz of `softplus(0)`, `softplus(0)`, `λ = 0`, plus a zero residual. That forward does not depend on the encoder, the ODE, or `fc1`, so L0 is the same for every seed. It is the size term inside `hybrid_loss`, not the physiology term and not `val_full_horizon_mse`.

**Reference last layer.** Construct `torch.nn.Linear(64, 2)` under `torch.manual_seed(0)` and do not copy it into the module that will train. Call its weight and bias `W_ref`, `b_ref`.

**Arm A.**

```
P_A = W_ref.abs().sum() + b_ref.abs().sum()
β*_A = L0 / P_A
```

**Arm B.** On the seed-0 module only, copy `W_ref` and `b_ref` into `fc2`, run the same CHEAL training loader at epoch-0 horizon, compute the mean of `penalty_B`, then restore `fc2` to zeros before any training job is constructed. `ht` for this probe is the seed-0 initialization. Seeds 1 and 2 use this same `β*_B` and do not get their own probe.

```
β*_B = L0 / mean(penalty_B at the reference fc2)
```

Training for every seed still starts from zero `fc2` and zero `species_law`. The 1× jobs use `β*`. The 10× jobs use `10 β*`. The preflight prints both values. The receipt copies them. A job whose `--beta` differs from the receipt value is a refused launch.

## Locked recipe

Same as the base wave except the penalty and the checkpoint root.

- `StableSigmoidalODEFunc`. No `--ode-type sigmoidal`. No Zwietering–Richards RHS.
- Affine `output_scale` / `output_bias` start frozen. Freeze length 50. Scale init 6. Scale math unchanged.
- `normalize_z0` on. No `--no-normalize-z0`.
- No track embedding. Held-out species row of `species_law` and of the species embedding frozen at zero, same hook as `ode/train_h2.py`.
- No `K` loss.
- dopri5, `rtol = atol = 1e-6`.
- `H1_HP` otherwise: latent 64, horizon 0.3→1.0 over epochs 100–250, 400 epochs, EMA 0.999, checkpoint on `val_full_horizon_mse`, `phys_loss_weight = 0.2`, `xy_loss_weight = 0`.
- `NFEBudgetCallback` limit 150 for 3 consecutive epochs. A pause writes `NFE_PAUSE` and does not write `COMPLETE`. No retune.
- Intel partition, 32G, 4 CPUs, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`. Time 12:00:00, matching the law-init wall clock.
- W&B only, project `latent-ode-h2`. Run name `h2resreg_CHEAL_{arm}_b{1|10}_seed{N}`. Lightning CSV logger is refused.
- Heartbeat every 300 s to `logs/d027_heartbeat.log` (gitignored by `logs/*.log`).
- `set -euo pipefail`. Source `scripts/batch_env.sh`. `TMPDIR=/tmp`. No `conda activate`. No `LD_PRELOAD`.
- `assert_clean_or_allowed` with `allow_dirty=False`. Receipt committed before `sbatch`.

After training, each job prints `train_dz_dt_size_std`, `z_traj/acceleration_ratio`, `val_track_mse_mean`, `species/r_std`, `species/K_std`, `species/lam_std`, and `ode_nfe`.

## Code points (named now, edited only after approval)

| Piece | Module | Function |
|---|---|---|
| Arm A scalar | `ode/residual_penalty.py` (new) | `last_layer_l1` |
| Arm B scalar | `ode/residual_penalty.py` | `activity_l2` |
| Reference `fc2` and the two `β*` | `ode/residual_penalty.py` | `match_beta` |
| Add `beta * penalty` on the train prefix and log both keys | `ode/training_loop.py` | `OverfitLightning._step`, immediately after the existing kinetic / z0 / diversity sum. Default mode is off. `hybrid_loss` is not called differently. |
| CHEAL-only trainer, base-wave init, W&B required, path refuse | `ode/train_d027.py` (new) | `main` |
| Batch script | `scripts/sbatch_d027.sh`, `scripts/run_d027.sh` | smoke, then the twelve `sbatch` lines |
| Score | `eval/score_d027.py` (new) | Spearman, K displacement, own-timestamps held-out MSE, counterfactual |

`ode/train_h2.py` is not given a new checkpoint root. `train_d027.main` refuses any output path other than `checkpoints/h2resreg/`. It refuses `h1_final_best`, `h1_stab_seed`, `checkpoints/h2/`, and `checkpoints/h2_lawinit/`.

Checkpoint layout:

```
checkpoints/h2resreg/loso_CHEAL/{l1|activity}_b{1|10}/seed{0|1|2}/best.ckpt
```

Score JSON goes under `checkpoints/h2resreg/score/`. That tree is gitignored with the rest of `checkpoints/`. Nothing from this pilot is written into `figures/` unless that directory is gitignored first. Tracked files after approval are the design, the receipt, and the code points above.

## Smoke

One CPU process, about ten seconds, before the receipt is committed. `python -m ode.train_d027 --smoke --arm l1` and the same for `--arm activity`. Euler, one CHEAL-free tiny batch of the same shape the H2 smoke already uses, no checkpoint write.

The smoke checks all of the following, and exits nonzero on a miss:

1. At true initialization the logged unweighted penalty is 0 for both arms.
2. With `fc2` set to the reference last layer for a single forward, `train_residual_penalty` is present and `> 0`, and `train_residual_penalty_term` equals `β * penalty` at the 1× value.
3. Backward of the training loss at true initialization: the held-out `species_law` row has gradient 0, the other nine rows have gradient norm `> 0`, and `fc2.weight.grad` has norm `> 0`. The reconstruction term supplies the `fc2` gradient at a zero output. The penalty gradient at a zero `fc2` is 0, which the smoke records and does not treat as a failure.
4. Backward of the penalty alone at the reference `fc2`: `fc2.weight.grad` norm `> 0`.

`fc2` is restored to zeros before the process exits. The smoke does not call `Trainer.fit`.

## Pre-registered endpoints

Scored only after every eligible job has `best.ckpt`. An arm/β cell with any seed missing `COMPLETE`, or with `NFE_PAUSE`, is ineligible for GO. Its numbers are still reported.

**Spearman.** For each seed, Spearman rank correlation of network width `r` per day (`species_law_params` column 0, times 24) against the offline 24 h width `r_per_day` (`method == median_bin_24h`, channel `sigma_w`) in `checkpoints/h2/h2_gompertz_sensitivity.json`. The nine training species only. CHEAL is excluded. The cell's number is the mean of the three seeds. Bar: that mean `≥ 0.5`. A NaN Spearman, which is what a constant law produces, fails the bar. Height `r` is reported and is not the bar.

**K displacement.** Not a gate. Initialization is `K = softplus(0) = ln(2)` px/4 on both channels, the zero embedding. For each of the nine species and both channels, displacement is `K_final - ln(2)`. Gap closed is `(K_final - ln(2)) / (K_offline - ln(2))`, with `K_offline` the same 24 h fit. The report is the three-seed mean of the nine-species mean gap closed, per channel, per cell.

**Held-out size MSE.** CHEAL, own timestamps, batch size 1, `eval.evaluate_h2._score` on `_loader(..., batch_size=1)`. Same dataset rule as D-026: `min_observations=15`, train-only z-score from the nine-species train split. The cell's number is the three-seed mean of all-frame size MSE. Guardrail: `≤ 1.854`. That is the written bar. `1.25 * 1.4829 = 1.853625`, which rounds to 1.854. The comparison is not recomputed from a three-seed slice of the base wave.

**Counterfactual.** On each penalized checkpoint, validation loader of the nine training species, own timestamps, batch size 1. Three forwards, in this order, each restoring weights afterward:

1. Trained checkpoint.
2. `species_law` replaced by the offline 24 h table from `eval.h2_counterfactual._law_weight`, held-out row left at zero, residual left as trained.
3. Same offline law, then `fc2` weight and bias zeroed.

`pure_drop = trained_mse - offline_pure_mse`. `residual_gap = offline_plus_residual_mse - offline_pure_mse`. The cell's numbers are the three-seed means.

**Collapsed pattern.** Both of the following, on those three-seed means:

- `abs(pure_drop) ≤ 0.033`
- `abs(residual_gap) ≤ 0.033`

`0.033` is one quarter of the published mean pure drop 0.132. A contrast at or above 0.033 is still the old pattern at a reduced scale. The shared-grid band 1.361–1.600 is the description of that pattern. It is not a second denominator on this path.

## Decision rule

This paragraph is the rule. It is not edited after the twelve jobs produce numbers.

GO to a full five-fold LOSO wave only if at least one arm/β cell clears the 0.5 Spearman bar, holds the 1.854 guardrail, and shows the collapsed counterfactual pattern. Otherwise NO-GO: the pilot enters the thesis as a bounded negative result, and experimentation closes again.

A GO recorded here is not a launch. The five-fold wave waits for a separate approval. No full LOSO wave is submitted from this pilot.

## Launch order, after approval

1. Implement the code points above. No other loss, freeze, or checkpoint path changes.
2. Run the smoke. Paste the four checks into `research/log/d027_receipt.md`.
3. Run `match_beta` once. Copy `β*_A` and `β*_B` into the receipt.
4. Commit the design and the receipt on a clean tree. Then `sbatch` the twelve jobs. Do not edit a tracked file between that commit and the moment every job has passed `assert_clean`. Job ids go to `logs/d027_jobs.txt` (gitignored) at submit time, and into the decision entry after the jobs finish.
5. Score with `eval/score_d027.py`. Apply the decision rule. Stop.

## Not verified

- No training job has been launched. No file has been written under `checkpoints/`.
- `β*_A` and `β*_B` have not been computed. L0 has not been measured.
- Spearman, K displacement, held-out MSE, and the counterfactual contrasts have no D-027 numbers.
- The base-wave counterfactual was not rerun. The figures 0.132 and 1.361–1.600 are the stored shared-grid values.
- `h1_final_best` was not opened. Its SHA256 was not recomputed.
- The quarter-of-0.132 collapse tolerance, 0.033, is part of this spec. It is the operational meaning of "collapses toward zero." Approval of this file approves that tolerance.
