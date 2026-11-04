# D-028 — Augmentation battery (CHEAL only)

**Status.** Approved 2026-11-03 and implemented as written. The numeric rules below are unchanged. λ is frozen in `research/log/d028_lambda.json` and `research/log/d028_receipt.md`, not in this file.

**Date.** 2026-11-02.

## What this is

D-027 closed penalty-based incentive redesign. The measured wave-2 result was NO-GO: no arm cleared width-`r` Spearman 0.5 and the counterfactual collapse together. The held-out guardrail held. That record stays in `research/log/d027amendment.md` and `checkpoints/h2resreg/wave2/score/summary.json`. It is not rerun.

D-028 tests a different class of change: what the training objective contains, or when the law and the residual are allowed to learn. It is one CHEAL fold, three arms, three seeds. Nine jobs. It is the final experimental section of the thesis.

## Reporting rule

This paragraph is the rule. It is not edited after the nine jobs produce numbers.

All nine jobs are scored and reported as-measured. There is no GO criterion and no follow-up wave. The subsection states which arms restored cooperation, at what held-out cost, and which failed how. Arm A's parameter fidelity is always reported with the label "supervised, not discovered." No five-fold LOSO wave is submitted from this experiment, whatever the numbers are.

Cooperation restored, for an arm, means both of the following on the three-seed means, and all three seeds have `COMPLETE` and no `NFE_PAUSE`:

- `abs(pure_drop) ≤ 0.033`
- `abs(residual_gap) ≤ 0.033`

The held-out MSE is reported beside that statement. It is not folded into a launch bit. An arm can restore cooperation and sit above 1.854, or hold 1.854 and fail cooperation. Both facts are written. A seed missing `COMPLETE`, or carrying `NFE_PAUSE`, is reported as paused or missing and has no endpoint numbers. An arm with fewer than three scored seeds is incomplete. It is not called restored.

## Arms

Nine jobs: arms `param`, `gate`, and `stage`, seeds 0, 1, and 2. CHEAL is the only holdout. The offline table is `checkpoints/h2/h2_gompertz_sensitivity.json`, method `median_bin_24h`, read by `eval.h2_counterfactual.load_offline_24h` and laid out by `_law_weight`. That layout is the raw embedding row `(r_w, K_w, λzw_w, r_h, K_h, λzw_h)`, inverse-softplus on `r` and `K`, Zwietering `λ`. The CHEAL row of every target and every initialization is zero.

Arms `param` and `gate` start from the base-wave initialization: `species_law` zeros, residual last layer zeros. They do not load the offline law. Arm `stage` is the only law-init arm.

`hybrid_loss` is not edited. Masking, `color_mask`, and the physiology block stay as they are. `xy_loss_weight` stays 0.

### A. Direct parameter supervision

```
L_total = hybrid_loss + λ ||W_train − θ_train||²
```

`W_train` is the nine training rows of `species_law.weight`. `θ_train` is those same rows of `_law_weight`. The CHEAL row is not in the sum. The norm is the sum of squares over the nine rows and six columns. The term is added inside `OverfitLightning._step`, train prefix only, after `hybrid_loss` returns. Validation loss and `val_full_horizon_mse` stay unpenalized, so checkpoint selection matches the base wave.

Logged keys: `train_law_supervision`, the unweighted squared distance, and `train_law_supervision_term`, which is `λ` times that distance.

At initialization `W_train` is zero and `θ_train` is not, so the distance is a positive constant. No reference network is required. That is the difference from the D-027 last-layer match, where both penalties were identically zero.

**λ, one level.** `L0` is the value already frozen in `research/log/d027_beta.json`, `0.46425505918293186`. It is the epoch-0 size loss of the zero-law Gompertz on the CHEAL training loader, and this arm uses that same reconstruction scale rather than a new measurement. The preflight computes

```
P = ||θ_train||²
λ* = L0 / P
```

once, from the offline file, with no ODE. The receipt copies `P` and `λ*`. A job whose `--lambda` differs from the receipt is refused. Seeds do not recompute it.

A high width-`r` Spearman on this arm is labeled "supervised, not discovered" in the score JSON and in every report, including when the number is low.

### B. Gated residual

The size channels are the z-scored species Gompertz plus a gated residual:

```
size = z(species_law) + g ⊙ residual(ht, t_norm)
```

`g` is a learnable vector of length 2, one scalar per size channel, initialized at 0. It is a new parameter on the species-Gompertz model. When the parameter is absent, the paint stays `z + residual`, so every current trainer is unchanged. There is no penalty.

At initialization the residual last layer is also zero, so the size channels equal the pure zero-law Gompertz and `g` does not yet see a residual. The smoke below checks the gate gradient with a temporary nonzero last layer and then restores the zeros.

Logged every train epoch: `train_residual_gate_w`, `train_residual_gate_h`. The endpoint is the pair stored in `best.ckpt`, one pair per seed. The last-epoch pair is reported beside it and is not a substitute for the checkpoint value.

### C. Two-stage

Law-init start: copy `_law_weight` into `species_law.weight`, then zero the CHEAL row. Same hook as `ode/train_h2.py`. The held-out row stays zero for the whole run.

The switch is the start of epoch 100. There is no overlap.

| Epochs | Law | Residual |
|---|---|---|
| 0 through 99 | trains | frozen, left at its zero initialization |
| 100 through 399 | frozen | trains |

Freezing sets `requires_grad`. Stage 1 does not write into the residual. Stage 2 does not write into `species_law.weight`. The species embedding, encoder, ODE, and decoder are not frozen by this schedule. The affine freeze of 50 epochs is unchanged. No penalty. No supervision term.

## Locked recipe

Same as the base wave except the arm and the checkpoint root.

- `StableSigmoidalODEFunc`. No `--ode-type sigmoidal`. No Zwietering–Richards RHS.
- Affine `output_scale` / `output_bias` start frozen. Freeze length 50. Scale init 6. Scale math unchanged.
- `normalize_z0` on. No `--no-normalize-z0`.
- No track embedding. Held-out row of `species_law` and of the species embedding frozen at zero.
- No `K` loss.
- dopri5, `rtol = atol = 1e-6`.
- `H1_HP` otherwise: latent 64, horizon 0.3→1.0 over epochs 100–250, 400 epochs, EMA 0.999, checkpoint on `val_full_horizon_mse`, `phys_loss_weight = 0.2`, `xy_loss_weight = 0`.
- Mean-NFE pause, the D-027 amendment: stop when the epoch-mean `ode_nfe` stays above 150 for 3 consecutive epochs. A pause writes `NFE_PAUSE` and does not write `COMPLETE`. No retune. The callback default for every other trainer stays the peak rule. Only this trainer passes `measure="mean"`.
- Error capture from that same amendment: the traceback is written to `$TMPDIR` and to the original stderr, and the batch script copies it to `logs/d028_exc_<job>.log`. After every validation epoch the log is flushed and `[d028-epoch] epoch=N validation_end` is appended to the log and to `epoch_markers.log`.
- Intel partition, 32G, 4 CPUs, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`. Time 12:00:00.
- W&B only, project `latent-ode-h2`. Run name `h2aug_CHEAL_{param|gate|stage}_seed{N}`. Lightning CSV logger is refused.
- Heartbeat every 300 s to `logs/d028_heartbeat.log`.
- `set -euo pipefail`. Source `scripts/batch_env.sh`. `TMPDIR=/tmp`. No `conda activate`. No `LD_PRELOAD`.
- `assert_clean_or_allowed` with `allow_dirty=False`. Receipt committed before `sbatch`.
- The launcher refuses to submit if `mmlsquota` shows less than 5 GiB free on `home`. A full quota is not a silent second death.

After training, each job prints `train_dz_dt_size_std`, `z_traj/acceleration_ratio`, `val_track_mse_mean`, `species/r_std`, `species/K_std`, `species/lam_std`, and `ode_nfe`.

## Code points (named now, edited only after approval)

| Piece | Module | What it does |
|---|---|---|
| Supervision term, train prefix only | `ode/training_loop.py` | `OverfitLightning._step`, after `hybrid_loss`. Default off. `hybrid_loss` is not called differently. |
| `P` and `λ*` | `ode/law_supervision.py` (new) | nine-row squared distance to `_law_weight` |
| Gate `g`, default absent | `ode/model.py` | `_paint_gompertz` multiplies the residual only when `g` exists |
| Stage schedule | `ode/train_d028.py` (new) | law-init, residual frozen through epoch 99, law frozen from epoch 100 |
| CHEAL-only trainer, path refuse, W&B required | `ode/train_d028.py` | `main` |
| Batch | `scripts/sbatch_d028.sh`, `scripts/run_d028.sh` | smoke, then the nine `sbatch` lines |
| Score | `eval/score_d028.py` (new) | Spearman, counterfactual, held-out MSE, gates, K |

`ode/train_h2.py` and `ode/train_d027.py` are not given this checkpoint root. `train_d028.main` refuses any output path whose parts include `h2`, `h2_lawinit`, or `h2resreg`, and any path that does not contain `h2aug`. It refuses `h1_final_best`.

Checkpoint layout:

```
checkpoints/h2aug/loso_CHEAL/{param|gate|stage}/seed{0|1|2}/best.ckpt
```

Score JSON goes to `checkpoints/h2aug/score/summary.json`. `checkpoints/h2/`, `checkpoints/h2_lawinit/`, and `checkpoints/h2resreg/` are read-only. Nothing from this experiment is written into `figures/`.

## Smoke

One intel job, before the receipt is committed. Not on the login node. Euler, nine training species, one 20-frame track each, CHEAL absent, no `Trainer.fit`, no checkpoint write. Each arm exits nonzero on a miss.

**Arm A.**

1. At true initialization the logged supervision equals `λ* ||θ_train||²`.
2. Backward of the training loss: the CHEAL row of `species_law` has gradient 0, and every other row has gradient norm `> 0`.

**Arm B.**

1. At true initialization `g` is the zero vector and the size channels equal the ungated zero-law Gompertz.
2. With the reference last layer installed for one backward, `g` has gradient norm `> 0`. The last layer is restored to zeros before the process exits.
3. The CHEAL law row has gradient 0.

**Arm C.**

1. After law-init the CHEAL row is 0, and GALAP's width `K` is off the `softplus(0)` scale (`≥ 10` px/4), the same check `ode/train_h2.py` already uses.
2. A stage-1 backward: residual gradient is 0, and the trained law rows have gradient norm `> 0`.
3. A stage-2 backward, simulated at epoch 100: `species_law.weight` does not require grad, the residual does, and the residual gradient norm is `> 0`.

## Endpoints

Scored from `best.ckpt` only. Own timestamps, batch size 1, the D-026 definition. The counterfactual is the D-027 definition: validation of the nine training species; trained; offline law with the residual left on and the CHEAL row left at zero; offline law with `fc2` weight and bias zeroed. `pure_drop = trained_mse − offline_pure_mse`. `residual_gap = offline_plus_residual_mse − offline_pure_mse`. For arm B the gate stays at its trained value during those three forwards. Zeroing `fc2` still zeros the residual, gate or not.

**Spearman.** Width `r` per day against the offline 24 h width `r_per_day`, nine training species, CHEAL excluded. The arm's number is the mean of its scored seeds. Height `r` is reported and is not the cooperation statement. Arm `param` carries `"spearman_label": "supervised, not discovered"` in the JSON. The other arms carry `"spearman_label": "not supervised"`.

**Counterfactual.** The two contrasts above. Cooperation is the 0.033 rule in the reporting paragraph. `0.033` is the same tolerance D-027 used. It is not retuned.

**Held-out size MSE.** CHEAL, own timestamps, batch size 1. Guardrail `≤ 1.854`, reported, not a launch bar. The comparison is the published five-seed base-wave mean 1.4829 only as context. It is not recomputed.

**Arm B gates.** `g` per channel from `best.ckpt`, and the last-epoch pair from the log. No threshold.

**K.** Displacement `K_final − ln(2)` and gap closed `(K_final − ln(2)) / (K_offline − ln(2))`, nine training species, both channels, mean of scored seeds. Reported. Not a gate. `K` in the window stays out of the loss.

## Launch order, after approval

1. Implement the code points above. No other loss, freeze, affine, or checkpoint-path changes.
2. Run the three smokes on intel. Paste the checks into `research/log/d028_receipt.md`.
3. Compute `P` and `λ*` once. Copy them into the receipt and into `research/log/d028_lambda.json`.
4. Commit the design, the receipt, and the lambda file on a clean tree. Then `sbatch` the nine jobs. Do not edit a tracked file between that commit and the moment every job has passed `assert_clean`. Job ids go to `logs/d028_jobs.txt` at submit time. They are not in the receipt.
5. Score with `eval/score_d028.py`. Write the per-arm statements. Stop. Do not submit a follow-up wave.

## Not verified

- No training job has been launched. No file has been written under `checkpoints/h2aug/`.
- `P` and `λ*` have not been computed.
- Spearman, K displacement, held-out MSE, the counterfactual contrasts, and the arm B gates have no D-028 numbers.
- The base-wave and D-027 counterfactuals were not rerun. The figures 0.132, 1.361–1.600, and the D-027 wave-2 table stay the stored values.
- `h1_final_best` was not opened. Its SHA256 was not recomputed.
- The stage boundary, the switch at epoch 100, is part of this spec. Approval of this file approves that boundary.
- The cooperation tolerance 0.033 is the D-027 tolerance, reused as the meaning of "restored." Approval of this file approves that reuse. It does not approve a launch.
