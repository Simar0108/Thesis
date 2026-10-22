# H2 launch receipt

Written 2026-10-22 16:16 PDT, immediately after `squeue` confirmed
every live job was `PD`. Do not wait on these jobs in the session
that submitted them. Do not score them until `COMPLETE` exists.

**D-020 approval.** `4e9f443`

**Housekeeping.** `a86797b`

**Code the live jobs started from.** `f16535f16ef03666d4ef9d9d24656ea300ce86ab`,
`dirty=False`. The smoke printed that hash before `sbatch`. This
receipt is a later commit, so it is not in the job hash.

## Failed first wave — do not score

Jobs `30224157`–`30224181` (2026-10-21 17:10 PDT, git `49d87e8`,
`dirty=False`) all exited during Lightning's sanity check.
`OverfitLightning.validation_step` called the model for the plot
stash without `species_index`. No `COMPLETE` file from that wave
is a result. `f16535f` passes the species index through that call.
The live jobs below are the replacement.

## Submission

```bash
bash /rhome/ssing226/MastersThesis/scripts/run_h2.sh
```

That script checks the tray split, runs one CPU euler smoke
(`ode.train_h2 --smoke --holdout ARTVU --seed 0`), then submits
one seed per `sbatch`:

```bash
sbatch --job-name="h2-${holdout}-s${seed}" --export=ALL,H2_PREFLIGHT=ok \
  /rhome/ssing226/MastersThesis/scripts/sbatch_h2.sh "$holdout" "$seed"
```

`holdout` is `ARTVU GALAP CHEAL STEME ALOMY`. `seed` is `0 1 2 3 4`.
Each batch script sources `scripts/batch_env.sh` and runs:

```bash
/rhome/ssing226/.conda/envs/venv/bin/python -m ode.train_h2 \
  --holdout "$HOLDOUT" --seed "$SEED" --wandb --epochs 400
```

Prefix-60 was not submitted.

Smoke on the login node, before `sbatch`: loss 0.2874, held-out
species-law gradient 0, trained-species gradient nonzero,
`r_per_day` 16.6355 and `K_mean` 0.6931 at initialization, and the
validation forward returned. Those numbers are the smoke batch
only. They are not training results.

Split check before smoke: 1,645 usable tracks. Held-out counts
were ARTVU 229, GALAP 201, CHEAL 164, STEME 150, ALOMY 163.

## Live job IDs

| Holdout | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
| --- | --- | --- | --- | --- | --- |
| ARTVU | 30284177 | 30284179 | 30284180 | 30284181 | 30284182 |
| GALAP | 30284183 | 30284184 | 30284185 | 30284186 | 30284187 |
| CHEAL | 30284188 | 30284189 | 30284190 | 30284191 | 30284192 |
| STEME | 30284193 | 30284194 | 30284195 | 30284196 | 30284197 |
| ALOMY | 30284198 | 30284199 | 30284200 | 30284201 | 30284202 |

`30284178` was not one of these jobs. Slurm skipped that id
between the first and second `sbatch`.

## Queue at submission

`squeue -u ssing226` at 2026-10-22 16:16 PDT. Every live id was
`PD`. None had started. `30284177` was waiting on `Resources`.
The other 24 were waiting on `Priority`.

```
JOBID            NAME        ST  REASON
30284202         h2-ALOMY    PD  Priority
30284201         h2-ALOMY    PD  Priority
30284200         h2-ALOMY    PD  Priority
30284199         h2-ALOMY    PD  Priority
30284198         h2-ALOMY    PD  Priority
30284197         h2-STEME    PD  Priority
30284196         h2-STEME    PD  Priority
30284195         h2-STEME    PD  Priority
30284194         h2-STEME    PD  Priority
30284193         h2-STEME    PD  Priority
30284192         h2-CHEAL    PD  Priority
30284191         h2-CHEAL    PD  Priority
30284190         h2-CHEAL    PD  Priority
30284189         h2-CHEAL    PD  Priority
30284188         h2-CHEAL    PD  Priority
30284187         h2-GALAP    PD  Priority
30284186         h2-GALAP    PD  Priority
30284185         h2-GALAP    PD  Priority
30284184         h2-GALAP    PD  Priority
30284183         h2-GALAP    PD  Priority
30284182         h2-ARTVU    PD  Priority
30284181         h2-ARTVU    PD  Priority
30284180         h2-ARTVU    PD  Priority
30284179         h2-ARTVU    PD  Priority
30284177         h2-ARTVU    PD  Resources
```

## Expected checkpoints

One directory per job, under `checkpoints/h2/` only:

```
checkpoints/h2/loso_ARTVU/seed{0,1,2,3,4}/best.ckpt
checkpoints/h2/loso_GALAP/seed{0,1,2,3,4}/best.ckpt
checkpoints/h2/loso_CHEAL/seed{0,1,2,3,4}/best.ckpt
checkpoints/h2/loso_STEME/seed{0,1,2,3,4}/best.ckpt
checkpoints/h2/loso_ALOMY/seed{0,1,2,3,4}/best.ckpt
```

A finished seed also writes `COMPLETE` in that directory. Selection
is `val_full_horizon_mse`. An `NFE_PAUSE` file means the seed
stopped because `ode_nfe` stayed above 150 for 3 epochs. Do not
retune that limit. Do not read or write `checkpoints/h1_final_best/`
or `checkpoints/h1_stab_seed*`.

Logs: `logs/h2_<JOBID>.log`.

## Eval command, after COMPLETE

```bash
/rhome/ssing226/.conda/envs/venv/bin/python -m eval.evaluate_h2 \
  --holdout ARTVU --holdout GALAP --holdout CHEAL --holdout STEME --holdout ALOMY
```

Writes `checkpoints/h2/loso_<HOLDOUT>/eval.json`. A seed without
`COMPLETE` is recorded as missing and is not scored.

## NOT-verified

Not measured. The jobs had not finished, and eval was not run.

- In-distribution test MSE and MAE
- Held-out species MSE and MAE
- Cross-seed coverage
- Per-track size error
- Species `r` and `λ` against the offline Gompertz table
- `K` (reported later, not a LOSO pass/fail for floor-adjacent species)
- `train_dz_dt_size_std`, `z_traj/acceleration_ratio`, `val_track_mse_mean`
- Per-species `r` / `K` / `λ` variance after training
- Whether the species law moves off the softplus initialization
- `ode_nfe`, and whether any seed hits `NFE_PAUSE`
- Prefix-60 tail error (that protocol was not submitted)
