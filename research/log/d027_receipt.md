# D-027 launch receipt

**Date.** 2026-10-29. Committed before the twelve training jobs. Design: `research/log/d027design.md`. Frozen weights: `research/log/d027_beta.json`.

**Code under test at the smoke.** `a6ac4136182cb4d035c2d140d162b1d8bd7001c6`, dirty false. This receipt adds the beta file only. The trainer is unchanged.

## Magnitude match

Job `31373623`, intel, one CHEAL training pass, 33 batches, horizon fraction 0.3. Reference last layer drawn under `manual_seed(0)` and not installed for training. Activity scale is the seed-0 initialization.

| Quantity | Value |
|---|---:|
| L0, epoch-0 size loss | 0.46425505918293186 |
| Arm A reference L1, `P_A` | 8.283502578735352 |
| `β*_A` | 0.056045743303650905 |
| Arm B reference activity, `P_B` | 0.3188015729044946 |
| `β*_B` | 1.4562508426582061 |

Jobs use `β*` and `10 β*`. They refuse a `--beta` that differs from this file.

## Smoke

Job `31374707`, intel, exit with `SMOKE_OK`. Euler, nine training species, one 20-frame track each, CHEAL absent. No checkpoint written.

Arm A, `β*_A`:

```
[d027-smoke] check1 penalty=0
[d027-smoke] check2 penalty=8.2835 term=0.464255 beta=0.0560457
[d027-smoke] check3 heldout_grad=0.000e+00 other_min=1.223e-05 fc2_grad=1.216e-01 penalty_grad_at_zero=0.0
[d027-smoke] check4 fc2_grad=11.3137
[d027-smoke] ok arm=l1
```

Arm B, `β*_B`:

```
[d027-smoke] check1 penalty=0
[d027-smoke] check2 penalty=0.0761863 term=0.110946 beta=1.45625
[d027-smoke] check3 heldout_grad=0.000e+00 other_min=1.223e-05 fc2_grad=1.216e-01 penalty_grad_at_zero=0.0
[d027-smoke] check4 fc2_grad=0.506641
[d027-smoke] ok arm=activity
```

Check 1 is a zero penalty at the zero last layer. Check 2 is a positive penalty whose logged term equals `β` times that penalty. Check 3 is a zero held-out law gradient, a positive gradient on every trained species, a reconstruction gradient into `fc2`, and a zero penalty gradient at a zero `fc2`. Check 4 is a penalty-only gradient into `fc2` once the reference last layer is installed.

## Launch

`scripts/run_d027.sh` submits twelve intel jobs, arms `l1` and `activity`, levels 1 and 10, seeds 0, 1, and 2, then one score job with `afterany`. Checkpoints: `checkpoints/h2resreg/loso_CHEAL/{arm}_b{level}/seed{N}/`. Job ids are written to `logs/d027_jobs.txt` at submit time. They are not in this file, because this file is committed before `sbatch`.
