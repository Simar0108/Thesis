# H2 law-init receipt

Submitted 2026-10-23 after smoke job 30323467 printed
`K_mean=166.6126`, held-out law gradient 0, and the validation forward
ok. Training code hash `68a87c6`. The pre-registered bars are in
`research/log/h2_lawinit.md`.

Partition `intel`, 4 CPUs, 32G, 12 hours, `dopri5`. The GPU partition
was not used because a start estimate on that queue was 25 Oct. One
seed per job. Checkpoints: `checkpoints/h2_lawinit/loso_{holdout}/seed{n}/`.

| Holdout | seeds 0–4 |
| --- | --- |
| ARTVU | 30323494, 30323495, 30323496, 30323497, 30323498 |
| GALAP | 30323499, 30323500, 30323501, 30323502, 30323503 |
| CHEAL | 30323504, 30323505, 30323506, 30323507, 30323508 |
| STEME | 30323509, 30323510, 30323511, 30323512, 30323513 |
| ALOMY | 30323514, 30323515, 30323516, 30323517, 30323518 |

The first submission of those ids mostly died in the first minute. Jobs that
started while `h2_lawinit_receipt.md` was still untracked refused with a
dirty tree. Jobs that passed the git check and used Lightning’s default
CSV logger died at the end of epoch 0 with `dict contains fields not in
fieldnames`. Four of them got past that crash and are still the live
seeds for their fold: ARTVU 30323495, 30323496, 30323498 and GALAP
30323500, code `68a87c6`.

The other 21 were resubmitted after `94d3071` turned `--wandb` on.
Checked clean at startup:

| Holdout | replacement seeds |
| --- | --- |
| ARTVU 0, 3 | 30323655, 30323656 |
| GALAP 0, 2, 3, 4 | 30323657, 30323658, 30323659, 30323660 |
| CHEAL 0–4 | 30323661, 30323662, 30323663, 30323664, 30323665 |
| STEME 0–4 | 30323666, 30323667, 30323668, 30323669, 30323670 |
| ALOMY 0–4 | 30323671, 30323672, 30323673, 30323674, 30323675 |

Held-out scores are the D-025 outcome in `research/log/decisions.md`
(eval job 30569686). Four folds are worse than the base wave. CHEAL
is not. ARTVU seed 2 was scored from `best.ckpt` and has no `COMPLETE`
file.

## Commit diff 68a87c6..94d3071

```
 research/log/h2_lawinit_receipt.md | 21 +++++++++++++++++++++
 scripts/sbatch_h2_lawinit.sh       |  1 +
```

The batch-script line is `--wandb`. `ode/` is not in the diff. The
receipt file is documentation; the trainer does not load it. The
executable difference between the four survivors and the 21
resubmissions is the logger.

That file list is not logging-only, so the diff is flagged. When the
checkpoints are scored, ARTVU and GALAP means are computed per commit
and reported separately. CHEAL, STEME, and ALOMY have no `68a87c6`
survivor. A later receipt edit, `84955ea`, landed after the
resubmitted jobs had already logged `dirty=False` on `94d3071`. It
does not change the code those processes loaded.

## CSV race

Confirmed. Seven first-wave processes reached training (the four
survivors plus 30323494, 30323497, and 30323499). They created two
directories, `lightning_logs/version_4` and `version_5`, both
timestamped 2026-10-23 11:46:10. Versions 0–3 in that tree are from
April and May and are not this wave. The epoch-0 crash is concurrent
writers on one `metrics.csv`.
