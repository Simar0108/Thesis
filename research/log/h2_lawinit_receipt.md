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

Do not score this wave until `best.ckpt` and `COMPLETE` exist.
