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

squeue at submit: most running on i20–i22, the rest pending on priority.
Do not score this wave until `best.ckpt` and `COMPLETE` exist.
