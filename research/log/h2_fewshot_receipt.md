# H2 few-shot receipt

Approved 2026-10-25, before `sbatch`. Protocol:
`research/log/h2_fewshot_design.md`.

Each job reads `checkpoints/h2/loso_{holdout}/seed{n}/best.ckpt` and
writes `checkpoints/h2_fewshot/loso_{holdout}/seed{n}/` only. One seed
per job, seeds 0–4, holdouts ARTVU, GALAP, CHEAL, STEME, ALOMY.
Partition `intel`, 4 CPUs, 32G, 2 hours. Horizon fraction is 1.0 for
the 20 epochs and for both scores. Trainable parameters are the
held-out species-embedding row and the held-out species-law row.
Learning rate `5e-4`. No `K` loss. No validation selection. Weights &
Biases only. The score denominator is that species' existing test
trays, cold start and few-shot. It is not the full-species LOSO mean.

Adaptation trays, from the design file: ARTVU 132801 and 132803 (10
tracks), GALAP 109801 and 109802 (35), CHEAL 103801 and 103803 (14),
STEME 117801 and 117802 (24), ALOMY 101801 and 101802 (28).

Law-init held-out scoring is already in D-025 and is not an input to
this arm.
