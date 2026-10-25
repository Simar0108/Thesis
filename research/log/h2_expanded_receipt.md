# H2 species-expansion receipt

**Date.** 2026-10-25. The three-species variant in `research/log/h2_species_expansiondesign.md` was submitted after this receipt's protocol was committed at `999abe0`. Every job logged `dirty=False` on that hash, and every fold took 332 extra train tracks.

| Holdout | Seeds 0–4 |
|---|---|
| ARTVU | 30577460, 30577461, 30577462, 30577463, 30577464 |
| GALAP | 30577465, 30577466, 30577467, 30577468, 30577469 |
| CHEAL | 30577470, 30577471, 30577472, 30577473, 30577474 |
| STEME | 30577475, 30577476, 30577477, 30577478, 30577479 |
| ALOMY | 30577480, 30577481, 30577482, 30577483, 30577484 |

PLAMA, PULDY, and VIOAR are train-only. Usable counts are refused unless they are 116, 109, and 107. Species indices stay 0–9 for the original ten and become 10, 11, 12 for the three added species. The table is a fresh initialization, not a fine-tune of `checkpoints/h2/`. The five LOSO folds, the held-out trays, and the locked recipe are unchanged: 400 epochs, sigmoidal ODE, `normalize_z0` on, no track embedding, no `K` loss, affine freeze 50, checkpoint on `val_full_horizon_mse`. The held-out row stays frozen. The added rows train.

The added mix shifts the GA3 balance. VIOAR is 131 of 174 GA3+ in the audit, and PULDY's plus arm is 13 of 274 tracks.

Checkpoints: `checkpoints/h2_expanded/loso_{holdout}/seed{0..4}/` only. W&B project `latent-ode-h2-expanded`. Intel, heartbeat `logs/h2_expanded_heartbeat.log`. Twenty-five jobs. The score is `eval/evaluate_h2.py` on the same held-out trays. The base wave remains the headline. No new threshold.
