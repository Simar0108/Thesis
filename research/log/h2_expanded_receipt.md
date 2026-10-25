# H2 species-expansion receipt

**Date.** 2026-10-25. The three-species variant in `research/log/h2_species_expansiondesign.md` is the next `sbatch` of `scripts/sbatch_h2_expanded.sh`.

PLAMA, PULDY, and VIOAR are train-only. Usable counts are refused unless they are 116, 109, and 107. Species indices stay 0–9 for the original ten and become 10, 11, 12 for the three added species. The table is a fresh initialization, not a fine-tune of `checkpoints/h2/`. The five LOSO folds, the held-out trays, and the locked recipe are unchanged: 400 epochs, sigmoidal ODE, `normalize_z0` on, no track embedding, no `K` loss, affine freeze 50, checkpoint on `val_full_horizon_mse`. The held-out row stays frozen. The added rows train.

The added mix shifts the GA3 balance. VIOAR is 131 of 174 GA3+ in the audit, and PULDY's plus arm is 13 of 274 tracks.

Checkpoints: `checkpoints/h2_expanded/loso_{holdout}/seed{0..4}/` only. W&B project `latent-ode-h2-expanded`. Intel, heartbeat `logs/h2_expanded_heartbeat.log`. Twenty-five jobs. The score is `eval/evaluate_h2.py` on the same held-out trays. The base wave remains the headline. No new threshold.
