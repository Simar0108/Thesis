# Research decisions

## D-008 — Per-track parameter identifiability abandoned for H1

**Date.** 2026-09-26 (before Step 9 runs).

**Decision.** Per-track interpretable parameters (r, K, μ, λ, ν, t0) are
abandoned for Hypothesis 1. They are a documented negative result and
future work, not part of the H1 claim.

**H1 is.** `checkpoints/h1_final_best/best.ckpt` (pre-lag Neural ODE)
+ discrete baselines on the same irregular sampling + statistics
(Wilcoxon on per-track size MSE, val and test).

**H1 is not.** Identifiable per-track kinetic parameters.

**Why.** Six rounds (Steps 3–8) failed with distinct, measured root
causes: shared-constant heads, gradient starvation / z0 cosine ~0.996,
bounded ceiling vs unbounded explosion, lag-gate 5× regression,
K-in-window unidentifiable, Zwietering sat-on-init. Wilcoxon vs
`h1_final_best` on Step 8 T4: p 0.98–0.998, worse on every seed.

**Pointer.** `research/log/negativeresults.md`, `logs/step8_receipt.md`,
`logs/step7_receipt.md`.

**Invariants unchanged.** `hybrid_loss` color_mask, `xy_loss_weight=0`,
affine decoder freeze/scale, `normalize_z0` ON, `ode_nfe<60`, do not
overwrite `h1_final_best`. Track embeddings remain H1-only.

---

## D-009 — H1 weights frozen; identity is checksum

**Date.** 2026-09-26.

**Decision.** Do not retrain or overwrite `h1_final_best`. The working
tree has no usable git HEAD (`git_hash=NO_REPO`, dirty=True). Training
jobs must pass `--allow-dirty`. The durable identity of the locked
model is the file checksum, not a commit.

| Field | Value |
|---|---|
| Path | `checkpoints/h1_final_best/best.ckpt` |
| Bytes | 5,863,020 |
| SHA256 | `2498d033ea02e2df1e312a58179226b649a9d3d5c7143b2d040fc9341ef86222` |
| Twin | byte-identical to `checkpoints/h1final_epoch60_artifact/best.ckpt` |
| git_hash | `NO_REPO` |
| Best-val | this file **is** `best.ckpt`; no last-epoch twin is on disk |

`multi_best_valmse_maize-100-h1-final2.ckpt` is not the lock.

---

## D-010 — Three clean ODE seeds; lock excluded from the mean

**Date.** 2026-09-26.

**Decision.** Train three new `StableSigmoidal` seeds on Maize 70/15/15
using the *checkpoint* hyperparameters of `h1_final_best` (`phys_loss_weight=0.2`,
no track embedding, `normalize_z0` on, horizon 0.3→1.0 over epochs
100–250, 400 epochs). Write under `checkpoints/h1_seed{0,1,2}/`. Do not
overwrite `h1_final_best`.

The locked file remains a named artifact and checksum identity. It is
**not** one of the three seeds and is **not** in the 3-seed mean: that
run used an 80/20 split and the current test tracks were in its train
set.

**Why.** Step 9 Table 1 compared one contaminated ODE checkpoint to
three clean baseline seeds. Seed-matched ODE variance is required before
any H1 generalization sentence.

**Outcomes.** Jobs 29114600–602 completed. `best.ckpt` epochs: seed0=19,
seed1=0, seed2=0 (all before horizon ramp at epoch 100). Eval job
29115924. Clean 3-seed mean (model of record): val 0.398±0.176, test
0.582±0.335. Leaked reference: val 0.222, test 0.215. Contamination
(leaked − clean): val −0.177, test −0.366. Wilcoxon: ode_clean is
**worse** than LSTM/GRU/Transformer on val and test (all p>0.96).
Tables: `figures/h1_lock/table1_v2.csv`, `table2_v2.csv`.

---

## D-011 — Drop-protocol headline is eval-only

**Date.** 2026-09-26.

**Decision.** The 20/40/60% × 3 drop-seed size-MSE suite is evaluation
only (`eval/evaluate_drop.py`). It reuses the context-only query from
`ode/compare_models.py` so dropped-frame ground truth never enters the
encoder. It is not the lock table. If the ODE shows no advantage, report
that; do not retune.

**Outcomes.** 3-seed ODE has no drop-protocol advantage (test means
~0.60–0.63 vs LSTM ~0.22–0.25). ode_s0 alone is comparable to LSTM
(~0.18–0.20 across 20/40/60%). Protocol not retuned.
`figures/h1_lock/drop_summary.csv`, `drop_curves.png`.

---

## D-012 — Extrapolation is prefix-train / tail-eval

**Date.** 2026-09-26.

**Decision.** Extrapolation trains on the first 60% of each train (and
val-monitor) timeline (`--train-time-frac 0.6`) and scores the last 40%
of val/test. Twelve jobs: ODE × 3 seeds + LSTM/GRU/Transformer × 3.
Wilcoxon on per-track tail size MSE. This is not the lock table. If the
ODE loses, that goes in the paper.

**Outcomes.** Jobs 29114603–614 completed. ode_clean test tail mean 2.27
vs LSTM 0.97–1.13 (p=0.99997, d≈+2.0). **ODE loses.** Paper sentence
required. `figures/h1_lock/extrap_summary.csv`, `extrap_curves.png`.

---

## D-013 — Matched-rollout scoring asymmetry is small

**Date.** 2026-09-26.

**Decision.** Re-score ODE seeds post-context only (frames after index
2) to match baseline AR scoring. Report full − post-context. Do not
retune the headline protocol.

**Outcomes.** Leaked test: full 0.215 vs post 0.226, Δ=−0.011. Seed 0
test Δ=−0.009. The ~0.01 gap does not explain Step 9’s GRU test
difference (~0.15). `figures/h1_lock/matched_rollout.csv`.

---

## D-014 — Checkpoint on full-horizon val; epoch<20 is TRAINING FAILURE

**Date.** 2026-09-28.

**Decision.** Jobs 29114600–602 selected `best.ckpt` on ramping
`val_track_mse_mean` (`_get_horizon_fraction` → slice `[:horizon_T]`).
No separate full-horizon val was logged. Seed best epochs 19/0/0 are
short-horizon minima (hfrac=0.30), not optimizer blow-ups. Reconstructing
the first epoch with `val_horizon_frac=1.0` (epoch 250) gives val MSE
0.296/0.265/0.263, then worse to 0.393/0.363/0.358 at epoch 399.

Going forward: log `val_full_horizon_mse` every epoch (horizon forced
to 1.0; training curriculum unchanged), checkpoint on that, evaluate
EMA weights (decay 0.999). Any run with best-val epoch < 20 is a
TRAINING FAILURE and is excluded from architecture comparisons.

**Stab jobs** write `checkpoints/h1_stab_seed{0..4}/`. Do not overwrite
`h1_final_best` or `h1_seed{0,1,2}`.

**Outcomes (2026-09-29, Step 11c).** Five seeds converged (best epoch
399/399/399/399/399). Restage jobs 29203514/515 recovered seeds 3–4
after a W&B artifact quota kill; eval loaded `best-v1.ckpt` (highest
epoch). `evaluateh1` job 29203599: ode_clean val 0.156 / test 0.245 vs
lstm_clean 0.204 / 0.218, gru_clean 0.242 / 0.370. Two-sided Wilcoxon
vs LSTM test **p=0.048** (ODE worse, d=+0.30); one-sided p_less=0.979
does not support an ODE win. GRU test win stands (p_less=3.05e-5,
d=−1.39). Eval loaded EMA `state_dict` (Lightning writes raw weights
to `current_model_state`). W&B `val_full_horizon_mse` minimum is epoch
399 on all five runs, including restage. Prefix-60 ODE trains are not
in this outcome (dirty-tree refuse 29203633). Step 10 tables live in
`figures/h1_lock/step10_quarantined/`. Gate: do not lock the original
H1 sentence. Pointer: `research/conclusions/h1_lock.md`,
`logs/step11c_receipt.md`.

---

## D-016 — Lock remains model of record; pathreg λ=0.1 is an ablation

**Date.** 2026-10-01.

**Decision.** `h1_stab_seed{0..4}` (EMA, full-horizon selection, 5/5
epoch 399) remains the H1 model of record. In-window: ode_clean val
0.156 / test 0.245 vs lstm_clean 0.204 / 0.218, two-sided Wilcoxon vs
LSTM test p=0.048 (ODE worse, d=+0.30). Prefix-60 tail: ODE 1.869 vs
LSTM ~1.014. Do not replace the lock with a pathreg checkpoint.

Pathreg λ=0.1 in-window test 0.201 is **test-selected post hoc** after
seeing the three-λ stopping table. It is reported as an ablation only
and is **not eligible as the headline ODE**. Identity collapse is not
broken (z0 cosine 0.970 / 0.977 / 0.941 vs lock ~0.996). Do not tune λ.

Jobs 29301136–41 collided on empty `lambda_tag` (`h1_pathreg_l_seed`).
Versioned files on disk: `best.ckpt`=λ=0.01, `best-v1`=λ=0.1,
`best-v2`=λ=1.0. Step 12 re-scores λ=1.0 in-window (`best-v2`) and
λ=0.1 prefix-60 (`best-v1`) into unique `--out-dir`s. Wrapper tags are
inline `.4g` (no `ode.pathreg` import). Launch graph is in-window then
`afterok` extrap per λ.

**Invariants unchanged.** `h1_final_best` read-only. `figures/h1_lock`
not written by pathreg repair.

---

## D-017 — NCDE pre-registration (written before training)

**Date.** 2026-10-01. **Kill date.** 2026-10-25.

**Arm.** Neural CDE: `dz/dt = f_θ(z, X(t)) X'(t)` with cubic Hermite
X over `[σ_w, σ_h, t_norm]`. Knots are the **context frames only**
plus a **hold knot at t_norm=1**. Size is held after the last
observation; the time channel is the identity `X_t=t`, `X'_t=1` on
the full odeint span so the tail cannot freeze (`dz/dt = f·0`).
Encoder, affine decoder, `hybrid_loss`
color_mask, `xy_loss_weight=0`, `normalize_z0` ON, dopri5 1e-6 reused.
Writes `checkpoints/h1_ncde_seed{0..4}/` and `*_extrap60`. Does not
write `h1_final_best` or `h1_stab`.

**Protocol.** Maize 70/15/15, 5 seeds, EMA 0.999, checkpoint on
`val_full_horizon_mse`, fail if best epoch < 20. Same H1_HP as stab
except the RHS.

**Primary endpoint (pre-registered).** Prefix-60 tail test MSE beats
LSTM (~1.014): 5-seed ODE/NCDE mean < LSTM clean tail mean, reported
with two-sided Wilcoxon. This is the only success criterion for
replacing the lock on extrapolation.

**Secondary endpoint (pre-registered).** In-window test mean inside
the LSTM seed band [0.194, 0.246] (lstm_s0/s1/s2 test means).

**Report regardless of outcome.** If not converged by 2026-10-25
(best-val epoch < 20 on any seed, or jobs still running), stop and
document. Do not retune the CDE after seeing the endpoints.

**Pointer.** `ode/ncde.py`, `ode/train_ncde.py`, `scripts/run_ncde.sh`.

### D-017 outcome — 2026-10-02 launch (jobs 29349037–29349049)

**Verdict. Endpoints not scored.** All 10 training jobs (5 in-window +
5 prefix-60) launched clean (`git_hash=73cbaf6`, `dirty=False`) on
A100 and died in `configure_optimizers` before epoch 0. No
`best.ckpt`, no `nfe_history.jsonl`, no `ode_nfe`. Eval jobs 29349048
and 29349049 ran because `run_ncde.sh` / `run_ncde_extrap.sh` lack
`set -e` and exit 0 after the Python crash; they discovered **0 NCDE
seeds**. Wilcoxon, z0 cosine, and both D-017 endpoints are therefore
undefined. Kill date remains 2026-10-25. This is a plumbing miss, not
a CDE result — do not treat it as a failed endpoint.

**Crash.** `AttributeError: 'NeuralCDEFunc' object has no attribute
'late_head'` at `OverfitLightning.configure_optimizers` (bytecode
`ode/__pycache__/overfit_test.cpython-310.pyc` line 152). The
three-group Adam split unconditionally reads `ode.late_head`.
`StableSigmoidalODEFunc` / Zwietering expose that alias;
`NeuralCDEFunc` is a matrix field and does not.

**Not written.** `h1_final_best` and `h1_stab` untouched. Lock SHA256
unchanged.

---

## D-017a — Restore sourceless Step-6 modules; NCDE two-group Adam

**Date.** 2026-10-04.

**Hygiene.** `ode/__pycache__` had 10 orphaned `.pyc` files (no sibling
`.py`): `model`, `training_loop`, `overfit_test`, `train_multi` (3.10
+ 3.9) and `hypothesis_one_final` (3.10 + 3.9). The four 3.10 files
were the live trainer (`_pyc_bootstrap`). They were never in git.
`decompyle3` / `uncompyle6` cannot read 3.9/3.10 here; `pycdc` gave a
broken skeleton. Sources were reconstructed from 3.10 disassembly +
inspect signatures + the pycdc docs, then checked against the archived
bytecode.

**Restored (committed).** `ode/model.py`, `ode/training_loop.py`,
`ode/overfit_test.py`, `ode/train_multi.py`. CLI `main()` on overfit /
train_multi is a refuse stub; classes used by H1/NCDE/pathreg are
source-complete. `hybrid_loss` color_mask / pad_mask gating matches
the archived pyc (oracle test). Affine scale/bias still start frozen.
`xy_loss_weight` default stays 0. `normalize_z0` default stays True.

**Archived, not imported.**
`research/archive/step6_bytecode/{model,training_loop,overfit_test,train_multi}.cpython-310.pyc`
+ `SHA256SUMS`.

**Deleted, not restored.** `hypothesis_one_final` 3.10/3.9 pyc (May
2022 / 13:08 2026-09-24, not on the H1 path). `scripts/run_hypothesis_one.sh`
now refuses. Stale 3.9 copies of the four restored modules deleted.

**Launcher guard.** `assert_no_sourceless_bytecode()` runs from
`assert_clean_or_allowed`. `_pyc_bootstrap` imports `.py` only.

**Sentinel.** Train writes `COMPLETE` only after `best.ckpt` exists and
NFE did not pause. Eval wrappers `set -euo pipefail`. Per-seed
`COMPLETE` + `best.ckpt` is the gate: incomplete seeds are skipped.
Zero survivors refuse. Five survivors write `figures/ncde/` (protocol).
Fewer than five write `figures/ncdediagnostic/` and are labeled
PARTIAL. Sweep submits eval with `afterany`, not `afterok`. Mid-run
kill leaves no `COMPLETE`; that seed is skipped.

**Optimizer (D-017a).** `NCDELightning.configure_optimizers`: group 1 =
encoder/decoder/affine (+ non-net CDE params) at `lr`; group 2 =
`NeuralCDEFunc.net` at `lr`. No `late_head` group. Do not alias `net`
as `late_head`.

**Not a CDE retune.** Kill date closed by D-017-close (2026-10-04).
D-017 never produced a 5-seed COMPLETE set. Do not relaunch.

### D-017 outcome — 2026-10-04 launch (jobs 29396492–29396503)

**Verdict. Endpoints not scored.** Clean tree `git_hash=05e01d3`,
`dirty=False`. D-017a optimizer worked (no `late_head`). Five of ten
trainers wrote `COMPLETE` (in-window 0–2, prefix-60 0–1). Five hit
`NFE_PAUSE` (`peak>150` for 3 consecutive epochs) and exited 1.
Eval jobs 29396502 / 29396503 were `afterok` and stayed
`DependencyNeverSatisfied`; cancelled 2026-10-04. Surviving seeds were
scored as a PARTIAL diagnostic under `figures/ncdediagnostic/` (n=3
in-window / n=2 prefix-60). That diagnostic is **not** D-017: no
5-seed mean, no Wilcoxon, no `beats_every_baseline`.

**NFE.** Completing seeds also had isolated peaks of 220–250; they
never held `peak>150` for 3 epochs. Last-epoch means on COMPLETE
seeds were 92–126.

**Not written.** `h1_final_best` and `h1_stab` untouched.

---

## D-018 — SUPERSEDED — smoothed-control NCDE (not launched)

**Status. SUPERSEDED by D-017-close on 2026-10-04.** Drafted the same
day as a conditional 5+5 under a GP / kernel-smoothed control. Never
pre-registered. Never submitted.

**Rationale for not launching.** The PARTIAL diagnostic prefix-60 test
tails (1.873 / 1.868) already miss LSTM ~1.014 and sit on the locked
ODE tail (1.869). In the extrapolation tail the CDE control degenerates
to the identity time channel, so tail dynamics are a latent ODE
(D-017-close). Smoothing the in-window interpolant cannot create a
tail advantage the lock does not already have. Raising the NFE limit
to finish seeds 2–4 is the D-017 kill condition.

**Not written.** No D-018 jobs, checkpoints, or figures.

---

## D-017-close — NCDE arm closed

**Date.** 2026-10-04. **Status. Final.**

**Decision.** Close the Neural CDE arm. Do not launch D-018. Do not
raise the NFE limit. Do not retune the CDE. Keep the lock
(`h1_stab_seed{0..4}` model of record; `h1_final_best` SHA256
`2498d033ea02e2df1e312a58179226b649a9d3d5c7143b2d040fc9341ef86222`).
D-017 kill date is closed.

**How it missed.** Two parts, both measured.

1. **Endpoint miss on surviving seeds.** Prefix-60 COMPLETE seeds 0–1
   have test **tails** 1.873 and 1.868
   (`figures/ncdediagnostic/extrap_tail_per_seed.csv`). The
   pre-registered primary was a 5-seed mean below LSTM ~1.014
   (0.969 / 1.133 / 0.940). The n=2 diagnostic already sits ~0.85
   above that bar. In-window COMPLETE test 0.198 / 0.269 / 0.240 vs
   LSTM band [0.194, 0.246] is mixed and is not a 5-seed secondary.
   These numbers are PARTIAL (n=3 / n=2). They are not a D-017
   Wilcoxon and are not a headline.

2. **NFE-budget incompatibility on the rest.** Five of ten trainers
   wrote `NFE_PAUSE` (`peak>150` for 3 consecutive epochs) and have no
   `COMPLETE`. Isolated peaks on COMPLETE seeds still reached 220–250.
   The budget did what D-017 asked; the cubic-Hermite control on noisy
   size is too expensive under dopri5 `1e-6`.

The pre-registered 5-seed protocol never completed. This is a closed
negative result, not a failed 5-seed Wilcoxon.

**Mechanistic note (tail degeneration).** After the last context
frame the size channels are held (`X'_w = X'_h = 0`) and the time
channel is the identity (`X_t = t`, `X'_t = 1`; `ode/ncde.py`
`apply_identity_time_channel`). Then
`dz/dt = f_θ(z, X(t)) X'(t)` has a nonzero product only on the time
column, which is a latent ODE in `z`. Prefix-60 tail MSE parity with
the lock is therefore structural: NCDE 1.868 / 1.873 vs lock ODE
**1.869** (`figures/h1_lock/extrap_summary.csv` ode_s0–s4 test mean).
It is not seed noise and it is not an NCDE win.

**Fit-end evidence (COMPLETE + paused).**

| Arm | Seed | Sentinel | Epochs | `val_full` | z0 cosine | `train_dz_dt_size_std` | last NFE mean/peak | max consec peak>150 |
|---|---|---|---|---|---|---|---|---|
| in | 0 | COMPLETE | 400 | 0.155 | 0.981 | 0.053 | 108 / 136 | 2 |
| in | 1 | COMPLETE | 400 | 0.187 | 0.980 | 0.033 | 98 / 118 | 1 |
| in | 2 | COMPLETE | 400 | 0.167 | 0.979 | 0.029 | 126 / 148 | 2 |
| in | 3 | NFE_PAUSE | 240 | 0.350 | 0.979 | 0.014 | 126 / 166 | 3 |
| in | 4 | NFE_PAUSE | 150 | 0.443 (best ep 0) | 0.978 | 0.004 | 110 / 154 | 3 |
| ex | 0 | COMPLETE | 400 | 0.0305 (prefix val) | 0.958 | 0.035 | 92 / 118 | 2 |
| ex | 1 | COMPLETE | 400 | 0.0307 (prefix val) | 0.959 | 0.022 | 98 / 142 | 2 |
| ex | 2 | NFE_PAUSE | 233 | 0.043 | 0.969 | 0.009 | 134 / 160 | 3 |
| ex | 3 | NFE_PAUSE | 351 | 0.036 | 0.965 | 0.033 | 136 / 160 | 3 |
| ex | 4 | NFE_PAUSE | 262 | 0.038 | 0.966 | 0.016 | 138 / 160 | 3 |

Prefix `val_full` is in-window on the 60% prefix, not the tail.
`head/r` / `head/K` are NaN (CDE `net`). z0 cosine stays collapsed
(~0.98 in-window, ~0.96 prefix).

**Pointer.** `research/conclusions/ncdearm.md`.
`figures/ncdediagnostic/` stays labeled PARTIAL. Do not promote it
into `figures/h1_lock/` or the paper Results.

---

## D-019 — Encoder-collapse probes (pre-registered before launch)

**Date.** 2026-10-04. **Written before Probe 1 or Probe 2 numbers.**

**Context.** z0 off-diagonal cosine is ~0.996 on the lock ODE and
0.96–0.98 on NCDE. Three hypotheses:

- **H-enc-1 (shortcut).** Track-ID embeddings carry identity and
  starve the encoder.
- **H-enc-2 (objective indifference).** The decoder absorbs a shared
  z0; the loss does not need identity.
- **H-enc-3 (information ceiling).** The K=3 context frames
  (`σ_w`, `σ_h`, `Δt`) do not contain track identity.

**Probe 1.** Small probes, no ODE train. Features = first K=3 context
frames as `[σ_w, σ_h, Δt]` (9-D). Maize 100-track official split.

- **1a.** 100-way track ID. Logistic regression + a small MLP
  (one hidden layer, 32 units). Chance = 1/n_tracks.
  Official context is one vector per track: report in-sample
  accuracy. Early-window protocol: consecutive triples inside the
  first 20% of each timeline; 70/30 window split, stratified by
  track. **Succeed** if official in-sample acc ≥ 0.20 **or**
  early-window test acc ≥ 0.10. **Chance-level fail** if official
  in-sample acc < 0.10 **and** early-window test acc < 0.05.
- **1b.** Late-stage targets from the same official 9-D context:
  final size `0.5(σ_w+σ_h)` at the last frame, and t_norm of the
  max size increment. Ridge + the same small MLP. Track-wise
  70/15/15. **Succeed** if val R² ≥ 0.20 on either target.
  **Chance-level fail** if val R² ≤ 0.05 on both.

Probe 1 **succeeds** if 1a or 1b succeeds. Probe 1 **fails at
chance** if both fail.

**Probe 2.** One in-window seed, stab recipe (EMA 0.999,
`val_full_horizon_mse`, `normalize_z0` on, `xy_loss_weight=0`),
with the track-embedding table removed. Report z0 cosine and
`val_full_horizon_mse`. **Material drop:** cosine falls by ≥ 0.05
from the lock (~0.996 → ≤ 0.946).

The locked stab recipe already has `use_track_embed=False` and no
`track_embedding` tensors (`h1_stab_seed0`). If that remains true
at launch, **do not retrain an identical 400-epoch seed**. Probe 2
is the existing stab seed 0 (eval-only z0 + recorded val). A
duplicate train is not an ablation.

**Gate (this paragraph is the decision rule).**

1. Probe 1 fails at chance → **close the encoder thread**. H-enc-3
   stands. H2 is species-as-input conditioning, not a richer
   encoder. Write that as a finding. Do not launch a contrastive
   z0 arm.
2. Probe 1 succeeds **and** Probe 2 drops cosine by ≥ 0.05 → one
   contrastive-z0 arm (TS2Vec-style instance discrimination), 3
   seeds, kill date 2026-10-25. Bar: cosine < 0.90 **and**
   in-window test inside the LSTM band [0.194, 0.246]. Not launched
   until this gate is logged.
3. Any other pattern (Probe 1 succeeds, Probe 2 does not drop;
   or Probe 2 is the existing no-embed stab and cosine stays
   ~0.996) → H-enc-1 is rejected. Do not launch contrastive z0.
   Encoder identifiability remains unsolved; do not retune the
   lock.

**Invariants.** `hybrid_loss` color_mask, `xy_loss_weight=0`,
affine freeze/scale, `normalize_z0` ON, default
`StableSigmoidalODEFunc`, `h1_final_best` read-only SHA256
`2498d033ea02e2df1e312a58179226b649a9d3d5c7143b2d040fc9341ef86222`.
No sweeps. No training beyond Probe 2 until the verdict is written
here.

**Pointer.** `eval/probe_encoder_collapse.py`,
`eval/probe_embed_ablation.py`, `figures/encoder_probes/`.

---

## D-019 outcome — H-enc-1 rejected; no contrastive arm

**Date.** 2026-10-04 (probes). **Logged.** 2026-10-06. Numbers from
`figures/encoder_probes/probe1.json` and `probe2.json`. Not a lock
headline. **Gate 3.** Contrastive-z0 is **not launched**.

**Probe 1.** n=100 Maize tracks. Chance 1a = 0.01.

| Protocol | Statistic | Bar | Call |
|---|---|---|---|
| 1a official in-sample | logreg = 1.0, MLP = 1.0 | succeed ≥ 0.20 | succeed (memorization: one 9-D vector per track) |
| 1a early-window test | logreg = 0.050, MLP = 0.118 (n_test=440) | succeed ≥ 0.10 | succeed on MLP only |
| 1b val R² final size | ridge = −1.58, MLP = −12.7 | succeed ≥ 0.20; fail ≤ 0.05 | chance-fail |
| 1b val R² t_max_growth | ridge = −0.54, MLP = −17.7 | same | chance-fail |

Probe 1 **succeeds** on 1a. 1b is a chance-level fail: K=3 context
does not predict held-out late size or growth timing.

**Probe 2.** Existing `h1_stab_seed0` (`use_track_embed=False`, no
`track_embedding` tensors, **not retrained**). Eval-time z0
off-diagonal cosine **0.964** (median 0.981, n=70). Lock reference
0.996. Drop 0.032 < 0.05 bar → **not a material drop**.
`train_dz_dt_size_std` = 0.004. Recorded seed-0 `val_full_horizon_mse`
mean 0.147 (lock table; not remeasured). `h1_final_best` SHA256
`2498d033ea02e2df1e312a58179226b649a9d3d5c7143b2d040fc9341ef86222`
untouched.

**Verdict.** Probe 1 succeeds and Probe 2 does not drop cosine.
**H-enc-1 is rejected.** Embeddings were already off on the lock and
z0 stays collapsed. Encoder identifiability remains unsolved. Do not
retune the lock. Do not launch contrastive z0. H-enc-2
(objective indifference) is the remaining live hypothesis; H-enc-3
is live for late-stage targets and weakly falsified for track ID
inside early windows.

---

## D-021 — H1 lock species is ACHMI, not maize

**Date.** 2026-10-06. Provenance correction. Not an H2 pre-registration
(D-020 stays unwritten). No retraining.

**Fact.** `metrics_with_features.parquet` has no `species` column.
`--species Maize` is a silent no-op. Every row is `label_id=ACHMI`
(*Achillea millefolium*, yarrow). `gt.csv` ACHMI block is byte-count
identical in rows/tracks/trays (8,953 / 153 / 25) and `bbox_id` set.
SHA256 of the parquet remains
`97d6c35ddb755fedeab7bf61c2364eaa3cd2a16de1ba777b9e061308ef9ad286`.

**H1 results stand.** All lock comparisons are internal to the same
100-track ACHMI split. Numbers in `figures/h1_lock/` do not change.
Paper/docs that say “Maize 70/15/15” are wrong on the species name
and must be corrected in text only. Do not retrain
`h1_stab_seed{0..4}` or overwrite `h1_final_best`
(SHA256 `2498d033ea02e2df1e312a58179226b649a9d3d5c7143b2d040fc9341ef86222`).

**Tray leakage (stated limitation).** The official H1 length split is
plant/`track_id`-disjoint (train∩val∩test empty) but **not
tray-disjoint**: train∩test = 12 shared trays, train∩val = 8,
val∩test = 5. D-020 (when written) will specify tray-aware splitting
for H2. Do not retrofit the H1 lock split.

**Pointers.** `logs/h2_dataaudit.md`, `logs/h2_data_auditfull.md`.

**Extractor recovered (2026-10-06).** Source is GitHub
`origin/main` commit `a538b36`, files `explore_achmi.py`,
`explore_achmi_growth.py`, `explore_achmi_visuals.py`. SHA256 of
`explore_achmi_growth.py`:
`a829c6acba0abd9fe349cd45213d889f4a5af140c9339714d624d753d5d95ee3`.
No-color rerun matches `valid_track` IDs (105) and geometry; parquet
SHA256 `97d6c35d…9ad286` is **not** reproduced (needs JPEGs +
skimage). Do not copy the parquet under `data/` until byte match.
Not reconstructed. D-020 still unwritten.

**D-021 addendum — extractor verification, Branch B (2026-10-08).**
Color+skimage rerun on `bluejay` (pid 79128, finished). Raw output
`/scratch/ssing226/mfwd/verify/metrics_with_features.parquet`.

| Check | Lock | Verify | Match |
|---|---|---|---|
| SHA256 | `97d6c35d…9ad286` | `fbc64576…9b37b2` | no (parquet footer) |
| rows / tracks | 8953 / 153 | 8953 / 153 | yes |
| n≥15 | 122 | 122 | yes |
| valid_track IDs | 105 | 105 | **identical** |
| valid frames | 8219 | 8219 | yes |
| geometry + timestamps + derived size | — | — | yes (atol 1e-8) |
| color on 3884 lock-non-NA rows | — | — | yes (exact) |
| color on 5069 lock-NA rows | NA | filled | lock IMAGE_ROOT had 11/25 trays |
| `track_quality_score` | 0.6–1.4 | 1.4–1.8 | object-bool `~` quirk |

`valid_track` / geometry match ⇒ not Branch C. File hash and raw
quality/color differ ⇒ not Branch A. **Branch B resolved:**
`postprocess_lock_parity()` in `data/explore_achmi_growth.py` masks
the 14 trays the lock never saw and replays object-bool `~`
(`~True==-2`, `~False==-1`). After that, all 50 columns match lock
at value equality. The postprocess is **off** for H2 extraction
(complete images). Quality scores are not an inclusion input;
`valid_track` + `≥15` is. D-020 still unwritten.

---

## D-022 — H1 textual freeze tagged `v-h1-final`

**Date.** 2026-10-08. Docs only. No retraining. D-020 still unwritten.

**Decision.** Tag the H1 textual-finalization commit as the H1
model-of-record freeze. Checkpoints stay on disk; this decision
records identity only.

| Field | Value |
|---|---|
| Tag | `v-h1-final` (annotated) |
| Message | `H1 model of record, textual finalization` |
| Commit | `72d3009ada7730ed281bab0de187be59bdfe9d94` |
| Tag object | `538c2eeb3d4ab6de00e55ee5b0f59952445cd014` |
| Prior freeze | `v-thesis-freeze-candidate` → `c563024c7e6d0ce119c5fcba33951f2e07c1dada` |
| Decision log SHA256 at tag | `fe02c17a2d3d3a3b735ce316684005085a47772c7159426dd0e029006ee359b1` |

HEAD at the tag is a descendant of `c563024` (NCDE close), `17fdb1f`
(`h1-lock`), D-019, and D-021. The tree advanced after the candidate
freeze with encoder probes, the ACHMI species correction, and Tasks
1–3 of the H1 textual pass. This D-022 entry and
`research/log/h1_archivemanifest.md` are committed *after* the tag;
they inventory it and are not inside the tagged tree.

**Not written.** No file under `checkpoints/`. D-020 unwritten.
`h1_final_best` SHA256 unchanged
`2498d033ea02e2df1e312a58179226b649a9d3d5c7143b2d040fc9341ef86222`.

**Pointer.** `research/log/h1_archivemanifest.md`.

### D-022 addendum — remote push (2026-10-08)

`origin/main` advanced `704d841..4bf7fb7`
(`4bf7fb7e4e99652692510fa9fd420d33c0c47b96`). Annotated tag
`v-h1-final` pushed. Remote peel `refs/tags/v-h1-final^{}` =
`72d3009ada7730ed281bab0de187be59bdfe9d94`. Tag object
`538c2eeb3d4ab6de00e55ee5b0f59952445cd014`.
`v-thesis-freeze-candidate` left in place at `c563024`; not deleted
or moved.

---

## D-023 — Context-length sweep, Phase A gate (K=9 opens Phase B)

**Date.** 2026-10-14. Extension arm. H1 lock is not retrained.
`h1_final_best` was not opened.

**Question.** Probe 1b found no late-phenotype signal in K=3 context.
Does a longer context lift that ceiling?

**Protocol.** Same Step-15 probes as D-019 (`eval/probe_context_k.py`):
first K frames of z-scored `[σ_w, σ_h, Δt]`, early-window track ID
(logreg and MLP, 70/30 inside the first 20%), late phenotype (final
size and t_norm of max size step; ridge and MLP) on the official
70/15/15 split. Tracks with fewer than K+15 frames would have been
dropped. None were: the 100-track set is 29–214 frames (median 71),
so every K keeps 70/15/15. Unfiltered K=3 reproduced the D-019
early-window test (logreg 0.050, MLP 0.118, n_test=440) and the ridge
val R² values (−1.584 final size, −0.538 t_max).

**Gate, unchanged.** Phase B only if some K has late-phenotype val
R² ≥ 0.20, or early-window track-ID test accuracy ≥ 0.20. The track-ID
number is the better of the two Step-15 classifiers. In-sample
accuracy is not the test.

| K | Usable (tr/va/te) | Excluded | Early-window test logreg / MLP | Best val R² | Gate |
|---|---|---|---|---|---|
| 3 | 70/15/15 | 0 | 0.050 / 0.118 | −0.538 | no |
| 6 | 70/15/15 | 0 | 0.062 / 0.199 | −0.720 | no |
| 9 | 70/15/15 | 0 | 0.102 / **0.297** | −0.511 | **yes, track ID** |

Late phenotype stays below zero at every K. The ceiling on final size
and growth timing did not lift. K=9 clears the track-ID bar on the
MLP only (0.297 ≥ 0.20). K=6 MLP test is 0.199, under the bar.
**Phase B is K=9.**

### Reporting addendum (no gate changes)

In Phase B receipts, report alongside the pre-registered metrics:

(a) test MAE per seed (scale-interpretable companion to MSE),

(b) seed-ensemble interval coverage: fraction of held-out observations
within the cross-seed min/max predictive band.

These are descriptive only. All pass/fail logic remains as originally
specified. For this arm that is the 3-seed mean in-window test MSE
inside the LSTM band [0.194, 0.246]. z0 cosine is reported and is not
a gate. The same addendum is in `research/log/d024_design.md`; D-024's
E1/E2 bars are not changed.

**Phase B launch.** Stab recipe, `n_context_frames=9` only. Checkpoints
`checkpoints/h1bctxK/seed{0,1,2}/`. Jobs 29959243, 29959244, 29959245.
Eval job 29959246 waits on all three and writes
`figures/encoder_probes/d023/phaseb.json`. Numbers are not in this
entry until that file exists.

**Not verified.** Phase B test MSE, test MAE, ensemble coverage, z0
cosine, `train_dz_dt_size_std`, acceleration ratio, and per-track r/K
variance. `h1_final_best` SHA256 was not recomputed. Tray overlap is
unchanged.

### D-023 addendum — launcher failure (2026-10-15)

**Failed jobs.** 29959243 (seed 0, 6 s), 29959244 (seed 1, 2 s),
29959245 (seed 2, 1 s), all FAILED 1:0 on gpu08. No `best.ckpt`, no
`COMPLETE`. Eval 29959246 was `DependencyNeverSatisfied` and was
cancelled. `h1_final_best` was not opened. The Phase A table above
is unchanged.

**Root cause, three parts.**

1. `LD_PRELOAD=/tmp/libcuda_stub.so` leaked from the login-node submit
   environment. The compute node has no such file. The dynamic linker
   ignored it. That alone did not exit the job.
2. `conda` is not on the batch `PATH`, so `conda activate venv` failed
   and `CONDA_PREFIX` was never set.
3. The script then created W&B directories under `/scratch/ssing226/`.
   That path is not writable on gpu08 (`TMPDIR` was reset to `/tmp`
   for the same reason). `set -e` killed the job on `mkdir`. Python
   never started.

**Fix.** `scripts/batch_env.sh` is sourced by the batch scripts:
`LD_PRELOAD` unset, `TMPDIR=/tmp`, W&B under the repo `wandb/` tree,
interpreter `/rhome/ssing226/.conda/envs/venv/bin/python`. D-023 no
longer passes `--allow-dirty`. `ode/train_h1_seed.py` logs `ode_nfe`
from epoch 0 and writes `COMPLETE` only when `best.ckpt` exists and
the NFE budget did not pause. `scripts/run_h1bctx.sh` runs
`ode.smoke_h1bctx` (one CPU validation step at K=9) before `sbatch`.
Gate unchanged: 3-seed mean in-window test MSE in [0.194, 0.246].
z0 cosine, test MAE, and seed-band coverage stay reporting-only.
Kill date 2026-10-25.

---

## D-024 — Gompertz parameter-decoding arm (Phase A approved)

**Date.** 2026-10-14. Phase B code and launch are not approved.
`h1_final_best` was not opened. SHA256 remains
`2498d033ea02e2df1e312a58179226b649a9d3d5c7143b2d040fc9341ef86222`.

**Phase A.** Offline fits of Verhulst, Gompertz, the Yin et al. 2003
beta-sigmoid, and the Liu et al. 2018 NSG on all 100 H1 tracks, both
size channels. Script: `eval/fit_growth_curves_d024.py`. Table:
`figures/d024/curve_fits.csv`. Summary: `figures/d024/summary.json`.
Design: `research/log/d024_design.md`.

Selection is median prefix-60 tail MSE, not in-sample R² (Thomas, Yen
& Vesk 2019: best-fitting is rarely best-predicting).

| Form | Median in-sample R² | Median tail MSE (px²) | Best tail (of 200) |
|---|---|---|---|
| Verhulst | 0.965 | 3577 | 50 |
| NSG | 0.963 | 4932 | 5 |
| Gompertz | 0.961 | **1533** | **104** |
| Beta-sigmoid | 0.956 | 2611 | 41 |

The two rankings disagree on 150/200 series. **Core = Gompertz**, a
three-parameter sigmoid with an explicit upper bound `K`.

**K is not identified in-window.** Median `K / y_max = 9.7`. About 48%
of Gompertz fits sit on the 12× ceiling (0.475 of series; 0.48 on
`σ_w`, 0.47 on `σ_h`). An E2 failure on `K` is pre-attributed to that
window non-identifiability. The Spearman bar stays `> 0.5`. `K` is not
dropped from the head after the correlation is seen.

**Phase B approval (2026-10-14).** Endpoints, unchanged:

- **E1.** 3-seed mean prefix-60 tail test MSE `< 1.869` (lock ODE).
  LSTM tail mean 1.014 (D-012) is a stretch comparison, reporting
  only. The bar stays 1.869.
- **E2.** Spearman `> 0.5` on `r` and on `K`, both channels, decoded
  from the in-window seeds against the full-series offline Gompertz
  fits, all successfully fit tracks. Test-only Spearman (`n = 15`) is
  reported and is not the gate.

The 2×2 outcome matrix is pre-registered in `d024_design.md`. E2 is
also a probe of D-019: the head reads collapsed `z0` (cosine ~0.996
on the lock, 0.964 on stab seed 0). E2 passing means that residual
variance still carries a decodable per-track signature.

Reporting only, no gate change: test MAE per seed, and the fraction of
held-out observations inside the 3-seed min/max band. In-window test
MSE and `z0` cosine are reported the same way.

**Paper note.** NSG (Liu et al. 2018, R² > 0.98 on biomass of eight
crops) ranks last on ACHMI canopy tails (median tail MSE 4932 px²,
`K / y_max` about 0.98). In-sample fitting success does not transfer
to partial-window forecasting.

**H2 note for D-020. No action.** Best growth form is
species-dependent. For cattle weight, Gompertz or von Bertalanffy is
preferred for some genotypes and the logistic for others. If H2 finds
Gompertz failing on a species’ morphology, the next comparators are
von Bertalanffy and Richards. If interpretability is the bottleneck,
use the Tjørve & Tjørve (2017, PLoS ONE 12:e0178691)
reparameterization, where each Gompertz parameter controls one curve
characteristic. D-020 stays unwritten.

**Not started.** No `ode/` or `scripts/` edit for this arm. No
`checkpoints/h1_d024_seed*`. E1, E2, MAE, coverage, in-window MSE, and
`z0` cosine are unmeasured. Kill date 2026-10-25: an endpoint still
unmeasured on that date is reported unmeasured. The file plan in
`d024_design.md` waits for a separate go before any edit.

---

## D-024 addendum — sanity-check failure (2026-10-15)

**Failed jobs.** All six Phase B submissions exited before epoch 0.
No `best.ckpt`, no `COMPLETE`, no `NFE_PAUSE`. `h1_final_best` and
`h1_stab_seed*` were not written. Every job logged
`git_hash=abeca8c56fee38ed7b873646972389276bf3b499` and `dirty=False`.

| Job | Protocol | Seed | Exit |
|---|---|---|---|
| 29959992 | in-window | 0 | FAILED 1:0 |
| 29959995 | in-window | 1 | FAILED 1:0 |
| 29959996 | in-window | 2 | FAILED 1:0 |
| 29959999 | prefix-60 | 0 | FAILED 1:0 |
| 29960030 | prefix-60 | 1 | FAILED 1:0 |
| 29960062 | prefix-60 | 2 | FAILED 1:0 |

**Root cause.** `set_sigma_stats` was called from `on_fit_start`.
Lightning runs the sanity validation inside `_run_sanity_check` before
the fit loop calls that hook. The first validation step entered the
Gompertz branch and raised `RuntimeError: gompertz_readout requires
train-only sigma stats via set_sigma_stats`. The guard caught a real
ordering bug.

**Fix.** Train-only σ mean and std are copied in `ode/train_d024.py`
immediately after `MultiTrackLightning` is constructed, from the fitted
train transformer, before `trainer.fit`. The `on_fit_start` copy is
removed. The RuntimeError in the Gompertz branch stays. `scripts/run_d024.sh`
runs `python -m ode.smoke_d024` and only then submits
`scripts/sbatch_d024.sh`. Recipe, thresholds, `NFEBudgetCallback`, and
the E1/E2 bars are unchanged. E1 and E2 are still unmeasured. Kill date
2026-10-25 stands.

---

## D-023 closed — gate failed (2026-10-21)

The "numbers are not in this entry" line in the Phase B launch
paragraph is superseded by this close-out. Thresholds are unchanged.
`h1_final_best` was not opened.

**Gate failed.** 3-seed mean in-window test MSE **0.334** (0.33355)
against the LSTM band [0.194, 0.246]. Seed 0 alone is 0.198, inside
the band. Seeds 1 and 2 are 0.379 and 0.424. Late-phenotype val R²
stays negative at K=3, K=6, and K=9. The mechanism finding stands:
K=9 raises early-window track ID from 0.118 to 0.297, and the trained
model still has z0 cosine 0.958 / 0.951 / 0.937. Identity in the
frames is not an outcome of the reconstruction loss.

Reporting only: test MAE 0.280 / 0.369 / 0.395. Seed-band coverage
0.288 (508 / 1766). Eval-time `train_dz_dt_size_std` 0.00413 / 0.00120
/ 0.00324. Acceleration ratio 0.887 / 0.951 / 0.936. Per-track r std
0.0118 / 0.00418 / 0.00421. Per-track K std ≤ 0.00061.

**Jobs.** First wave 29959243, 29959244, 29959245 failed, and eval
29959246 was cancelled (launcher addendum above). Successful resubmit,
commit `d595adea892b01ff9b14cd5291c6de543a152fc5`, dirty false:
29978268, 29978269, 29978270 (seeds 0, 1, 2, `n_context_frames=9`).
Eval 29978271.

**Artifacts.** `figures/encoder_probes/d023/phaseb.json`,
`figures/encoder_probes/d023/probe_k.json`,
`checkpoints/h1bctxK/seed{0,1,2}/best.ckpt`. Conclusion:
`research/conclusions/contextceiling.md`. The K=6 MLP test stored in
`probe_k.json` is 0.2045. The Phase A table above records 0.199 and
authorized K=9 only. K=6 was not trained.

---

## D-024 closed — E1 and E2 failed, arm closed (2026-10-21)

The "Not started" paragraph in the 2026-10-14 entry, and the "E1 and
E2 are still unmeasured" line in the sanity-check addendum, are
superseded by this close-out. The E1 bar stays 1.869. The E2 bar stays
Spearman `> 0.5`. `h1_final_best` was not opened.

**Outcome cell: arm closed.** E1 failed and E2 failed.

- **E1.** Prefix-60 tail test MSE 2.394 / 2.402 / 2.398, mean
  **2.398**, against 1.869. Tail MAE 1.383 / 1.386 / 1.384.
- **E2.** All-track Spearman (`n = 100`), seeds 0 / 1 / 2: r width
  0.013 / −0.098 / −0.012; K width −0.118 / 0.015 / 0.014; r height
  0.162 / 0.132 / 0.077; K height 0.058 / 0.047 / −0.039. Means
  −0.032 / −0.030 / 0.124 / 0.022. Seed 2 is scored and does not move
  the means. Test-only `n = 15` is under 0.5 on every channel
  (largest 0.464) and is not the gate.

**Mechanism.** The Gompertz head stayed in the softplus
initialization. Epoch-399 in-window K mean is 0.810 / 0.713 / 0.696
px/4 (epoch 0 was 0.756 / 0.679 / 0.673) against an offline median K
of 1302 px/4. r/day is 13.4 / 14.1 / 14.4 against an offline median
near 0.028. Acceleration ratio moved from ~0.004 at epoch 0 to
0.73–0.79 at epoch 399 while K stayed under 1 px/4, so the zero-init
residual supplied the size path. `train_dz_dt_size_std` at epoch 399
is 0.00514 / 0.00378 / 0.01144. Val track MSE 0.592 / 0.615 / 0.625.
NFE peaks 70 / 94 / 82. No `NFE_PAUSE`.

Reporting only: in-window test MSE 0.829 / 0.862 / 0.882. z0 cosine
mean 0.884 / 0.781 / 0.827 (medians 0.944 / 0.885 / 0.922). 3-seed
min/max coverage of the prefix-60 tail is 0.0. Median offline
`K / y_max` is 9.67, and 0.475 of Gompertz fits sit on the 12×
ceiling. That precondition stands. The head never varied K across
tracks (K std 0.029 / 0.053 / 0.033).

**Jobs.** First wave 29959992, 29959995, 29959996, 29959999, 29960030,
29960062 failed in sanity validation (addendum above), commit
`abeca8c`. Successful resubmit, commit
`d595adea892b01ff9b14cd5291c6de543a152fc5`, dirty false: in-window
29978232, 29978235, 29978236 (seeds 0, 1, 2); prefix-60 29978237,
29978238, 29978261 (seeds 0, 1, 2).

**Artifacts.** `figures/d024/phaseb.json`,
`figures/d024/curve_fits.csv`, `figures/d024/summary.json`,
`checkpoints/h1_d024_seed{0,1,2}/best.ckpt`,
`checkpoints/h1_d024_seed{0,1,2}_extrap60/best.ckpt`. Conclusion:
`research/conclusions/growth_lawdecoding.md`. Design:
`research/log/d024_design.md`.

The forward pointer is species-level parameters in H2. D-020 stays
unwritten. No H2 training. Kill date 2026-10-25 is unchanged and is
not a new measurement. The three-arm chain (D-019 shortcut rejection,
D-023 starvation rejection, D-024 decoder-side confirmation) is in
both conclusion documents. Confirmed mechanism: objective
indifference. Per-track interpretability is unreachable from z0 under
a reconstruction objective.

---

## Data-quality exclusion — VICVI tray 119901 (2026-10-21)

One VICVI track, tray `119901`, 32/32 frames. Every filename is
`VEROF`-named. The length-only audit had already flagged this track
as the single VICVI foreign-tray record. Post-extraction confirmation
is `logs/h2_foreign_trays.csv` and `logs/h2_data_audit_fullv2.md`.

**Excluded from all H2 analysis**, as a mislabeled volunteer tray.
The inclusion bar does not save it: VICVI has 1 usable track
(`valid_track` and ≥15 frames), which is below ≥120. The exclusion
stands even if that bar is later revisited. Dropping tray 119901
leaves 0 VICVI tracks. VEROF's own table is unchanged by this
exclusion (0 foreign frames, 82 usable, also below the bar). No
training.

**D-020 file.** `research/log/d020design.md` is written and is not
approved for launch. Pooled-K sensitivity is
`logs/h2_gompertzsensitivity.md`. No `sbatch`. No H2 checkpoint.

---

## D-025 — H2 law-init launch failure and provenance (2026-10-23)

D-020's approval is the status line in `research/log/d020design.md`
(2026-10-21). The "not approved" sentence in the VICVI entry above is
the pre-approval note.

The scientific bars stay the ones written in `research/log/h2_lawinit.md`
before the first `sbatch`. This entry records the launch failure and
the mixed commits. It does not score the wave. Held-out comparison
waits until all 25 law-init jobs have `best.ckpt` and `COMPLETE`.

**What was pre-registered.** Initialize the nine training species from
the 24 h pooled Gompertz (`r` per hour, `K` in px/4, Zwietering `λ`).
Leave the held-out row at zero and frozen. Freeze `size_residual` for
epochs 0–49. No `K` loss. Pass bar: mean Spearman of network width `r`
against offline width `r`, trained species only, at least 0.5, and
five-seed held-out size MSE no higher than the base wave (ARTVU
0.4308, GALAP 0.4955, CHEAL 0.6699, STEME 0.3265, ALOMY 1.1850).

**Two failure mechanisms, first submission.** Smoke 30323467 passed
(`K_mean=166.6` px/4, held-out law gradient 0). The 25 training jobs
30323494–30323518 then split:

1. Jobs that reached `assert_clean` while
   `research/log/h2_lawinit_receipt.md` was still untracked exited
   immediately with `REFUSE: dirty or missing git tree`.
2. Jobs that passed the git check used Lightning's default CSV logger,
   because `scripts/sbatch_h2_lawinit.sh` at `68a87c6` did not pass
   `--wandb`. Seven processes reached training and created only
   `lightning_logs/version_4` and `version_5`, both at 11:46:10. The
   shared `metrics.csv` rewrite raised `dict contains fields not in
   fieldnames` at the end of epoch 0.

**Four survivors, still the live seeds for their slots.** They passed
the git check on `68a87c6` and got past the CSV crash: ARTVU seeds 1,
2, 4 (30323495, 30323496, 30323498) and GALAP seed 1 (30323500).

**Resubmission.** `94d3071` adds `--wandb` to the law-init batch
script. The other 21 seeds were resubmitted as 30323655–30323675 and
logged `dirty=False` on that hash. CHEAL, STEME, and ALOMY are
entirely on `94d3071`. ARTVU and GALAP are mixed. The job table is
`research/log/h2_lawinit_receipt.md`.

**Provenance.** `git diff 68a87c6 94d3071` is not training code. It is
the receipt file plus one batch-script line, `--wandb`. `ode/` is
unchanged. Because the diff is not logging-only as a file list, the
ARTVU and GALAP fold means are reported per commit when the
checkpoints are scored. They are not pooled across `68a87c6` and
`94d3071`.

**Process change.** Receipts are committed before `sbatch`. H2
training now refuses to start without `--wandb`, so the CSV fallback
cannot run again. Rule file: `.cursor/rules/research-ode.mdc`.

Base-wave LOSO numbers and the counterfactual that authorized this
wave are unchanged: eval job 30323264, counterfactual mean pure size
drop 0.132 on all 25 seeds. Diagnostics:
`research/log/h2_losodiagnostic.md`. Positioning:
`research/conclusions/noveltypositioning.md`.

## D-025 outcome — held-out scored (2026-10-25)

Eval job 30569686. Same scorer as 30323264, checkpoints under
`checkpoints/h2_lawinit/`. No threshold was moved.

**Validation, already measured at fit time.** Five-seed best
`val_full_horizon_mse` on the nine training species: ARTVU 0.432,
GALAP 0.453, CHEAL 0.473, STEME 0.410, ALOMY 0.395. Base-wave
validation on the same folds was 0.530, 0.606, 0.656, 0.555, 0.592.

**Spearman.** Width `r` against the 24 h offline `r`, trained species
only, is 0.917, 0.923, 0.893, 0.900, 0.950 by fold (mean 0.92). The
bar was 0.5. This is initialization-anchored agreement: the head
stayed near the offline `(r, K)` it was given. `K` moved by tenths of
a px/4. It is not evidence that training discovered the ranking.

**Lambda.** A species whose offline rate is near zero makes the
Zwietering lag explode, because `λ_zw = λ_inf − 1/r`. ECHCG is about
−1,003,120 h in every law-init checkpoint, identical across seeds, so
it is the initialization and not a fitted lag. It is not a pass/fail
quantity. The same sentence is limitation 3 in
`research/log/d020design.md`.

**ARTVU seed 2.** Job 30323496 trained 400 epochs. The gate printed
`best_epoch=199 class=converged`. `best.ckpt` validation MSE is
0.4336. The process then crashed in `CSVLogger.finalize` during
teardown. The weights are the checkpoint that was scored. No
`COMPLETE` file was written, and none is invented here. Status in
`eval.json` is `scored_without_complete`.

**Held-out size error.** Five-seed means, including that checkpoint.
The ceiling is the base-wave five-seed held-out size MSE.

| Holdout | Law-init MSE | MAE | Coverage | Median track | Ceiling | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ARTVU | 0.8252 | 0.7319 | 0.0050 | 0.601 | 0.4308 | worse |
| GALAP | 1.2232 | 0.7791 | 0.0103 | 0.752 | 0.4955 | worse |
| CHEAL | 0.5860 | 0.6257 | 0.0247 | 0.472 | 0.6699 | no worse |
| STEME | 1.1492 | 0.8215 | 0.0273 | 0.949 | 0.3265 | worse |
| ALOMY | 2.9737 | 1.2027 | 0.0130 | 1.647 | 1.1850 | worse |

ARTVU without seed 2 is MSE 0.8363 and MAE 0.7397. The two means
differ by 0.011, which is not within 0.01. Coverage is 0.0050 either
way. Both sit well above 0.4308, so the fold verdict does not flip.

`68a87c6` versus `94d3071` does not flip a fold either. ARTVU's three
older seeds average 0.791 and the two resubmitted seeds average
0.876. GALAP seed 1 is 1.189 against 1.232 for the other four.

The pre-registered comparison is per fold. Four folds are worse.
Law-init does not replace the base wave. CHEAL is the one fold that
cleared its ceiling. No retune.

## Experimental record closed (2026-10-25)

Experimentation stops. The headline held-out configuration is the H2
base wave: five-seed size MSE 0.4308 / 0.4955 / 0.6699 / 0.3265 /
1.1850 on ARTVU, GALAP, CHEAL, STEME, ALOMY (eval 30323264). The last
two runs, baselines and the three-species expansion, were scored and
do not move that headline. No threshold was edited.

| Arm | Outcome |
| --- | --- |
| H1 lock | Frozen. SHA256 `2498d033ea02e2df1e312a58179226b649a9d3d5c7143b2d040fc9341ef86222`. Excluded from means (D-009, D-010). |
| H1 clean ODE | In-window test 0.245 against LSTM 0.204 / 0.218. Prefix-60 tail mean 2.27, above the LSTM tail (D-012, D-014). |
| NCDE | Closed negative. The 5-seed protocol did not finish. Surviving tails 1.873 and 1.868 against LSTM ~1.014. Five of ten trainers hit `NFE_PAUSE` (D-017-close). |
| Encoder probes | H-enc-1 rejected. No contrastive arm (D-019). |
| Context length | Gate failed. In-window test mean 0.334 against the LSTM band [0.194, 0.246]. Coverage 0.288 (D-023). |
| Gompertz head | E1 failed (tail mean 2.398 against 1.869) and E2 failed (Spearman under 0.5). `K` stayed near 0.7 px/4 (D-024). |
| H2 base LOSO | Headline. Eval 30323264. Coverage 0.069 / 0.164 / 0.086 / 0.255 / 0.146. |
| H2 law-init | Four folds worse than the base ceilings. CHEAL 0.5860 is the one fold under its ceiling. Not the headline (D-025). |
| H2 few-shot | Test-tray MSE drops on all five folds. The moves above 0.01 are ARTVU −0.021 and CHEAL −0.076. Not the full-species LOSO denominator. |
| H2 GA3 | Counted for all ten species. CHEAL width is the only channel with both strata off the bound. The digit-4 map stays inferred. |
| H2 prefix-60 tail | Last 40% of the full-horizon checkpoints is 1.60–2.02 times the full-horizon MSE. Job 30573336. |
| H2 persistence | All-frame MSE 0.9816 / 1.4933 / 0.7647 / 1.2441 / 3.0320. Context frames are zero error in that column. |
| H2 LSTM | All-frame MSE 0.3021 / 0.3817 / 0.1638 / 0.2127 / 1.1831. Same context caveat. Jobs 30577455–30577459, score 30609468. Reporting only. |
| H2 species expansion | Side-by-side below. Jobs 30577460–30577484, eval 30614611. Base wave stays the headline. |
| ARIMA | Unscored. No implementation. |

**Expansion, beside the base wave.** Five-seed means from
`eval/evaluate_h2.py`. The scorer's z-score is the original
nine-species train split.

| Holdout | Base MSE | Expanded MSE | Expanded MAE | Coverage | Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARTVU | 0.4308 | 0.3980 | 0.4718 | 0.1776 | −0.033 |
| GALAP | 0.4955 | 0.5054 | 0.4702 | 0.1336 | +0.010 |
| CHEAL | 0.6699 | 0.4304 | 0.4982 | 0.0758 | −0.239 |
| STEME | 0.3265 | 0.3364 | 0.3868 | 0.1931 | +0.010 |
| ALOMY | 1.1850 | 1.4189 | 0.7257 | 0.1542 | +0.234 |

Last-epoch expansion diagnostics, five-seed means: `train_dz_dt_size_std`
0.044 / 0.051 / 0.029 / 0.048 / 0.062, acceleration 0.63 / 0.70 / 0.67 /
0.66 / 0.72, `val_track_mse_mean` 0.740 / 0.653 / 0.740 / 0.696 / 0.636,
species `r` std 0.164 / 0.169 / 0.185 / 0.147 / 0.219 per day, `K` std
0.035 / 0.035 / 0.037 / 0.031 / 0.039, `λ` std 0.45 / 0.47 / 0.50 /
0.42 / 0.56 hours, NFE 56.7 / 62.0 / 60.0 / 70.0 / 58.3. Order is
ARTVU, GALAP, CHEAL, STEME, ALOMY. No `NFE_PAUSE`. Final-epoch NFE is
above 60 on three folds. Nothing was retuned.

**Artifact index.** Conclusions: `research/conclusions/h1_lock.md`,
`encoder.md`, `ncdearm.md`, `contextceiling.md`,
`growth_lawdecoding.md`, `noveltypositioning.md`, `conclusions.md`.
H2 record: `research/log/d020design.md`, `h2_launchreceipt.md`,
`h2_losodiagnostic.md`, `h2_lawinit.md`, `h2_lawinit_receipt.md`,
`h2_fewshot_design.md`, `h2_fewshot_receipt.md`, `h2ga3effects.md`,
`h2_prefix60.md`, `h2_baseline_status.md`, `h2_baseline_receipt.md`,
`h2_species_expansiondesign.md`, `h2_expanded_receipt.md`. Eval JSON:
`checkpoints/h2/loso_*/eval.json`, `checkpoints/h2_lawinit/loso_*/eval.json`,
`checkpoints/h2_fewshot/loso_*/seed*/score.json`,
`checkpoints/h2_prefix60/loso_*.json`,
`checkpoints/h2_baselines/persistence.json`,
`checkpoints/h2_baselines/loso_*/lstm_score.json`,
`checkpoints/h2_expanded/loso_*/eval.json`.

The next step is the writeup scaffold. No further training.

## Sparsity stress — ODE and LSTM (2026-10-26)

Eval only. Protocol fixed in `research/log/h2_sparsitystress.md` before the job. Full cadence was not rerun. Sparse levels keep the first three frames, then every second frame, every third frame, or a seed-0 50% drop of the later frames. Post-context size MSE is the primary sparse number. The degradation ratio defined for both models is all-frame sparse divided by the published all-frame number. A smaller ratio is the more graceful side. Job `30816616`, exit 0.

The ODE all-frame ratio is smaller than the LSTM all-frame ratio on 1 of 5 folds at every level. That fold is ALOMY. The ODE does not degrade more gracefully than the LSTM on this comparison.

| Level | ODE all-frame ratios | LSTM all-frame ratios |
| --- | --- | --- |
| Every second frame | 2.029, 1.952, 2.102, 1.876, 0.962 | 0.522, 1.287, 0.659, 1.295, 1.190 |
| Every third frame | 1.925, 1.769, 1.968, 1.795, 0.862 | 0.535, 1.224, 0.641, 1.309, 1.122 |
| Random 50%, seed 0 | 2.012, 2.000, 2.125, 1.954, 0.983 | 0.555, 1.282, 0.662, 1.146, 1.181 |

Order is ARTVU, GALAP, CHEAL, STEME, ALOMY. Per-seed ranges, post-context values, and the LSTM post-context ratios are in the protocol file. No threshold was edited. No checkpoint was written.

## CORRECTION — sparsity denominator (2026-10-26)

The pre-declared result above is retained. It used the published batched-scorer denominators, and that table is unchanged. The context encoder reads exactly the first three frames, and those frames are kept at every level. Under that account the forecast does not depend on how many later frames are present, so a ratio far from 1.0 against the published denominator is on the evaluation side: the published ODE number integrated a batch on the longest track's time grid, and the sparse number used one track at a time.

Job `30833178` rescored the 25 base-wave ODE checkpoints at full cadence on that one-track path. Exit 0, 2 min 45 s. This is the missing post-context denominator.

| Holdout | Published all | Per-track all | Per-track post |
| --- | ---: | ---: | ---: |
| ARTVU | 0.4308 | 0.8849 | 0.9358 |
| GALAP | 0.4955 | 0.9993 | 1.1217 |
| CHEAL | 0.6699 | 1.4829 | 1.6365 |
| STEME | 0.3265 | 0.6482 | 0.7022 |
| ALOMY | 1.1850 | 1.2006 | 1.3284 |

| Level | All ratio, published denom | All ratio, per-track denom | Post ratio, per-track denom |
| --- | --- | --- | --- |
| Every second frame | 2.029, 1.952, 2.102, 1.876, 0.962 | 0.988, 0.968, 0.949, 0.945, 0.950 | 1.043, 1.077, 1.041, 1.020, 1.044 |
| Every third frame | 1.925, 1.769, 1.968, 1.795, 0.862 | 0.937, 0.877, 0.889, 0.904, 0.851 | 1.036, 1.056, 1.046, 1.037, 1.005 |
| Random 50%, seed 0 | 2.012, 2.000, 2.125, 1.954, 0.983 | 0.979, 0.992, 0.960, 0.984, 0.970 | 1.032, 1.099, 1.049, 1.060, 1.062 |

Order is ARTVU, GALAP, CHEAL, STEME, ALOMY. On each fold the per-track all-frame ratio is below the published-denominator ratio. Those per-track all-frame ratios run from 0.851 to 0.988, and the per-track post-context ratios run from 1.005 to 1.099. ALOMY is the fold where the two denominators already agree. Seed ranges are in `research/log/h2_sparsitystress.md`. No threshold was edited. No checkpoint was written.

## D-026 — Scorer discrepancy (2026-10-26)

The held-out size MSEs in the entries above are the shared-grid score. The own-timestamps score in this entry is the headline from here on. Semantics were written in `research/log/d026_scorer.md` before the job. The defensible call for this model is one track integrated on that track's own timestamps. The batched call, `t[lengths.argmax()]` for every track in a batch of 32, was an optimization.

The sparsity stress was a secondary check. It scored sparse tracks one at a time and divided by a full-cadence number from the shared grid. Re-deriving that full cadence on each track's own timestamps moved four of the five headline folds by about a factor of two. A change of aggregation and of path had changed what the headline number meant, and that showed up only because the same quantity was derived a second way. The protocols and the job receipts were on disk before those runs. The mechanism chapter still has to contain a section on evaluation integrity. This entry does not write that section, and it does not open the writeup.

Job `30847467`, exit 0, 7 min 40 s. On ARTVU seed 0 the longest track, 5499, agrees across the two paths to `4.3e-6`. The shortest track that shares a batch with a longer one, 5426, differs at frame 0 and has own-grid MSE 1.743 against shared-grid MSE 0.025. The half-length track in the first batch, 5283, differs at frame 0 and has own-grid MSE 0.492 against shared-grid MSE 0.089. Frame tables are in the D-026 file.

**Base wave.** Five-seed own-timestamps means. Shared-grid means sit in the second column so the earlier entries stay readable.

| Holdout | Own-timestamps MSE | Shared-grid MSE | MAE | Coverage | Median track | In-distribution MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARTVU | 0.8849 | 0.4308 | 0.7762 | 0.0541 | 0.8412 | 0.8152 |
| GALAP | 0.9993 | 0.4955 | 0.7869 | 0.1033 | 0.8593 | 0.8165 |
| CHEAL | 1.4829 | 0.6699 | 1.0141 | 0.0510 | 1.4018 | 0.8604 |
| STEME | 0.6482 | 0.3265 | 0.6449 | 0.1134 | 0.5541 | 0.6447 |
| ALOMY | 1.2006 | 1.1850 | 0.8273 | 0.0985 | 0.9758 | 0.5718 |

**Law-init.** Both sides own-timestamps. Delta is law-init minus base. The D-025 count, higher on four folds and lower on CHEAL, is the shared-grid count.

| Holdout | Law-init | Base | Delta |
| --- | ---: | ---: | ---: |
| ARTVU | 0.6545 | 0.8849 | −0.230 |
| GALAP | 1.0027 | 0.9993 | +0.003 |
| CHEAL | 0.4785 | 1.4829 | −1.004 |
| STEME | 0.8844 | 0.6482 | +0.236 |
| ALOMY | 2.4917 | 1.2006 | +1.291 |

Law-init is lower on ARTVU and CHEAL, higher on STEME and ALOMY, and higher by 0.003 on GALAP.

**Expansion.** Both sides own-timestamps. The shared-grid deltas were −0.033, +0.010, −0.239, +0.010, +0.234.

| Holdout | Expanded | Base | Delta |
| --- | ---: | ---: | ---: |
| ARTVU | 1.0106 | 0.8849 | +0.126 |
| GALAP | 0.8681 | 0.9993 | −0.131 |
| CHEAL | 1.3141 | 1.4829 | −0.169 |
| STEME | 0.5990 | 0.6482 | −0.049 |
| ALOMY | 1.1593 | 1.2006 | −0.041 |

Expanded MSE is higher on ARTVU and lower on the other four folds. This entry does not appoint a new headline configuration. It replaces the denominator the earlier appointment used.

**Few-shot.** Test trays only. The five-seed mean is lower after adaptation on every fold. Deltas are −0.049, −0.127, −0.119, −0.052, −0.001. Seeds lower: 5/5, 5/5, 5/5, 5/5, 2/5. The shared-grid deltas were −0.021, −0.001, −0.076, −0.009, −0.004.

**LSTM and persistence.** Batch size 1 reproduces the published scores (LSTM within `1.6e-7`, persistence exactly). Against the own-timestamps ODE, LSTM all-frame and post-context are lower on all five folds. Persistence all-frame is lower on CHEAL (0.7647 against 1.4829) and higher on the other four. Context frames remain zero error in the LSTM and persistence all-frame columns.

The prefix-60 tail was not rescored. Its ratio stays a shared-grid ratio. No threshold was edited. No checkpoint was written. Detail, seed ranges, and the not-verified list are in `research/log/d026_scorer.md`.

### D-026 addendum — in-distribution tests and the canopy list (2026-10-27)

Job `31096022` scored law-init and expansion on the nine-species test trays, one track at a time. Exit 0, 5 min 25 s. The base-wave column is job `30847467`. Shared-grid means are the published `indist_mse_mean`.

| Holdout | Law-init own | Law-init shared | Expansion own | Expansion shared | Base own | Base shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARTVU | 0.5017 | 0.5317 | 1.0893 | 0.5911 | 0.8152 | 0.5448 |
| GALAP | 0.4328 | 0.4667 | 0.9833 | 0.5370 | 0.8165 | 0.5027 |
| CHEAL | 0.4527 | 0.4900 | 1.1733 | 0.5833 | 0.8604 | 0.5495 |
| STEME | 0.4359 | 0.4650 | 0.7816 | 0.5326 | 0.6447 | 0.4902 |
| ALOMY | 0.3856 | 0.4299 | 0.8007 | 0.5524 | 0.5718 | 0.5176 |

The own-timestamps mean is higher than the shared-grid mean on every base-wave fold and every expansion fold, and lower on every law-init fold.

The own-timestamps worst five were re-read for canopy size. Seventeen of the 25 tracks sit below their species' 15th percentile of track-maximum width. The three tracks above the 90th percentile are all ALOMY, including 8856 at 545.8 px/4, the species maximum. The shared-grid sentence that the worst tracks are the large canopies describes that ranking. The track table is in `research/log/h2_losodiagnostic.md`.

The evaluation-integrity subsection, with the mechanism, the three-track decomposition, the corrected tables, and the both-denominators policy, is in `research/conclusions/noveltypositioning.md`. Provenance is this entry.
