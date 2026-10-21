# Context ceiling — closed (D-023)

**Date.** 2026-10-21. **Status. Final.** Not a lock headline.
H1 was not retrained. `h1_final_best` was not opened. SHA256 remains
`2498d033ea02e2df1e312a58179226b649a9d3d5c7143b2d040fc9341ef86222`.

D-023 asked whether a longer encoder context lifts the D-019 ceiling:
K=3 carries a weak track ID and no late phenotype. Phase A is the
Step-15 probe (`eval/probe_context_k.py`). Phase B trained K=9 only.
The Phase B gate failed.

## Gate

Phase B was authorized only if some K had late-phenotype val R² ≥ 0.20
or early-window track-ID test accuracy ≥ 0.20. The trained arm’s gate
is the 3-seed mean in-window test MSE inside the LSTM band
[0.194, 0.246]. Test MAE, seed-band coverage, and z0 cosine are
reporting-only. Thresholds are unchanged.

**Phase B gate: failed.** 3-seed mean in-window test MSE **0.334**
(0.33355). Seed 0 alone is 0.198, inside the band. Seeds 1 and 2 are
0.379 and 0.424.

| Seed | Test MSE | Test MAE | z0 cosine | `train_dz_dt_size_std` | Accel. ratio | Val track MSE | r std | K std |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.198 | 0.280 | 0.958 | 0.00413 | 0.887 | 0.147 | 0.0118 | 0.00061 |
| 1 | 0.379 | 0.369 | 0.951 | 0.00120 | 0.951 | 0.219 | 0.00418 | 0.00036 |
| 2 | 0.424 | 0.395 | 0.937 | 0.00324 | 0.936 | 0.243 | 0.00421 | 0.00036 |

Source: `figures/encoder_probes/d023/phaseb.json`. Commit
`d595adea892b01ff9b14cd5291c6de543a152fc5`, dirty false. Checkpoints
`checkpoints/h1bctxK/seed{0,1,2}/best.ckpt`. Jobs 29978268, 29978269,
29978270. Eval job 29978271.

Coverage of the 3-seed min/max band is **0.288** (508 / 1766 test
frame-channel pairs).

## Ceiling table

Logged in D-023 before Phase B. Late-phenotype val R² is the best of
final size and t_norm of the max size step, ridge or MLP. Every value
is negative.

| K | Early-window test logreg / MLP | Best val R² | Opens Phase B |
|---|---|---|---|
| 3 | 0.050 / 0.118 | −0.538 | no |
| 6 | 0.062 / 0.199 | −0.720 | no |
| 9 | 0.102 / **0.297** | −0.511 | yes, track ID only |

Usable split 70/15/15 at every K. Zero tracks excluded (lengths 29–214,
median 71). K=3 reproduces D-019. The file
`figures/encoder_probes/d023/probe_k.json` stores the K=6 MLP test as
0.2045. The decision that authorized training records 0.199 and trained
K=9 only. This close-out does not reopen K=6.

## Identity without an outcome

K=9 makes track identity readable: early-window MLP test accuracy
moves from 0.118 at K=3 to 0.297. That identity does not become a late
phenotype. Val R² on final size and on growth timing stays below zero
at K=3, K=6, and K=9. After the K=9 ODE is trained, z0 off-diagonal
cosine is still 0.958 / 0.951 / 0.937. Size velocity stays at the lock
scale (`train_dz_dt_size_std` 0.001–0.004). Per-track carrying capacity
inside the sigmoidal head barely moves (K std ≤ 0.0006).

The frames contain an ID the probe can read. The reconstruction
objective does not put that ID into z0, and it does not put late size
or growth timing into a linear readout of the context.

## Four test tracks (exploratory)

Scored this close-out from the three saved K=9 checkpoints, test split
only. Unweighted per-track size MSE. This split of the error was not
pre-registered.

| Track | Tray | Max σ_w | Max σ_h | n | Span (h) | Size MSE s0 / s1 / s2 | Mean |
|---|---|---|---|---|---|---|---|
| 5233 | 133803 | 304 | 305 | 64 | 973 | 0.521 / 1.095 / 1.140 | 0.919 |
| 5228 | 133804 | 270 | 241 | 58 | 901 | 0.448 / 0.787 / 0.873 | 0.703 |
| 5234 | 133802 | 234 | 247 | 53 | 899 | 0.346 / 0.651 / 0.721 | 0.573 |
| 5216 | 133805 | 258 | 224 | 53 | 899 | 0.296 / 0.577 / 0.656 | 0.510 |

σ is bbox pixels / 4, the H1 size channel. On seeds 1 and 2 these four
are the four highest test tracks. On seed 0, track 6883 (MSE 0.309)
sits between 5234 and 5216. Unweighted mean of the four is 0.403 /
0.778 / 0.847. Unweighted mean of the other eleven is 0.113 / 0.215 /
0.243.

**Exploratory diagnostic of what they share.** Not a gate, and not a
pre-registered subgroup.

- **Morphology.** They are the four largest final canopies in the
  15-track test set (max σ_w 234–304). The next track, 5177, reaches
  232, so the gap is one pixel-bin wide. Median elongation (1.15–1.53)
  and median aspect (0.71–1.06) overlap the other test tracks. Track
  6883 is a small canopy (max σ_w 54) and is a high-error track on
  seed 0, so final size is not a complete account of the error.
- **Tray.** Four trays, 133802–133805, consecutive IDs. They do not
  share one `tray_id`. Other test tracks do share trays (5175 with
  5177 on 133816; 5195 with 6883 on 133812).
- **GA3.** The parquet has no GA3 column. The H2 audit infers GA3 from
  digit 4 of `tray_id` (`8` = minus, `9` = plus) and states that the
  digit map is not in the official MFWD paper (Genze et al. 2024).
  Digit 4 is `8` on these four trays and on every other H1 test tray.
  The same audit records ACHMI as 153/153 GA3−. GA3, under that
  inference, is a property of the whole test set.

Germination dates for the four are 2021-07-30 to 2021-08-03. The other
test tracks germinate in September. That co-occurrence is part of the
same exploratory note.

## Three-arm chain

D-019 rejected the embedding shortcut. H-enc-1 failed: the lock already
runs without track embeddings, and z0 cosine stays ~0.996 (stab seed 0
probe 0.964 mean / 0.981 median). A track-ID table was not what kept
the encoder collapsed. H-enc-2, the claim that a reconstruction loss
can be met by a shared z0 because the decoder absorbs it, was left open
in `research/conclusions/encoder.md`.

D-023 rejected the starvation account. Giving the encoder nine frames
instead of three raises early-window track ID from 0.118 to 0.297.
Late-phenotype val R² stays negative, the trained K=9 model misses the
LSTM band (0.334 vs [0.194, 0.246]), and z0 cosine stays ~0.95. More
context does not give the reconstruction loss a reason to separate
tracks in z0.

D-024 confirms the same mechanism on the decoder. A Gompertz head that
reads z0 never leaves softplus initialization. The zero-init size
residual absorbs the reconstruction. E1 and E2 both fail
(`research/conclusions/growth_lawdecoding.md`).

**Confirmed mechanism: objective indifference.** Under a reconstruction
objective, per-track interpretability is unreachable from z0. Identity
that a probe can read in the frames is not an outcome the loss has to
represent.
