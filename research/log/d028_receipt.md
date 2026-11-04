# D-028 launch receipt

**Date.** 2026-11-03. Committed before the nine training jobs. Design: `research/log/d028design.md`. Frozen weight: `research/log/d028_lambda.json`.

**Code under test at the smoke.** Parent `a7d399c795fa93e5c4b86a40aecbeebb11a23b96`, dirty, because this receipt commit had not happened yet. The smoke imported the working tree this commit records. The launch script smokes the three arms again on the clean tree and only then submits.

## Frozen lambda

L0 is the D-027 value. It was not remeasured. P is `||θ_train||²` on the nine training rows of `_law_weight` for `median_bin_24h`, CHEAL row excluded. `λ* = L0 / P`.

| Quantity | Value |
|---|---:|
| L0 | 0.46425505918293186 |
| P | 1006263533568.0 |
| λ* | 4.613652822504464e-13 |

ECHCG's width Zwietering lag is −1003119.75. That one coordinate has sum of squares 1006262353920 and is 99.99988% of P. The approved norm is the sum of squares over all 9×6 training entries, so λ* is this small on purpose. At init the supervision term equals L0. The gradient on a coordinate of size θ is `2 λ* θ`: about 9e-7 on that ECHCG lag, and about 3e-10 on a K of 320 px/4. Jobs refuse a `--lambda` that differs from the file.

## Smoke

Job `31645854`, intel, exit 0, log ends `SMOKE_OK`. Euler, nine training species, one 20-frame track each, CHEAL absent. No checkpoint written.

```
[d028-smoke] param distance=1.0062635e+12 term=0.46425503 L0=0.46425506
[d028-smoke] param held_grad=0 other_min=6.73032e-06
[d028-smoke] ok arm=param
[d028-smoke] gate init size_gap=0
[d028-smoke] gate grad=0.0239075 held_grad=0
[d028-smoke] ok arm=gate
[d028-smoke] stage galap_K=212.4
[d028-smoke] stage1 residual_grad=0 law_min=0.000679713
[d028-smoke] stage2 residual_grad=0.242709
[d028-smoke] ok arm=stage
SMOKE_OK
```

Two earlier smoke attempts on the same day failed before these checks and wrote nothing under `checkpoints/h2aug/`. Job `31645570` died because the supervision target was assigned before `register_buffer`. Job `31645589` died because the smoke read `.grad` on a row view instead of the embedding weight. Both are fixed in this commit.

## Jobs

Nine CHEAL jobs, seeds 0–2, arms `param`, `gate`, `stage`. Output `checkpoints/h2aug/loso_CHEAL/<arm>/seed<N>/`. Score job depends `afterany` and writes `checkpoints/h2aug/score/summary.json`. Job ids are not in this file. They go to gitignored `logs/d028_jobs.txt`.

There is no GO criterion and no follow-up wave. The score report uses the design's reporting rule. Arm `param` Spearman is labeled "supervised, not discovered."

## NOT-verified

- The nine training jobs have not run. No endpoint number exists yet.
- The launch-script smoke on the clean tree has not run yet. It is the gate inside `scripts/run_d028.sh`.
- Home free space is checked at launch and must be at least 5 GiB. It is not copied here.
- ECHCG's lag dominance is a property of the frozen norm. It was not removed.
