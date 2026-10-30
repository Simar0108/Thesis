# D-027 operational amendment

**Date.** 2026-10-29, committed 2026-10-30 before any wave-2 `sbatch`. Endpoints are the ones in `research/log/d027design.md`. They are not restated in order to change them. Forensics: `research/log/d027forensics.md`, verdict filesystem-event. On 2026-10-29 the home hard quota (50 GiB) had about 3.3 MB free and Git could not write this file. On 2026-10-30 the local Weights & Biases copies, other than the twelve D-027 runs, and the non-D-027 progress-bar logs were removed. Wave 1 checkpoints and D-027 logs stayed. The quota then had room, and this commit precedes `sbatch`.

## Pause rule

The wave-1 pause fired on peak `ode_nfe` above 150 for three consecutive epochs. That is what stopped L1 ×1 seeds 0 and 1, at epochs 83 and 67, last peaks 220 and 298, epoch means 118 and 146. L1 ×1 seed 2 reached a peak of 280 for two epochs and then settled near a mean of 75 for hundreds of epochs, so the three-epoch peak rule did not fire.

The guardrail's intent is sustained integration cost. A transient peak that recovers is not that cost. Wave 2 pauses when the epoch-mean `ode_nfe` stays above 150 for three consecutive epochs. The callback default for every other trainer stays the peak rule. Only `ode/train_d027.py --wave 2` passes `measure="mean"`. A mean pause still writes `NFE_PAUSE` and does not write `COMPLETE`. There is no retune.

**Pilot finding.** L1 stiffens the dynamics early. On the two seeds the peak rule stopped, the mean was already 118 and 146 while the peak ran ahead of it. That interaction is recorded here. It is not an endpoint, and it is not a reason to change β.

## Endpoints

Unchanged. Spearman bar 0.5 on width `r`, nine training species, CHEAL excluded. Held-out own-timestamps guardrail 1.854. Counterfactual collapse 0.033 on both `pure_drop` and `residual_gap`. CHEAL only. Base-wave initialization. Frozen betas from `research/log/d027_beta.json`. Twelve jobs: arms `l1` and `activity`, levels 1 and 10, seeds 0, 1, and 2. A cell missing `COMPLETE`, or carrying `NFE_PAUSE`, is ineligible. The decision paragraph in the design is still the rule.

## One relaunch

Exactly one relaunch. A second correlated failure of the same shape closes D-027 as feasibility-negative; the pilot enters the thesis as a bounded operational result and experimentation closes for good.

Wave 1 under `checkpoints/h2resreg/loso_CHEAL/` and `checkpoints/h2resreg/score/` is a raw record. Wave 2 writes `checkpoints/h2resreg/wave2/`. `scripts/run_d027.sh` refuses. The trainer refuses `--wave 1` and refuses a seed directory that already holds a checkpoint, a sentinel, or a marker.

## Resource fix

The forensics verdict is a filesystem event, so the Slurm request stays the one in the design: intel, 32 GB, 4 CPUs, 12 hours, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, W&B only. No co-residency change. The hardening below is the logging change that goes with that verdict.

The hold was the full quota. Wave 2 writes logs, checkpoints, and W&B under that quota, and submitting into a full quota would have been the second correlated write failure. The quota has room at this commit. Wave 1 files stay.

Error capture, before that relaunch:

- `sys.excepthook` in `ode/train_d027.py` writes the full traceback to `$TMPDIR/d027_exc_<job>_<pid>.log` and to the original stderr, then chains the previous hook. The batch script copies that file to `logs/d027_wave2_exc_<job>.log` on the way out. Python is not `exec`'d, so the copy still runs after the trainer exits.
- After every validation epoch the trainer flushes stdout and appends `[d027-epoch] epoch=N validation_end` to the training log and to `epoch_markers.log` in the seed directory.

Job ids are written to `logs/d027_wave2_jobs.txt` at submit time. They are not in this file, because this file is committed before `sbatch`.
