# Species-expansion design

**Date.** 2026-10-25. Design only. No `sbatch`.

Approved 2026-10-25, three-species variant. The added train tracks shift the GA3 balance: VIOAR is 131 of 174 GA3+ in the audit, and PULDY's plus arm is 13 of 274 tracks.

## Who qualifies

The D-020 bar is 120 usable tracks (`valid_track` and at least 15 frames). The near-bar band for this design is 100 to 119 usable tracks, from `logs/h2_data_audit_fullv2.csv`.

| Species | Usable | Family | In the proposed train mix | Why |
|---|---:|---|---|---|
| PLAMA | 116 | Plantaginaceae | yes | Named. No GA3+ trays in the audit (0 of 151 tracks). |
| PULDY | 109 | Asteraceae | yes | Named. Audit GA3+ is 13 of 274 tracks, a thin plus arm. |
| VIOAR | 107 | Violaceae | yes | Same gap as the two named species. Audit GA3+ is 131 of 174 tracks, so this add is mostly GA3+. |
| ACHMI | 105 | Asteraceae | no | Inside the numeric band, and it is the H1 lock species. D-020 left it out of H2. |

VEROF at 82 usable tracks is outside the band.

## Training-mix change

The five LOSO folds stay ARTVU, GALAP, CHEAL, STEME, and ALOMY. None of the new species is a fold. Every usable track of PLAMA, PULDY, and VIOAR is appended to the train split only. They do not enter the val trays that select the checkpoint, and they do not enter the held-out test trays.

Usable tracks go from 1,645 to 1,977. The train split goes from 1,151 to 1,483, about 29% more train tracks. The species table grows from 10 to 13, so this is a new initialization of the species embedding and the species law, not a fine-tune of `checkpoints/h2/`. The recipe otherwise stays the locked H1 settings: sigmoidal ODE, frozen affine start, `normalize_z0` on, no track embedding, no `K` loss.

A two-species variant, PLAMA and PULDY only, is the same design with VIOAR left out. Train tracks would be 1,376, about 20% more than 1,151. The three-species mix is the one this note costs out. Dropping VIOAR is a smaller run of the same comparison, not a different question.

## Cost

The base-wave GPU jobs ran about 1 h 16 min to 1 h 44 min, 25 jobs, roughly 40 GPU-hours, on 1,151 train tracks. A 29% larger train set is planned at about 1.3 times that wall, so about 2 hours per job and about 50 GPU-hours for 25 jobs. On the intel nodes the law-init wave took about 3 hours per job; the same 1.3 factor is about 4 hours per job and about 100 CPU job-hours. Five seeds are required for the comparison below. A one-seed pilot would be about 10 GPU-hours and would not match the published table.

## Pre-registered comparison

Score the expanded runs with `eval/evaluate_h2.py` on the same held-out trays as the base wave. Put the five-seed mean size MSE, MAE, and coverage beside the base-wave table:

| Holdout | Base-wave size MSE |
|---|---:|
| ARTVU | 0.4308 |
| GALAP | 0.4955 |
| CHEAL | 0.6699 |
| STEME | 0.3265 |
| ALOMY | 1.1850 |

The question is whether those five numbers move when the train mix includes the near-bar species. It is a side-by-side table, not a new pass/fail threshold, and it does not replace the base wave as the headline. This note does not authorize the jobs.

D-026: the five ceilings above are the shared-grid score the comparison was registered against. The own-timestamps side-by-side is in `research/log/h2_expanded_receipt.md`.
