# D-027 wave 1 forensics

**Date.** 2026-10-29. Read-only. No training job was submitted from this file. Wave 1 checkpoints under `checkpoints/h2resreg/loso_CHEAL/` were not opened for writing, deleted, or replaced. The score file `checkpoints/h2resreg/score/summary.json` is the eligibility NO-GO from job `31375544`. Its Spearman, held-out MSE, and counterfactual fields are NaN because no seed had `COMPLETE`.

**Verdict. Filesystem-event.** The binding limit is the home-directory quota, not the node disk W&B sampled and not the 32 GB cgroup.

Process memory stayed near 0.8 GB on every run, including through 15:48–16:14. That is not a climb to the 32 GB request, and Slurm did not record `OUT_OF_MEMORY` or signal 9. W&B's `dm-0` series is the compute-node root disk. It stayed at 28% full and its counters barely moved, so it does not show the collapse. The trainers' logs, heartbeats, checkpoints, and W&B files are on GPFS home. That filesystem has a hard user quota of 50 GiB. A reading on 2026-10-30 00:36 PDT, `mmlsquota -u ssing226 home`, shows 52,425,472 KB used of a 52,428,800 KB hard limit, about 3.3 MB free, no grace, and no file-count quota. The same evening as the deaths, `du` of the home directory was already 51 GB. Ten jobs on i18 and i19 died together while writing that shared quota. Small heartbeat appends kept landing. The multi-megabyte Slurm logs stopped on exact mebibyte boundaries, which is what a rejected large write looks like once the remaining quota is smaller than the next buffer.

## What was already known

Twelve trainers started at 13:39 on commit `4923a2d`, dirty false. L1 ×1 seeds 0 and 1 exited 0 on the pre-registered peak pause (epochs 83 and 67, last peaks 220 and 298, means 118 and 146) and wrote `NFE_PAUSE` without `COMPLETE`. The other ten failed between 15:48:51 and 16:14:45. Five exited `120:0` with the Slurm log cut off mid-validation at an exact mebibyte boundary. Five exited `1:0` with `Error in sys.excepthook` and no surviving exception text. W&B had wrapped stdout and stderr (`Redirects installed` in each run's `debug.log`). The home filesystem had 113 TB free. The first quota command returned nothing. The hard 50 GiB user quota is below.

## Memory

`sacct` batch-step `MaxRSS` versus the 32 GB request. `ExitCode` is `status:signal`. Signal 0 means the process called `exit`. Signal 9 would be the usual OOM-kill signature, and none of these jobs have it. State is `FAILED` or `COMPLETED`, never `OUT_OF_MEMORY`.

| Job | Node | End | Exit | MaxRSS | MaxDiskWrite |
|---|---|---|---|---:|---:|
| 31375532 | i17 | 14:13:47 | 0:0 | 786 MB | 3868 MB |
| 31375533 | i18 | 14:04:45 | 0:0 | 764 MB | 3085 MB |
| 31375534 | i18 | 16:02:00 | 120:0 | 803 MB | 6453 MB |
| 31375535 | i18 | 15:54:05 | 120:0 | 759 MB | 7140 MB |
| 31375536 | i18 | 16:14:45 | 120:0 | 781 MB | 6312 MB |
| 31375537 | i18 | 15:52:25 | 1:0 | 781 MB | 6392 MB |
| 31375538 | i18 | 15:56:31 | 1:0 | 806 MB | 5948 MB |
| 31375539 | i18 | 15:48:51 | 120:0 | 772 MB | 6175 MB |
| 31375540 | i19 | 15:53:58 | 1:0 | 902 MB | 6491 MB |
| 31375541 | i19 | 15:59:52 | 1:0 | 896 MB | 8541 MB |
| 31375542 | i19 | 15:52:00 | 120:0 | 827 MB | 8351 MB |
| 31375543 | i19 | 16:04:27 | 1:0 | 865 MB | 9294 MB |

Parent-step `MaxRSS` was blank. The batch step is the Python process. The two pause jobs, which left the node an hour before the window, sit in the same 0.8 GB band as the jobs that died. Disk bytes written scale with how long the job lived. They do not jump at the deaths.

W&B system samples, project `latent-ode-h2`, about one sample per 15 seconds. `system.proc.memory.rssMB` is the process. `system.memory_percent` and `system.proc.memory.availableMB` are the node.

| Run | Arm | Samples | Last sample | RSS first / max / last (MB) | RSS inside 15:40–16:20 | Node memory max | Available min |
|---|---|---:|---|---|---|---:|---:|
| 498ik2xf | L1 ×1 seed 0 | 131 | 14:13:20 | 760 / 837 / 815 | ended earlier | 16.4% | 421 GB |
| 9v0fkajx | L1 ×1 seed 1 | 96 | 14:04:36 | 750 / 840 / 810 | ended earlier | 22.5% | 391 GB |
| flmpcoof | L1 ×1 seed 2 | 565 | 16:01:50 | 746 / 851 / 803 | 769–821 MB | 22.5% | 390 GB |
| hhenh8qy | L1 ×10 seed 0 | 533 | 15:53:51 | 741 / 824 / 778 | 761–792 MB | 22.5% | 391 GB |
| t41ydfje | L1 ×10 seed 1 | 616 | 16:14:35 | 744 / 837 / 811 | 690–826 MB | 22.7% | 390 GB |
| yl3t8s0k | L1 ×10 seed 2 | 527 | 15:52:20 | 755 / 853 / 811 | 789–831 MB | 22.5% | 390 GB |
| blsgzlc6 | activity ×1 seed 0 | 543 | 15:56:21 | 760 / 850 / 822 | 759–827 MB | 22.5% | 391 GB |
| 7t1kyg9p | activity ×1 seed 1 | 512 | 15:48:35 | 759 / 843 / 817 | 779–820 MB | 22.5% | 390 GB |
| pbhqlmg1 | activity ×1 seed 2 | 533 | 15:53:50 | 764 / 845 / 818 | 731–825 MB | 31.1% | 347 GB |
| zdzrenal | activity ×10 seed 0 | 556 | 15:59:35 | 751 / 845 / 826 | 797–845 MB | 31.0% | 347 GB |
| nj3wjgvk | activity ×10 seed 1 | 525 | 15:51:50 | 759 / 845 / 829 | 755–829 MB | 31.0% | 347 GB |
| ud17uv9r | activity ×10 seed 2 | 575 | 16:04:20 | 745 / 844 / 824 | 712–840 MB | 31.0% | 347 GB |

i18, which held six of the long jobs, has 450 GB. Its W&B available-memory floor is about 390 GB. i19's floor is about 347 GB. A 32 GB cgroup kill would show resident set climbing toward 32 GB. The highest sample is 853 MB.

## Disk

W&B's disk series on these runs are `system.disk./.usagePercent`, `system.disk./.usageGB`, and `system.disk.dm-0.in` / `.out`. That is the node root device, not the GPFS home filesystem where `logs/d027_*.log` and `wandb/` are written. On every run, `/` usage was 28.0% at the first sample and 28.0% at the last. Ten-minute rates of the `dm-0` counters were about zero early and about zero in the last ten minutes. The largest late out-rate was about 0.003 counter units per second, on activity ×10 seed 2. There is no high-then-collapsed write rate on the device W&B measured.

Home itself still accepted writes during the window. `logs/d027_heartbeat.log` has 295 lines from 13:39:34 to 16:15:08, and no gap longer than the 300-second heartbeat. Jobs disappear from that file on the sample after their `sacct` end time: 31375539's last line is 15:44:38 and it ended 15:48:51; 31375536, the last survivor, still wrote at 16:14:37 and ended 16:14:45. A full home outage would have stopped those appends. A stall that hit only large stdout files is not visible in this series, and it is not ruled out.

## Home quota

`mmlsquota` on 2026-10-30 00:36 PDT:

| Field | Value |
|---|---:|
| Used | 52,425,472 KB |
| Quota and hard limit | 52,428,800 KB (50 GiB) |
| Free | 3,328 KB |
| Grace | none |
| Files | 140,612, with no file quota |

The largest measured directories under that quota are `MastersThesis/wandb` 16 GB, `MastersThesis/logs` 9.1 GB, `.conda` 7.9 GB, `.local` 6.9 GB, and `MastersThesis/checkpoints` 2.8 GB. `wandb/cache` is 1.2 MB. Wave 1 checkpoints are part of the 2.8 GB and are not removed by this note.

A quota command during the first pass returned no numbers. This reading is after the jobs, not a sample from 15:48. It is the same ceiling the 51 GB evening `du` had already reached. Git then failed a commit with `Disk quota exceeded`, which is the write error the training logs did not keep.

## Cluster notices

The HPCC alerts page, <https://hpcc.ucr.edu/news/alerts/>, fetched 2026-10-29, has no entry for 29 October 2026. The newest scheduled shutdown on that page is 21 July 2026. The newest unscheduled note is 2 June 2026, about MPI and `ptrace`. Nothing posted there covers 15:48–16:14.

## What this does not decide

The ten failures have no stored traceback. Exit 120 is an application status, not a documented Slurm kill, and exit 1 arrived only as a broken `sys.excepthook`. The scientific endpoints were not measured. This file does not change the Spearman bar, the held-out guardrail, or the counterfactual tolerance. The quota reading does not say which directory crossed the limit during the 26-minute window. It does say the account was on the hard limit. On 2026-10-30 the local W&B run directories other than the twelve D-027 runs, and the non-D-027 progress-bar logs, were removed. Wave 1 checkpoints and D-027 logs were not. After that removal the account was about 27.5 GiB of the 50 GiB hard limit.
