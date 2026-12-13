# What can an earlier rally teach the next practice session?

With 24 practice trials, starting from a set of earlier movements solved 15 of 20 rapid low shots and 21 of 43 deep shots. Local practice around TT2051 solved 10 and 15 respectively. Most selected movements were sensitive to small changes of incoming height. These are teacher results on recorded approaches. **The deployed arm gets one action sequence per approach.** No new live streak was played.

## Sources and controls

[TT2303](../tt2303_rapid_cuts/summary.json) reconstructed the native simulator at the public onset of all 36 earned arrivals on the two [recent development panels](../tt2280_fresh_switch/README.md). Reissuing the original commands reproduced touch, legal award and departure within the existing tolerance. The 1.04 m public height cutoff retained ten from each. The live arm had returned two on each. The earlier [TT2260](../tt2260_low_after_high/README.md) supplied 14 other low shots for practice.

[TT2310](protocol.json) practiced each earlier approach separately with four batches of 24 movements and the same random innovations. It varied ten movement parameters jointly and used a simulated teacher to rank legal awards, landing, departure and proximity to contact. The three starting points were the learned TT2051 stroke, the earlier stroke 40 and zero adjustment. All three share the TT2034 camera-to-posture fit and TT2032 joint ramp. Zero still benefits from previous learning.

| Initial movement | First | By 6 | By 24 | By 48 | By 96 | Selected face wins | Selected surviving both height shifts |
|---|---:|---:|---:|---:|---:|---:|---:|
| TT2051 | 2 | 3 | 6 | 7 | 9 | 2 | 3 |
| Stroke 40 | 0 | 0 | 2 | 6 | 8 | 1 | 0 |
| Zero adjustment | 1 | 4 | 5 | 8 | 12 | 3 | 3 |

The learned stroke gave up its early advantage over zero. The same pattern need not hold at a smaller action scale or with a different teacher.

## Does a correction work elsewhere?

[TT2311](summary.json) applied each teacher's final correction to the corresponding starting motor on every other approach. The pooled set has 45 options including the three starting movements. The local choice weights previous outcomes by flight similarity and excludes each correction's own lesson from its measured success. Nearest retrieves the closest successful source. All single choices use only public estimates and prior training.

| Starting motor | Unchanged | Local choice | Highest transfer rate | Nearest successful lesson | Any of 14 corrections | Any correction surviving both shifts |
|---|---:|---:|---:|---:|---:|---:|
| TT2051 | 5 | 2 | 2 | 5 | 10 | 4 |
| Stroke 40 | 0 | 5 | 5 | 1 | 6 | 2 |
| Zero adjustment | 0 | 6 | 6 | 0 | 10 | 5 |

For TT2051 the local and global choices agreed on 19 of 20 despite using similarity. Conversely the 12th correction succeeded on its own lesson and none of the 13 others, yet won six of 20 later and survived both shifts on four. This correction was identified after seeing results. Across all 45 options even perfect hindsight reached only 14 of 20 and six through both ±1 mm height shifts. On actual drops of at least 1 m/s the corresponding counts were 8/9 and 4/9. On deep bounces they were 6/9 and 2/9. Retain the distinction between available options and what the learner can select.

## Short practice with remembered movements

[TT2312](../tt2312_reuse_budget/summary.json) was designed after seeing the transfer table. Begin with TT2051 and choose five earlier options. Coverage discounts an earlier case by 80% each time it is already covered. Frequency counts earlier wins equally. Both ignore each option's win on its own source. Local and posture start with the learned stroke or zero adjustment respectively plus five normal perturbations. After this initial batch, the teacher keeps the top two attempts and draws three new variations around each, for three further rounds. Draws are shared across controls. A paired return means a nominal win also legal through both ±1 mm onset shifts, using the same movement.

| Earlier rapid set, 20 | First | By 6 | By 12 | By 18 | By 24 | Selected paired |
|---|---:|---:|---:|---:|---:|---:|
| Coverage | 5 | 9 | 10 | 11 | 15 | 2 |
| Frequency | 5 | 9 | 11 | 11 | 12 | 2 |
| Local | 5 | 5 | 9 | 9 | 10 | 2 |
| Posture | 0 | 2 | 3 | 5 | 8 | 3 |

[TT2313](../tt2313_drill_reuse/summary.json) repeated the procedure with unchanged ordering on 43 historical TT2102 deep alerts. The source launches were disjoint from TT2260. The final column counts cases where any of the 24 attempts survived both shifts. Even successful practice rarely discovered such a movement.

| Deep drill, 43 | First | By 6 | By 12 | By 18 | By 24 | Selected paired | Any paired |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coverage | 5 | 9 | 14 | 17 | 21 | 1 | 6 |
| Frequency | 5 | 9 | 12 | 18 | 21 | 1 | 5 |
| Local | 5 | 6 | 8 | 9 | 15 | 3 | 5 |
| Posture | 1 | 5 | 7 | 9 | 14 | 1 | 1 |
| Coverage with failures tied | 5 | 9 | 12 | 14 | 16 | 0 | 4 |

Coverage and frequency helped nominal practice on both sets. The advantage of coverage over frequency at 24 did not repeat. Neither set met the overall gate for practice acceleration because paired survival fell behind at least one comparison. On deep shots even selecting perfectly among sampled attempts would add only five paired returns to coverage.

## Which feedback helps?

[TT2314](../tt2314_failure_information/summary.json) replayed the same six starting movements, perturbation draws and award quality grades. It changed how the teacher chooses the two centers for the next practice batch when it lacks two wins. The original TT1550 grade includes estimated landing error, departure speed and proximity to the paddle. The other controls favor touches, tie failures in arrival order, or break ties randomly. Exact trajectories were recovered for the existing graded conditions and for the earlier drill with tied failures.

| Teacher information for failed attempts | Rapid solved by 24 | Deep solved by 24 |
|---|---:|---:|
| Full grade | 15/20 | 21/43 |
| Prefer a touch | 11/20 | 15/43 |
| Tie failures | 10/20 | 16/43 |
| Random ordering | 12/20 | 15/43 |

Relative to tying all failures, full grading saved five and lost none on rapid shots, then saved six and lost one on the drill. Full grading passed its comparison to both tie controls. Contact alone failed. Each column reuses one set of movements and innovations. These controls measure a teacher's ability to find a first legal return in simulation. They do not establish that the live arm can observe these grades, benefit after a single attempt or retain the skill.

[TT2315](../tt2315_error_source/summary.json) always ranked touches ahead of complete misses. It separately restored TT1550 grades within failed contacts and within misses. The last row removes that ordering constraint. Counts give cases solved by trial 24.

| Information | Rapid | Deep |
|---|---:|---:|
| Contact flag | 11/20 | 15/43 |
| Grade failed contacts | 15/20 | 21/43 |
| Grade misses | 11/20 | 15/43 |
| Grade both groups | 15/20 | 21/43 |
| Original grading | 15/20 | 21/43 |

**Grading failed contacts alone recovered the full counts on both groups.** Grading complete misses alone matched the binary control. In this test the teacher can distinguish the quality of two unsuccessful returns much better than a single contact bit. The practical question is whether the public camera keeps enough post-impact observations on faults to recover that ordering.

## Reproduction

Use the project virtual environment with PYTHONPATH=.:src, OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, LP_NUM_THREADS=1 and MUJOCO_GL=egl. Recheck existing outputs with python -m pytest -q tests/test_tt2300_low_response.py. For native regeneration, start from clean result directories for these experiments and call python -m scripts.experimental followed by a dot and the listed module. Use separate processes for each invocation.

1. tt2300_low_response 0, tt2301_learn_alignment 0, tt2302_alignment_audit, tt2303_rapid_cuts 0.
2. tt2310_rapid_practice design, then run ROLE with carry, start and zero. Run tt2311_rapid_transfer.
3. tt2312_reuse_budget design then run 0.
4. In sequence use tt2313_drill_reuse, tt2314_failure_information and tt2315_error_source. For each use design, run SLOT separately for 0, 1 and 2, then report.
