# CL1885 · Why a fast paddle can still lose the next lift

**Height was the main obstacle in the weakest simulated returns.** On seven activated drops in the two lowest restitution bands, earlier movements could clear the paddle speed threshold on every opening. Even taking the best of each drop's qualifying rises gave only 21–34 mm against a 45 mm requirement. A separate stress at the common pitch rate limits gave 22–33 mm. Neither established an opening on any of the seven.

![Best achievable rise under each restricted test](rise.png)

## What the arm could do

Both CL1884 players earned nine powers on 24 offers. Eight opened, one reached two. At the first opportunity nine failed both speed and rise, six failed rise alone, one expired. At the second all seven remaining losses failed rise alone. Two drops never activated and all four paired holds stayed inactive. This study rechecked both players' contact records and scores on the simulated arms.

The table counts **offers with at least one qualifying motion**, using the same motion for both strikes. All 24 offers remain in the denominator. Each opportunity comes after the initial passive contact and before expiry. Power requires upward paddle speed above 50 mm/s and rise at least 45 mm. A robust pair must work at every one of thirteen initial timing offsets within ±10 ms. The final column raises the minimum rise to 50 mm at every offset.

| Motion and first allowed change | Available | Opening | Two speeds alone | Two rises alone | Pair | Robust pair | Robust at 50 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier motions plus own, activation | 22 | 11 | 20 | 2 | 2 | 2 | 1 |
| Same, first public revision | 21 | 8 | 14 | 3 | 3 | 3 | 2 |
| Same, second public revision | 13 | 8 | 11 | 1 | 1 | 0 | 0 |
| Common rate stress, activation | 22 | 11 | 21 | 4 | 4 | 3 | 2 |
| Same, first revision | 21 | 8 | 14 | 4 | 4 | 3 | 2 |
| Same, second revision | 13 | 8 | 11 | 1 | 1 | 0 | 0 |

No test reached three. The [primary criterion](PROTOCOL.md) needed at least 11 offers with pairs when changing at activation and twice as many as at the second revision. Only two reached pairs. Timing mattered on a subset, yet moving earlier within this library was insufficient. Restitution bands also differed in preparation, release and response. These results do not isolate restitution or bound the full space of possible joint motions.

**The window when a change might help.** The four stress-test pairs came on 188403, 188413, 188418 and 188421. All four could retain the initial passive contact. On those offers the first public effect revision led the first eligible contact by 1.50–2.95 reads at 30 Hz. The second revision led the next by just 0.75–1.15 reads. The only pair still possible from that revision was already a pair under joined on 188413 and failed timing robustness. Changing at activation gave robust pairs on the first three. Retaining the original prefix through the first public cue gave robust pairs on the last three. The menus differ because later edits retain the original commands. Their opportunities need not be nested.

## Fixed movement comparison

The [replay](../../scripts/continual/short_lift.py) took all 111 activated joined films from the 120 CL1880 starts, with nine inactive donors excluded. It aligned their three pitch increments by activation on the target's public online stream, including an unshifted self-check. Each motion ran at the same offset, two reads advanced and two delayed. The original target motion was preserved up to each cut. The evaluator applied the target's actual starting pose, range, acceleration, rate, braking, age limits, permission window, expiry and arm response. Pan and roll remained unchanged. Each replay passed command checks. Changed movements did not receive newly rendered observations.

From activation, five prior donors supplied all seven pair assignments across 111 × 3 × 22 attempts. Unshifted earlier motions could reach two pairs, advanced one, delayed zero. The target's own timing controls retained one and yielded no robust pair. From the first revision, 52 donors yielded 107 pair assignments but only three distinct offers. Earlier motions alone had two robust pairs there. Adding self timing made three. The primary menu had 7,245 distinct tapes summed across targets at activation after clipping. There is no evidence that a public player can identify the handful that work.

The [separately locked follow-up](EXTREMES.md) tested 588 synchronized rate requests per available cut with both signs and at most three reversals. From activation 38 assignments reached a pair across 10,110 distinct tapes after clipping. All successful requests were in the positive-first parameter family, which includes zero initial duration. The mirror parameter family reached zero. For first use, repeat, change and restoration, attainable pairs numbered 2 / 1 / 1 / 0 versus 1 / 1 / 0 / 0 for earlier motions with self. These are evaluator-only feasibility tests. No hardware, changed settings, sealed releases, controller changes or new learning claims.

**Next test.** Check whether a different approach during the original permission window can raise opening energy on the seven weak cases. Measure coupled lift and incoming speed at the next encounter while varying shoulder, elbow and wrist timing independently. Keep the same stop and monitor rapid turns. Avoid selecting a new player from these per-offer maxima.

## Evidence

[Primary dataset](results.json.gz) · [Stress dataset](extremes.json.gz) · [Summary including per-donor yield](summary.json) · [Input hashes](pins.json) · [Checksums](files.sha256)

Rows keep the first three contacts as speed, rise, radius, time and height, in SI units. The first is passive. In each batch the first three primary indices are self, then three per donor in library order. Offset order is 0, −2, +2. Timing arrays correspond to nominal pair witness indices only. Missing cues are null. The raw records include CPU counters. Both mechanical experiments used 42.80 CPU seconds plus 5.55 for summary aggregation. Five tests passed.

Run from the repository root with the prior studies available. Keep the two protocol files and remove generated CL1885 outputs only in a separate reproduction copy. The two timing-stamped result hashes can differ. Validate the original archive first.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1885_short_lift/files.sha256
taskset -c 1 .venv/bin/python -m scripts.continual.short_lift
taskset -c 1 .venv/bin/python -m scripts.continual.short_lift_extremes
taskset -c 1 .venv/bin/python -m scripts.continual.short_lift_summary
taskset -c 1 .venv/bin/python -m scripts.continual.short_lift_plot
taskset -c 1 .venv/bin/python -m pytest -q tests/test_short_lift.py
```
