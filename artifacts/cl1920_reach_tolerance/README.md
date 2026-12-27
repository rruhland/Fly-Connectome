# CL1920 · Which incoming changes need a reach correction?

**The controller saved 11 of 28 losses and kept 20 wins on 48 new requests.** Always correcting both position and phase produced the same 31 returns. The proposed 50 mm rule improved on that only for an earlier shot that informed the design. Keep as practice evidence. No game or streak gain is established.

![Outcomes and selected correction for each request](widths.svg)

[Plan](PROTOCOL.md) · [Shared prefix](SHARING.md) · [Results](results.json) · [Checksums](files.sha256)

## What the player can change

[CL1917](../cl1917_branch_servo/README.md) won an inward rear shot by adjusting time only. Another rear shot required lateral and vertical movement. Early lateral forecasts separated those two at 41 and 169 mm while height was unreliable at first. [Use the first comparable incoming estimate](../../scripts/continual/reach_tolerance.py) to allow a reach correction when the absolute lateral change exceeds 50 mm, the prior inner contact criterion. Commit early to give the joints time to move. Otherwise protect the practiced drive by adjusting phase only. Both modes revise phase from every matched incoming observation and compensate for measured progress. Full feedback also revises the remaining displacement, using the public arm tangent and bounded rate increments. This is a test of an acquired motor and a fixed decision, with no new learning between offers.

Keep all three [CL1912](../cl1912_forked_intercept/README.md) recoveries. Match a recovery from outgoing tracking and references. Choose its front or rear strike by the first incoming direction. Estimate contact phase by nearest approach of the public ball and measured blade in practice. The two weak initial velocity readings from the opposite response on start 8 had no forecast within CL223's horizon. Skip unavailable forecasts and retain the original choice until comparable readings. The player sees the assisted tracker, encoder and reference values. No native states or outcomes enter the feedback. Practice includes the earlier teacher demonstrations and one unsuccessful opposite reply on start 8.

## Matched physical offers

The opponent aims at the original or opposite target. At each of six combinations, reserve −16, −14, −8, −0.5, +0.5, +8, +19 and +21 mm toward center. On both 8 mm variations also change the depth coordinate by 10 mm and speed by 0.05 m/s with the same sign. Include the six practiced requests, six previous +20 mm changes and two previous −15 mm changes separately. The opponent still chooses its own physical movements. Similar requests can give very different flights.

[Start 2](panel_2.json.gz) · [Start 4](panel_4.json.gz) · [Start 8](panel_8.json.gz)

Restore the physical and camera state saved before the learner's previous hit. Reproduce all unchanged historical controls exactly from that point. On starts 8 and 2 also share the public prefix through the first inward observation and require identical actions before the split. For new offers on these two starts, stop capturing when the chosen branch runs out of matching practice forecasts. Commands still use public measured and issued movement. Full stereo histories for start 4 and the prior controls throughout. Continue physical simulation to immediate award or fault. Reuse prior-control outcomes on exact command replay. The [audit](../../scripts/continual/reach_tolerance_score.py) reissues the timing, full, unchanged and all three threshold variants on the corresponding actual observations. For the threshold variants require every decision and every command to match a directly simulated arm. The comparison of timing and full uses their shared first forecast, which precedes any difference in commands.

The distinct subset removes earlier incoming trajectories and repeated deliveries, comparing native position, velocity and spin at the first legal bounce rounded to eight decimal places. This check concerns numerical duplicates only. Requests from one recovery remain correlated. No fresh complete games or promotion evidence.

## What transferred

| Set | Offers | Unchanged | Timing | Full | 50 mm rule |
|---|---:|---:|---:|---:|---:|
| Practiced replies | 6 | 5 | 5 | 5 | 5 |
| Previously studied changes | 8 | 0 | 2 | 3 | 4 |
| New on start 2 | 16 | 9 | 9 | 10 | 10 |
| New on start 4 | 16 | 6 | 9 | 13 | 13 |
| New on start 8 | 16 | 5 | 5 | 8 | 8 |
| All new | 48 | 20 | 23 | 31 | 31 |
| New wins inside 50 mm | 48 | 19 | 23 | 28 | 28 |

All 48 incoming replies were legal and numerically distinct. The rule used timing alone on 29 and full correction on 19. Changing the threshold to 35 or 65 mm also gave 31. Even choosing the better of timing and full after the fact gives 31. All variants kept all 20 prior wins. For an exploratory check, restrict to 25 offers with bounce displacement above 25 mm. Returns rose from 2 to 12. The tiny ±0.5 mm requests account for 10 unchanged wins.

- Start 4 kept the two outward saves at both −14 and −16 mm. Neither +19 nor +21 reproduced its +20 timing-only rear save. All three reached the racket. The two neighbors landed short.
- Start 8 converted original-side requests at +19, +20 and +21 mm to wins with contacts 20–21 mm from center. All eight new opposite requests failed. The original opposite demonstration also failed.
- On the combined depth and pace changes, returns rose from 6 to 10 of 12. Three of the four additional returns contacted 53–68 mm from center. All other new wins were within 50 mm, measured from racket center to native contact location.
- At start 2 the +19 and +21 original-side shots switched to the opposite movement. Their first matched estimates came 64 reads into recovery, with 356 mm lateral changes well beyond the 180 mm command target cap. Both missed. The other 46 reserved offers kept the practiced branch.
- The ball hit the simulated camera foot in five of the 17 remaining losses, up from two with unchanged movement. Eight losses ended on the floor, three on the player's own half and one out. No hardware safety inference follows from this test.

[Movement](movement.json) on matched windows, cropped to the shortest arm of each comparison. The 50 mm rule changed measured RMS speed from 1.121 to 1.146 rad/s, rapid turns from 3.48 to 2.92 per second, measured jerk divided by speed from 1,188 to 1,147 per second squared and issued jerk divided by speed from 2,265 to 2,333. Always using full feedback gave 1.149 rad/s and 3.13 turns per second.

## Verification

The audit reissued 41,345 commands including reused controls. Initial strict comparison of ball state exposed rounding at incoming bounce across movements. The audit requires identical event types and steps and differences below 1e−9 for numerical fields. Largest measured difference was 2.67e−14. Historical controls matched their records exactly. Start 4 used the first complete panel file. Stopped that process during preparation of start 8 and used the shared version for starts 8 and 2. Approximately 447.69 CPU seconds including simulation setup inspection, initial audit attempt, scoring, movement and tests, excluding brief data inspections.

From the repository root, preserve the two plans only in this directory for regeneration in a separate checkout. Timings affect output hashes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1920_reach_tolerance/files.sha256
# Regeneration only
taskset -c 2 .venv/bin/python -m scripts.continual.reach_tolerance_panel 4
taskset -c 2 .venv/bin/python -m scripts.continual.reach_tolerance_shared 8 2
for part in score chart motion
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.reach_tolerance_$part"
done
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_reach_tolerance.py
```
