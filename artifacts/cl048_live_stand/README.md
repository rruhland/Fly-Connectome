# CL048 · The rapid stroke on a stand in continuous play

[Plan](PROTOCOL.md) · [Live runner](../../scripts/continual/live_stand.py) · [Audit](../../scripts/continual/live_score.py) · [Scores with per-shot records](results.json) · [Fourth comparison](../cl049_crossed_openings/README.md)

On the corrected stand, playing the learned TT2051 stroke from the opening cleared 12 of 12 first balls. The player then returned nine of 21 earned deliveries. Using TT994 at the opening on the same stand lost nine of the twelve starts immediately. Each of those nine met the blade and came down on the arm's own half. All twelve opening ball tracks and trigger times matched the original TT2280 optical records on both mounts.

These are complete native streaks on historical TT2280 development assignments. Each role started with the same TT2054 checkpoint. Ordinary TT994 strokes receive their usual updates. Direct TT2051 is a previously learned movement with frozen weights. The all-TT2051 run had identical persistent memory before and after every game. **This comparison measures transfer of an acquired skill. It supplies no evidence for improved online learning.**

| Mount and opening motor | First 4 scores | Full 12 total | Median | Immediate faults | Earned returns | Low / higher earned |
|---|---|---:|---:|---:|---:|---|
| Clamp TT994 | 1 1 1 1 | 14 | 1 | 0 | 2/14 | 0/8 and 2/6 |
| Stand TT994 | 0 0 2 0 | 10 | 0 | 9 | 7/10 | 5/7 and 2/3 |
| Stand TT2051 | 1 2 3 1 | 21 | 1.5 | 0 | 9/21 | 8/13 and 1/8 |

All three used TT2051 on earned replies. The third passed the four-start extension and twelve-start development thresholds. The earlier TT2280 online selector on the clamp scored 18 with median one. After an opening changes, the reactive opponent hits different shots. In particular, stand TT994 got seven earned wins across just three surviving games. Comparing conditional fractions alone would be misleading.

## Acquisition, recovery and the opponent

The board camera moved with the gripper by 130 mm back and 60 mm down. Its axis stayed fixed at reset. This controller actually reads the external left and right images, whose initial poses were unchanged. Each legal offer triggered an optical window and each credit and action was checked by the existing public player replay. One unusable feed per role triggered a replacement serve with no arm credit. All streaks ended on arm faults, including one wrist camera foot collision per role. No opponent missed an earned shot. The 21/21 with the stand and learned opening is a small sample. No alternate target was selected on those 21.

With TT2051 throughout on the stand, nine of twelve arm faults lacked racket contact. Only two of the eight higher earned arrivals made contact. Low means the optical projection at y = −1.53 m is at most 1.04 m high. Median onset was ten control ticks before the table bounce on wins and four on faults. Median norm of the first five encoder errors against references was .122 rad on wins and .258 on faults. The median distance from a point's opening joint configuration was actually larger on wins (.810 vs .605 rad). These are associations with changes of speed and height as possible confounds. No causal recovery claim.

Across those 21 replies, the actual bounce moved between x = −.276 and +.326 m, with depths .504–1.270 m, forward speeds 2.61–4.61 m/s, angles −16.9° to +19.9° and upward velocities 1.80–3.57 m/s. The median spin change was 17.5 rad/s. Twelve had multiple large bounce changes, of which five were returned. Five followed another multiple change. At the separate TT1185 receive line only four had multiple changes and one followed another. Different measurement planes and thresholds matter. Median opponent contact interval was 1.74 s.

TT37 hosts the stand with native support and TT1220 collision checks adapted to its sole stationary box. TT2260 still uses its original TT256, TT261 and TT273 maps for **opponent target selection only**. Those maps describe the clamp. They cannot certify reach on the stand. This is a fixed opponent reference for diagnosis. There is no broad qualification. Recorded game CPU totaled 198.06 seconds excluding setup, calibration and checking existing files on resume.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Native generation in a clean output folder with PROTOCOL.md retained
# for role in clamp stand all; do .venv/bin/python -m scripts.continual.live_stand "$role" 4; done
# for role in clamp stand all; do
#   f=artifacts/cl048_live_stand/$role/direct
#   cp "$f/fixed.json" "$f/pilot.json"
#   .venv/bin/python -m scripts.continual.live_stand "$role" 12
# done
.venv/bin/python -m scripts.continual.live_score
.venv/bin/python -m pytest -q tests/test_live_stand.py
```
