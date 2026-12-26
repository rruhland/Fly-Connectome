# CL1498 · Faster joint motion gave the ball less forward speed

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/impact_speed_practice.py) · [Native trials](../../scripts/continual/impact_speed_trials.py) · [Scoring](../../scripts/continual/impact_speed.py) · [Results](results.json) · [Tests](../../tests/test_impact_speed.py)

**Stop this change.** On medium damping the expanded striking rates earned 27 legal replies, up from 24. Each bank earned five at all three heights, with just one of those five in common. Of 24 openings only one stayed legal at all heights. Measured joint speed rose by 8.4%, yet forward exit speed fell on 51 of 78 matched contacts. The earlier cap did restrict practiced movement. Relaxing it did little for reliable play.

## What changed during practice

[CL1493](../cl1493_interactive_credit/README.md) taught a coordinated stroke for weaker racket rebound. It limited both approach and terminal rates to the observed 95th percentile of movement on CL488. Keep the learned approach caps of .04434, .02646, .02112, .05001 and .04508 rad per cycle. Set only the terminal scale in the same offline teacher to .06933 rad per cycle on each joint, the existing .8 command bound times the reference stride. Keep the 1.527 normal impulse coefficient, the same 2,216 practice inputs and the same solver. The change-of-rate penalty still uses the earlier caps. The initial samples and small parameter penalty use normalized coordinates, so this scale change also spreads the starting physical terminal velocities and reduces that penalty per unit of terminal speed. The player has the same five joint limits.

Every [expanded demonstration](expanded.npz) exceeded at least one old terminal cap. Over the 93 evaluation cues the earlier local affine readout already exceeded a practice cap 20 times. The expanded readout did so 93 times. In seven of those the retrieved code also requested a terminal rate beyond the interface bound. [CL1481](../cl1481_approach_width/README.md)'s reference check returned its original four-tick transition on exactly those seven. All issued commands were bounded. Excluding the seven after the fact leaves medium scores of 25 vs 23, with four wins each at all heights.

## Paired returns

Replay every [CL510](../cl510_rolling_cuts/README.md) archived public cue from 24 development starts, including failures and later opportunities from historical wins. Both movements receive the same information and have two queued writes at 60 Hz. No later optical revision. Change near racket damping only, stock 25 and medium 135. Score each fixed sequence at nominal and ±1 mm initial ball height. Require success at all three heights for a stable win. The comparison below uses CL1493's weaker-rebound bank as the earlier player on both materials.

| Paddle | Practice | Contact | Legal | Stable | First six games | Opening legal / 24 | Opening stable |
|---|---|---:|---:|---:|---:|---:|---:|
| Medium | Earlier | 81 | 24 | 5 | 7 | 8 | 0 |
| Medium | Expanded | 81 | 27 | 5 | 7 | 10 | 1 |
| Stock | Earlier | 81 | 61 | 47 | 20 | 20 | 17 |
| Stock | Expanded | 81 | 57 | 38 | 17 | 21 | 16 |

On medium the new player saved 13 nominal replies and displaced ten. Its gain fell to one after excluding the best launch. For stable replies it gained four and displaced four, falling one behind after exclusion. The sole stable opening was 9131 in the second half. It had already won at nominal and +1 mm with the earlier movement. Opening gains of four nominal wins displaced two. The protocol required stable gains on openings in both halves and a stable net gain over all opportunities after removing the best launch. Both requirements failed.

Stock lost seven nominal and gained three, falling five behind without the best launch. It displaced ten stable wins and gained one, ten behind after exclusion. These are matched opportunities and perturbed copies of the same histories. They cannot measure streaks or an online learning effect.

## Delivered motion

Use all five axes and the shorter common window within each comparison, 22 to 46 samples on medium. Measure travel in radians, RMS speed as the root mean squared norm of joint rates in rad/s, opposite adjacent increments above .001 rad as turns and RMS jerk divided by RMS speed in s⁻². Average over approaches. Issued increments use the commanded rates times the reference stride. Measured motion uses the native encoder differences.

| Paddle | Practice | Issued travel | Speed | Turns | Jerk/speed | Measured travel | Speed | Turns | Jerk/speed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Medium | Earlier | 2.884 | 2.720 | 1.31 | 469 | 2.977 | 2.706 | 5.96 | 788 |
| Medium | Expanded | 3.169 | 3.080 | 1.08 | 469 | 3.249 | 2.935 | 6.39 | 772 |
| Stock | Earlier | 2.884 | 2.721 | 1.31 | 469 | 2.977 | 2.706 | 6.04 | 788 |
| Stock | Expanded | 3.169 | 3.081 | 1.08 | 469 | 3.248 | 2.934 | 6.34 | 772 |

Measured turns rose 7.2% on medium, within the 10% screen. The median paired change in ball exit velocity on 78 readable contacts was −.157 m/s forward and +.162 upward on medium, −.191 forward and +.235 upward on stock. On the 23 matched medium opening contacts the changes were −.157 and +.324. These are simulator measurements for grading. A more useful diagnostic would isolate how much speed actually reached the contact point in the direction normal to the face.

## Verification and reproduction

All 372 prior combinations of the two CL1493 banks, material and cue reproduced the complete saved action statistics, including hashes, step counts, contact, exits, all three awards and movement on the old common window. The new [paired windows](branches.json) use just the weaker-rebound and expanded banks, so motion averages differ slightly from the earlier report. Encoder histories matched through step two in every pair, when the first differing commands were applied. Nominal native callbacks were independently checked by tape replay. The offline tests rebuild both compared banks' issued hashes from archived keys and verify source pins.

In a disposable checkout retain CL1493 and the current protocol. Start with only the generated CL1498 files `expanded.npz`, `practice.json`, `branches.json` and `results.json` absent. The commands create their outputs exclusively. Times vary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.impact_speed_practice
.venv/bin/python -m scripts.continual.impact_speed_trials
.venv/bin/python -m scripts.continual.impact_speed
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_impact_speed.py
```

CPU through result assembly including child compilation was 144.33 seconds. Shell user plus system time for generation was 147.78 seconds, 150.58 including the preliminary and final test passes. Six tests passed in the final run. One numerical thread. Development simulation only.
