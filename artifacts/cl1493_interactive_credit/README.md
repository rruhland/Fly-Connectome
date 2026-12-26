# CL1493 · Practicing for a weaker rebound recovered 24 table returns

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/interactive_credit_practice.py) · [Native comparison](../../scripts/continual/interactive_credit_trials.py) · [Learner and scoring](../../scripts/continual/interactive_credit.py) · [Results](results.json) · [Tests](../../tests/test_interactive_credit.py)

**Keep the original player.** On the more heavily damped paddle, changing the whole learned stroke recovered 24 of 93 replies. Only five stayed legal when the starting ball height moved by ±1 mm. The alternative made more joint reversals and displaced ten original wins on the ordinary paddle. Choosing from the last few wins and faults earned 82 returns across the two change orders. Always using the new stroke earned 85.

## What changed the ball

The [CL880](../cl880_racket_drive/README.md) local drive adjustment left one reliable win on this damping challenge with an older player. Here the offline [CL907](../cl907_free_intercept/README.md) teacher practiced the whole stroke with a smaller impulse along the racket normal. The coefficient 1.527 comes from the median public impact measurement on the same 24 development openings with a different stroke in [CL882](../cl882_impact_recall/README.md). The original used 1.89. Both banks cover the same 277 other public forecasts, including earlier failures, with eight versions each. The [practice log](practice.json) pins the [new movement coordinates](alternative.npz) in CL908 key order. This is a designed prior informed by the development panel.

At each [CL510](../cl510_rolling_cuts/README.md) cue the player reads one smooth five-joint movement from the chosen bank using the initial public forecast and joint reference. Use [CL1481](../cl1481_approach_width/README.md)'s six-tick rate transition and two queued writes at 60 Hz. No fallback occurred. Both applied command sequences first differed at step two, counting from zero, with equal encoder histories through that read on all 93 pairs under both paddles. The historical stock hashes, steps, contact and three grades matched on every original stroke. An independent native tape evaluator verified each nominal callback. All 372 issued hashes are reconstructible from public histories.

| Paddle | Practice | Contacts | Legal | Opening / 24 | First 6 games / 27 | All heights | Saved / lost vs other | Net without best launch |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Stock | Original | 86 | 70 | 23 | 20 | 64 | 10 / 1 | +7 |
| Stock | Weaker rebound | 81 | 61 | 20 | 20 | 47 | 1 / 10 | −10 |
| Medium | Original | 86 | 0 | 0 | 0 | 0 | 0 / 24 | −24 |
| Medium | Weaker rebound | 81 | 24 | 8 | 7 | 5 | 24 / 0 | +19 |

On 81 matched readable contacts per paddle, the new stroke raised median paired forward and upward exit velocity by .302 and .454 m/s on stock, .280 and .407 m/s on medium. Those are native grading measurements kept outside the player. Medium opening wins fell from eight to **zero** under the all-height requirement. The five robust medium rescues came from only three launches, one in the first half and two in the second. Only launch 12352, leg 3, gave the strongest reversal. At every height original won and alternative failed on stock. On medium the reverse held at every height. The protocol required two launches per half favoring the corresponding practice at all heights under each material. Neither passed.

## What the award taught

Each player starts with original practice and zero confidence, except the fixed alternative. A legal return adds one confidence up to two. A fault spends one. Below zero the player switches for the next opportunity and resets confidence. It sees only its chosen legal bit. Wins alone leave it on original. Faults alone switch on every failure. The reversed control exchanges the meaning of the two bits. The reset control clears its memory on each opening.

The two hidden orders switch before game 6 and restore before game 18, counting from zero. Each [branch](branches.json) restarts from the archived cue, including after a loss. Prior choices change the next decision through memory only. Previously earned opportunities remain available, independent of the current action. Scores count isolated legal replies on reused histories. They give no streak, complete-game or hardware evidence.

| Rule | Stock first / 93 | Medium first / 93 | Pooled / 186 | All heights | Openings during replay / 48 | Separate openings only / 48 |
|---|---:|---:|---:|---:|---:|---:|
| Wins and faults | 43 | 39 | 82 | 61 | 25 | 30 |
| Original or wins only | 38 | 32 | 70 | 64 | 23 | 23 |
| Alternative | 47 | 38 | 85 | 52 | 28 | 28 |
| Reversed | 38 | 28 | 66 | 60 | 23 | 24 |
| Faults only | 43 | 37 | 80 | 61 | 25 | 26 |
| Reset each game | 45 | 36 | 81 | 67 | 23 | 23 |

Compared with original, updating saved 16 and displaced four, still +7 excluding both copies of its best launch. It saved six and displaced nine vs the fixed alternative, −5 after exclusion. Against faults alone it gained seven and lost five, tied after exclusion. When the learner received only openings from scratch, it saved eight and lost one vs original and saved two without displacement vs alternative. Its all-height count was 19 vs 21 original and 17 alternative on that restricted replay. Multiple legs and opposite orders share launches.

| Starting paddle | Block sizes | First awards | First five per block | All wins per block | Original wins per block |
|---|---|---|---|---|---|
| Stock | 27 / 43 / 23 | 1 / 0 / 1 | 4 / 0 / 3 | 20 / 7 / 16 | 20 / 0 / 18 |
| Medium | 27 / 43 / 23 | 0 / 0 / 0 | 0 / 2 / 0 | 4 / 30 / 5 | 0 / 32 / 0 |

The first five medium opportunities paid nothing in each block of the full replay. Restoring stock cost the learner two wins vs original. A single fault can reflect a difficult arrival even on the ordinary paddle. The test does not show that accumulating both signs helps over a fixed motor.

## Movement cost and decision

Average the same number of samples within each pair over all five axes on the native approaches. Count adjacent opposite increments when both exceed .001 rad, and divide RMS jerk by RMS speed. The issued measure uses requested rate increments. The measured one uses encoder differences. Recovery is outside these short windows.

| Full replay | Issued travel (rad) | Turns | Jerk/speed (s⁻²) | Measured travel (rad) | Turns | Jerk/speed (s⁻²) |
|---|---:|---:|---:|---:|---:|---:|
| Original | 2.675 | .925 | 450 | 2.722 | 3.89 | 688 |
| Wins and faults | 2.781 | 1.124 | 463 | 2.857 | 5.08 | 745 |

Issued turns rose 22% and measured turns 31%, both beyond the 10% guard. Stop this selector. A future comparison needs a more reliable high-drive action with fewer reversals, particularly on openings. The opposing result on 12352 is a useful individual check for distinguishing a changed paddle from an ordinary failure.

## Reproduce

In a disposable checkout with the CL1481 native dependencies, start with only the generated files `practice.json`, `alternative.npz`, `branches.json` and `results.json` absent from this directory. The generators use exclusive creation. Retain the protocol. Timing fields vary. The tests also run against the stored artifacts without simulator setup.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.interactive_credit_practice
.venv/bin/python -m scripts.continual.interactive_credit_trials
.venv/bin/python -m scripts.continual.interactive_credit
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_interactive_credit.py
```

Recorded CPU through result assembly was 121.66 seconds with child compilation. Shell user plus system time for the three completed commands was 125.04 seconds including interpreter shutdown. Two 12-test runs used 3.43 seconds combined, including the final 1.59 seconds. One numerical thread. No live settings, device, sealed launch or historical study changed.
