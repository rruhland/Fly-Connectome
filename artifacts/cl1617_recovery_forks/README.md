# CL1617 · The rival paddle changed before the ball track did

[Protocol](PROTOCOL.md) · [Active camera runs](../../scripts/continual/recovery_forks.py) · [Scoring](../../scripts/continual/recovery_forks_score.py) · [Native records](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_recovery_forks.py) · [Hashes](files.sha256)

**Keep the existing player.** Five different opening strokes each drew four legal replies. The arm touched all 20 and returned 18 legally. Two openings produced both wins and faults, but neither fault was a complete miss. The proposed test of a shared recovery with several possible endings required at least two openings with both a win and a complete miss. Stop here.

## Changing the reply to an identical opening

[CL1115](../cl1115_recovery_clock/README.md) found that a teacher starting four ticks into recovery retained 23 of 24 reliable rescues. Waiting for the first inward observation retained zero. [CL1116](../cl1116_time_corridor/README.md) protected one ending for each previous win and found conflicting preparation requirements. [CL1609](../cl1609_split_pace/README.md) recovered no complete misses by moving earlier toward the usual strike.

This diagnostic starts from the first five [CL909](../cl909_intercept_games/README.md) carried games in order. Restore each game's optical gain from its own earlier original histories. Use each opening's original reply seed, then replace that field alone with seeds from games 6, 12 and 18 positions later in the same archive. Each branch uses the unchanged direct motor and new camera observations through the second arm award or point termination. The player never sees the seed or the diagnostic image features. Replay the commands separately without the player and check the native event digest.

Every opening reproduced the original command history through arm contact and the same native contact record in all four runs. The five original branches reproduced every archived command, public input and event through the cut. All 20 command replays matched. The TT2260 opponent used its first choice on all 20 follow-ups. The arm kept all five original second returns and scored 13 of 15 with a different reply seed.

| Opening | Legal arm returns of four | Lateral bounce span, mm | Depth span, mm | Forecast lateral span, mm | Forecast height span, mm |
|---|---:|---:|---:|---:|---:|
| 3125 | 4 | 262 | 105 | 351 | 73 |
| 10728 | 4 | 378 | 459 | 448 | 340 |
| 4391 | 3 | 488 | 367 | 605 | 82 |
| 8887 | 4 | 290 | 452 | 371 | 248 |
| 8241 | 3 | 363 | 443 | 438 | 134 |

Spans are maxima minus minima within an opening. Bounce locations come from native legal-return events for grading. Forecasts come from the public cue. On 4391 at offset 18 the ball hit the floor after touching the blade. On 8241 at offset 6 it bounced on the arm's own half.

## What the player could distinguish

Each opening yields six dependent pair comparisons. A deadline uses the earlier of the two observed times. The table counts pairs that differed at least once by the deadline. The image columns use the stereo frames already captured for the ball tracker. A mask difference requires [CL323](../cl323_opponent_pixels/README.md) detections in both eyes of both frames and at least two pixels between centroids in one eye. The delay column charges two additional 60 Hz controls after that exposure. This is a sensitivity check, without a measured processing deadline.

| Deadline | Any image change | Rival mask | Mask after delay | Player input | Issued command |
|---|---:|---:|---:|---:|---:|
| Four ticks into recovery | 30 | 13 | 4 | 0 | 0 |
| Previous arm award received | 30 | 30 | 30 | 0 | 0 |
| First inward ball packet | 30 | 30 | 30 | 30 | 0 |
| Usual strike cue | 30 | 30 | 30 | 30 | 30 |

All four early delayed differences came from 4391. The mask first differed in cropped frames in 29 pairs and full frames in one. A pixel change can reflect rendering or crop effects. Detecting the dark rival paddle by color assumes the existing appearance and can pick up unrelated features.

Across all 30 pairs only the ball reading differed at the first unequal player input. That difference came 9–30 ticks after the previous award receipt, median 21. The delayed mask led it by 30–58 ticks, median 49. The first command difference came at the earlier usual cue in every pair, another 9–25 ticks after the first input difference, median 20.

Distinguishing two observed images does not tell a player which future action to take. [CL433](../cl433_visible_recovery/README.md) and [CL611–613](../cl611_rival_track/README.md) already caution against mapping a rival image directly to a posture. These first follow-ups offer little evidence about later rally failures. No changed policy, learned benefit, qualification score or live timing claim.

## Reproduction and cost

Verify the archive in place. For a new run use a disposable checkout without generated trials or results. The CPU stop may change the number of complete opening groups on another machine.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1617_recovery_forks/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_recovery_forks.py
```

```sh
taskset -c 3 .venv/bin/python -m scripts.continual.recovery_forks
taskset -c 3 .venv/bin/python -m scripts.continual.recovery_forks_score
```

An initial run stopped at the first opening because an in-memory contact and its JSON representation compared differently as Python objects. The event digest already matched. Compare the contact by canonical JSON too. Reserve 30 CPU seconds for that attempt and setup, reducing the next-group budget from 235 to 205 seconds. The sixth group would have exceeded the revised budget using the largest completed group cost. The successful run consumed 198.10 process CPU seconds through the final record, 204.97 including shutdown and children, and 209.12 wall seconds. Scoring took .36 CPU seconds. The partial attempt was not separately timed. No results from it entered scoring.
