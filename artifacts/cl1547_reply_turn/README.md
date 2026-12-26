# CL1547 · When the camera first sees the ball turn

**Stop the new trigger.** On the 24 [CL1543](../cl1543_local_drive_play/README.md) second shots it advanced six prior wins and none of the three misses. The existing inward velocity signal already preceded the ordinary cue by 9 reads for 12507 and 21 for 13492, versus two for 7278. An earlier camera packet alone leaves the two longer opportunities unexplained. On those two, check whether the **estimated crossing and the blade center** actually converge as the cue is revised. On 7278 first test whether a different striking posture can be reached from the existing recovery.

**Correction.** The archived three-shot comparison originally reported 45 reads on 12507. A previous failed feed occupied 36 reads on the game clock. [CL1548](../cl1548_blade_error/README.md) subtracts it before indexing the point and verifies the corrected lead against encoders. Use that result for this one timing entry. The original file and script remain available for reproduction. Neither the earlier-trigger decision nor any arm result changes.

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/reply_turn.py) · [Evidence](results.json) · [Tests](../../tests/test_reply_turn.py)

## What could the player read?

Start four reads into recovery. Use the first consecutive y decrease over 20 mm from beyond .5 m, falling back to the ordinary inward velocity threshold. A missing observation breaks the difference. The early key appends the position difference divided by .10 m to the [CL927](../cl927_early_motion/README.md) optical key, with zeros on fallback. Predict the player's own five mean reference increments over its first six commands. Write only after they are available. Read at the cue earns no lead or prediction. Practice on 159 CL909 follow-ups then test on 113 CL914 follow-ups.

| Reader | Strong pan correct / 93 | Mean vector error (rad/read) |
|---|---:|---:|
| Velocity, updating | 92 | .01222 |
| Position or velocity, updating | 89 | .01518 |
| New reader, frozen | 89 | .01510 |
| New reader, cold updating | 81 | .02078 |
| New reader, rotated labels | 48 | .03897 |

Five gained two cycles, 15 gained four and 93 gained none. All three newly incorrect predictions were on previous wins. Changing the key also changes memory for future predictions. These are forecasts of the historical actions including mistakes. No commands changed.

## How late was it?

For 24 missed shots rescued at all three heights from recovery in [CL1115](../cl1115_recovery_clock/README.md), ten triggers advanced. Every new read came after the last sampled stable start, by 4–70 cycles (median 20 at 60 Hz). Unsampled starts could still work. Independently check whether the original reference at each read can still reach the [CL1116](../cl1116_time_corridor/README.md) reference five cycles before estimated impact.

| Sufficient reference travel | Recovery | New trigger | Velocity |
|---|---:|---:|---:|
| Command cap | 24 | 10 | 9 |
| Historical five-cycle speed estimate | 22 | 1 | 0 |

All 224 original wins retained travel room under both checks at every clock. The command cap excludes reproducing that particular reference from the original prefix in 14 cases. Actual physical feasibility depends on acceleration, torque, clearance and the strike. Even two native recovery saves fail the historical speed estimate.

Exploratory follow-up found nine of ten CL914 rescues past the command deadline. Four (games 33, 35, 39 and 44) lacked only positive elbow travel, .123–.288 rad. At the historical speed scale they would need 1.046–1.266 rad already in place. A common increase preserving every practice win's estimated elbow travel could reach only .556 rad. Check native movement on these four before interpreting either estimate. Avoid another shared preparation sweep. No active games, learning advantage, physical impossibility or qualification claimed.

## Reproduce

From the repository root, with the development archives present. Recorded analysis CPU 1.11 seconds. An earlier run used 1.47 seconds with an absolute source path and gave identical results. Four tests passed.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.reply_turn
.venv/bin/python -m pytest -q tests/test_reply_turn.py
```
