# CL1472 · Thirty-three milliseconds cost nearly half the table returns

[Protocol](PROTOCOL.md) · [Transport](../../scripts/continual/table_queue.py) · [Checks](../../scripts/continual/table_queue_score.py) · [Results](results.json) · [Tests](../../tests/test_table_queue.py)

On six paired development starts the [CL909 player](../cl909_intercept_games/README.md) lost 21 of 44 returns with either added delay. With both, it lost 35. Each single queue cost more than the quarter specified for continuing to [clock adjustment](../cl1476_timed_intercept/README.md).

| Additional delay | Complete scores | Total | Median | Contacts | Legal openings | Turns/s | Jerk/speed |
|---|---|---:|---:|---:|---:|---:|---:|
| None | 4 8 3 2 9 18 | 44 | 6 | 46 | 6 | 7.74 | 907 |
| Public image packet | 1 3 7 3 7 2 | 23 | 3 | 26 | 6 | 7.33 | 1010 |
| Issued command | 1 3 7 3 7 2 | 23 | 3 | 26 | 6 | 7.33 | 1010 |
| Both | 3 1 1 3 0 1 | 9 | 1 | 13 | 5 | 7.26 | 1190 |

Each queue delays delivery by two 60 Hz cycles. Camera processing still runs on the original schedule. The action queue accepts one direct five-joint increment per cycle with the usual bound of .8 in normalized units, initially applying holds. The controller remembers its requested reference, including pending writes. Encoders and scoring receipts stay current. Clear queues on each serve. No body slowdown, servo noise, settling model or driver rejection. [Desk evidence](../cl1473_desk_bandwidth/README.md) separates those effects.

The acquired motor retrieves joint travel, final rates and timing from simulated demonstrations. It uses a hand-designed smooth decoder, public ball forecast, cue logic and automatic recovery. On short tracks it can adjust the remaining commands four cycles in. Later optical evidence updates a scalar gain even on failed strokes. This learning persists through games. The movement bank stays fixed. Neither delayed signal gets explicit compensation here.

**Why the equal scores matter.** On all six pairs the two single queues produced identical applied actions, raw observations, events and placements. This player's initially planned movement can be shifted by either mechanism. The player experiences different histories. Any encoder correction, change in readiness, different previous stroke or camera gap could break this equality. Identical scores alone cannot identify which delay occurred.

The reactive opponent answered every legal shot. Native play had 34 multidimensional changes among 44 replies, with pace 2.30–5.53 m/s. Each starting feed is paired. Later feeds depend on the arm. Every series ended on arm faults. Opponent misses preserve the count and new serves add nothing. CL909 motion metrics average full games at 60 Hz, counting sign reversals above .001 rad on both sides and dividing RMS jerk by RMS speed in s⁻². A low turn count may reflect short games. These are previously played simulations, without hardware or qualification evidence.

## Reissue

Use a disposable checkout with the native CL907 environment, camera dependencies and archived allocation. Regeneration writes experiment files. For this series and its timing follow-ups, slots 0–3 play, slots 4–7 replay the applied actions under native physics and reissue the controller, and the scorer checks hashes, native evidence, scores and optical learning using the delivered packets. Native also matched an unwrapped player command for command. Recorded CPU 541.11 s.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1
python -m scripts.continual.native_batch table_queue 0 1 2 3
python -m scripts.continual.native_batch table_queue 4 5 6 7
python -m scripts.continual.table_queue_score
```
