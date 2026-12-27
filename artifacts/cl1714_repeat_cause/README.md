# CL1714 · Where sideways drift matters

**Lively second lifts were often lost to drift. Most third lifts also lacked paddle speed.** Keep the existing controller. The estimates below are diagnostic interventions in simulated ball motion. No controller gets access to impact information or an extra action.

[Protocol](PROTOCOL.md) · [Reissue](../../scripts/continual/repeat_cause.py) · [Records](results.json.gz) · [Exploratory timing check](../../scripts/continual/repeat_cause_cue.py) · [Timing records](cue.json) · [Tests](../../tests/test_repeat_cause.py)

Reissue the [CL1710](../cl1710_delay_readout/PROTOCOL.md) command histories. The 96 changed-arm assignments use four variations of each of 24 films, half lively (.78/.80) and half weak (.60/.62). All four readouts match all archived 45 mm, 50 mm and timing minimum scores. The original-arm prior replays the physical contacts within 10⁻⁷ SI. Count consecutive pre-expiry powers starting at physical contact two, above 50 mm/s and at least 45 mm rise. Pairs mean two powers on the same offer. Keep cameras, subsequent commands, spin immediately after impact and expiry fixed. At physical impact two, zero the indicated outgoing velocity component after the impulse. The first two contacts match exactly across interventions and timing shifts.

| Changed-arm prior, 48 lively reissues | Powers | Reached 1 / 2 / 3 / 4 | 50 mm | Sum of minima across 0 and ±10 ms |
|---|---:|---:|---:|---:|
| Original | 67 | 44 / 22 / 1 / 0 | 67 | 61 |
| Continue plane past edge from impact three | 89 | 44 / 42 / 3 / 0 | 89 | 83 |
| Zero x once | 67 | 44 / 22 / 1 / 0 | 67 | 61 |
| Zero y once | 90 | 44 / 41 / 5 / 0 | 90 | 83 |
| Zero both once | 90 | 44 / 41 / 5 / 0 | 90 | 83 |
| Zero both each time from impact two | 93 | 44 / 41 / 8 / 0 | 93 | 84 |

Zeroing y once gained 4 / 6 / 6 / 7 powers by camera group with no losses. On the original arms the same intervention raised lively powers 18 → 24, pairs 6 → 11, triples 0 → 1. Weak powers stayed 10 on original arms and improved 34 → 36 on changed arms, both gains on film 169311. Counting through the original held tails adds zero lively powers and two weak openings on changed arms. It does not measure benefits from more actions or alter permission.

Of the 22 lively prior runs stopping at one, all next crossed outside the face. At the extrapolated patch 20 met every other gate. Of 21 stopping at two, 20 lacked speed on the next crossing and 19 of these were also outside. Counting edge exits alone obscures this. The extended plane extrapolates local angular velocity, including far off the face. Only the first missed crossing shares the native trajectory. Changing departure direction can also change arrival time, speed and patch, so the two tests need not agree.

The signed readout earned three extra first lifts but lost four repeats. Two were spatial misses on 169321 and 169333 at radii 81 and 80 mm. Zeroing y once recovers both. The two losses on 169328 were already inside at 61 mm, with rises of 71 and 69 mm but upward speeds only 19 and 14 mm/s. Neither returned. On changed lively assignments signed powers rose 65 → 92 after zeroing y once, pairs 18 → 41 and triples 1 → 5. The same approximation applied to every departure gave 98 powers, 41 pairs, 11 triples and zero fourth lifts.

## Can early images identify the sign?

Exploratory after seeing these outcomes. Take the first public positive vertical speed sample during active control and the next distinct sample. The sign of their y slope agrees with the subsequent outgoing y velocity at impact two on all 19 prior pairs gained by suppressing y. Seven went positive and 12 negative, on eight distinct films. The second sample arrived a median 180 ms before impact two (148–238 ms). At fixed crossing time the radial excess divided by flight duration gives an optimistic lower bound on the lateral speed change needed to return inside, median 106 mm/s (9–311). Changing the arrival time invalidates this bound.

Across all 44 lively prior openings the slope sign agreed only 36 times. Signed had 23/23 among gains and 38/46 overall. Selection uses hindsight. The second sample is available early but these films cannot demonstrate that a real joint change can achieve the correction. Measure controllable y departure at contact two while preserving vertical launch and recovery speed at contact four. Require changed camera feedback before any behavioral claim.

Run the modules in order in a disposable checkout without their generated records, using one numerical thread. CPU including reaped children was 7.73 + 1.46 = 9.20 seconds before rounding, excluding exploration and tests. After switching to repository-relative source paths, a 7.48 CPU second verification rerun reproduced every score and timing observation. A rerun changes dependent hashes. Three tests passed.

```sh
.venv/bin/python -m scripts.continual.repeat_cause
.venv/bin/python -m scripts.continual.repeat_cause_cue
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_repeat_cause.py
```
