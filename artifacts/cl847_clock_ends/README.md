# CL847 · The carried camera clock added hits on the same two long runs

[Protocol](PROTOCOL.md) · [Generation](../../scripts/continual/clock_ends.py) · [Replay and scoring](../../scripts/continual/clock_ends_score.py) · [Results](results.json) · [Checks](../../tests/test_clock_ends.py)

**All 20 open [CL845](../cl845_clock_replication/README.md) flights ended within eight seconds.** The carried clock gained five active hits and five in-band hits over a per-offer clock. Both reached eight consecutive hits on exactly the same two releases. At identical carried timing, enabling pitch adaptation gained 27 active hits. The six flexible releases supplied 26 of those. The original clock and fixed 50 ms clock each also reached eight twice, on different releases. The original replication decisions stand.

## Complete first drops

Each arm has 12 releases. All missed 84501, had ten active second contacts and held the prepared reference during all four waits. The first contact was passive. Active requires local paddle upward speed above 50 mm/s and a rise of at least 45 mm. In-band counts require 140–180 mm. A pair requires active contacts two and three. Through four adds contact four. Runs count consecutive active hits anywhere.

| Compensation | Pair / through four | Active at 2 s → end | In band at 2 s → end | Rigid / flexible active | Median / best run | Releases reaching eight | Edge / settled |
|---|---:|---:|---:|---:|---:|---|---:|
| Original 33⅓ ms | 8 / 4 | 26 → 43 | 6 → 18 | 20 / 23 | 2 / 16 | 84503, 84510 | 8 / 4 |
| Constant 50 ms | 8 / 7 | 32 → 42 | 12 → 18 | 19 / 23 | 3 / 11 | 84506, 84513 | 8 / 4 |
| Per offer | 9 / 7 | 34 → 58 | 14 → 31 | 19 / 39 | 3 / 14 | 84506, 84510 | 9 / 3 |
| Carry | 9 / 7 | 35 → 63 | 14 → 36 | 21 / 42 | 3.5 / 16 | 84506, 84510 | 8 / 4 |
| Carry, frozen pitch | 7 / 6 | 28 → 36 | 4 → 7 | 20 / 16 | 2.5 / 9 | 84503 | 7 / 5 |

Of the 20 continuations, 19 ended at the edge and 84506 frozen settled. The last contact across the panel was at 6.288 s on 84510 original. Three pending rises became active. On 84505 per-offer and carry, hit six rose from 28.3 mm at cutoff to 161.5 mm. On 84513 frozen, hit seven rose from 30.6 to 64.0 mm. No early score changed.

## Sensitivity to individual releases and rooms

Entries give paired differences in active hits, in-band hits and number of releases reaching eight. For each metric separately remove the largest favorable release or largest favorable room of three. The final column removes 84506 across arms. Carry's 16 consecutive hits there tied the original's 16 on 84510, with the lower seed chosen in advance.

| Difference | All | Drop best release | Drop best room | Drop 84506 |
|---|---:|---:|---:|---:|
| Per offer minus original | +15 / +13 / 0 | +2 / +3 / −1 | −2 / −1 / −1 | +2 / +3 / −1 |
| Per offer minus 50 ms | +16 / +13 / 0 | +6 / +5 / −1 | +6 / +5 / −1 | +13 / +9 / 0 |
| Carry minus original | +20 / +18 / 0 | +5 / +7 / −1 | +1 / +3 / −1 | +5 / +7 / −1 |
| Carry minus 50 ms | +21 / +18 / 0 | +10 / +9 / −1 | +10 / +9 / −1 | +16 / +13 / 0 |
| Carry minus per offer | +5 / +5 / 0 | +3 / +3 / 0 | +3 / +3 / 0 | +3 / +4 / 0 |
| Carry minus frozen pitch | +27 / +29 / +1 | +14 / +18 / 0 | +10 / +14 / 0 | +14 / +18 / 0 |

- **Timing** improved carry over original on five releases, losing active hits on 84503 and 84510. Room 1701 supplied 19 of the 20 net hits. Against 50 ms, carry gained on six releases and lost on 84513. Against per-offer timing, carry gained on 84503, 84506, 84510 and 84515 and lost on 84513. On that last release per-offer timing had eight active hits, seven consecutive.
- **Pitch adaptation** improved active counts on seven releases, losing on 84503 where the longest streak fell from nine to seven. Two flexible releases crossed eight but one rigid release dropped below it. The gain in in-band hits split eight rigid and 21 flexible. The earlier pair and through-fourth gains from CL845 hold.
- **Remove each arm's own best** in table order and 27, 31, 44, 47 and 27 active hits remain. Best remaining streaks are 10, 9, 14, 15 and 7. The omitted seeds differ, so use the paired table above for comparisons.

## Matched 500 ms after expiry

[CL846](../cl846_clock_rebound/README.md) replays each issued reference from the start of preparation. The assigned disturbance reproduced every recorded joint reading. In quiet replay the same commands drove the unperturbed response. Start at the first stopped read and count direction changes above 3°/s. Path sums lengths of five-joint displacements. Excursion is the largest distance any joint travels outside the span between its first and last readings. Report ten common releases. Exclude 84501 (miss) and 84515 (carry had no observed expiry at cutoff). The hold durations match, while incoming speeds, stroke counts and expiry times can differ.

| Compensation | Assigned path median ° | Excursion median / max ° | Reversals | Quiet path median ° | Quiet excursion median / max ° | Quiet reversals |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1.595 | .204 / .385 | 13 | 1.252 | .110 / .205 | 3 |
| Constant | 1.438 | .095 / .323 | 3 | 1.328 | .074 / .163 | 2 |
| Per offer | 1.366 | .155 / .288 | 11 | 1.176 | .077 / .187 | 4 |
| Carry | 1.408 | .143 / .313 | 9 | .890 | .104 / .161 | 2 |
| Frozen | 1.256 | .144 / .238 | 6 | 1.021 | .040 / .244 | 3 |

Carry reduced excursion on seven of ten against original but on only four against 50 ms and three against frozen. Without the recurrent disturbance, the comparison with original split five each way. Six of the 50 matched holds needed extra constant references at 30 Hz to complete the window. These were 84502 and 84505 constant (8 and 10 reads), 84511 constant, per offer and carry (3 each), and 84513 original (15). The archive also identifies four padded holds on excluded 84515. As a post hoc check, restricting to the six releases with fully recorded windows in all arms gave assigned median excursions .167°, .095°, .191°, .143° and .155° in table order. This reverses the per-offer median advantage over original.

## Reproduction and limits

Use [CL845's environment](../cl845_clock_replication/README.md) with the pinned public Desk 65 object, Node and OpenCV 4.12. From the repository root run the commands below. The first Python command generates 20 incremental archives on three workers. The scorer also runs on the committed archives alone. Python CPU time was 130.70 s for generation and 22.96 s for scoring, 153.66 s total excluding tests and Node. Scoring separately recorded 21.20 s of child CPU. Generation did not meter child CPU.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.continual.clock_ends
python -m scripts.continual.clock_ends_score
python -m pytest -q tests/test_clock_ends.py tests/test_clock_replication.py
```

The replay checks CL845 hashes, recomputes the chronological clock history from its saved calibration observations and delivers each estimate once after the identical 30-read preparation. Generation restarts every open case from initialization and matches prior traces and detections exactly. Verification reissues public actions and checks mechanics for 60 releases and 20 waits. In [results](results.json), `groups` contains every release, `extensions` gives amended contact numbers and final contact times, `effects` holds paired differences, and `rebound` holds individual motion windows and summaries. The original clock is `body`. The horizon is the verification cutoff in seconds. This completes a small simulated roster under a nominal grip and changing optics. It provides no new independent replication, table retention or physical validation.
