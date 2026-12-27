# CL1674 · Which movements need different openings?

**Reject the arm-specific adjustment.** It improved the prediction of subsequent encoder movement on all eight later public Desk activations. On two simulation panels it changed 31 of 45 active command histories, gained zero powered hits and displaced six against the same motor with that evidence erased.

The most useful result concerns what the learner must distinguish. On a grid of 2,121 rate choices per drop, sharing both choices across two arms cost only two of 162 possible hits under a three-point timing test. Requiring a single opening across all arrivals cost at least 27 hits, even with a separate perfect continuation for every arm and arrival. These are hindsight limits on recorded camera films. Each motor still uses its own encoder feedback.

[Protocol](PROTOCOL.md) · [Public readout](../../scripts/continual/paired_opening_credit.py) · [Replay](../../scripts/continual/paired_opening_screen.py) · [Results](results.json.gz) · [Action grid](../../scripts/continual/paired_opening_room.py) · [Grid scores](room.json.gz) · [Tests](../../tests/test_paired_opening_credit.py)

## A practical signal with the wrong consequence

[CL1667](../cl1667_motor_recourse/README.md) combined practice returns across two responses. Here retain each matched pair of incremental response models, acquired after ordinary carrier movements on its 56 earlier practice films. Compare how each member would have predicted the first nine encoder changes on the learner's last movement, using the actual command increments. Carry half of the previous log odds. At the next activation, weight the centered difference in practice streaks by the relative evidence for each pair. Add that correction to the existing opening values and, when a revised forecast arrives, to continuation values. Price the opening with its continuation selected using other practice launches. The motor still generates bounded rates on every read. Only the response and evidence states update during evaluation. The value tables use simulation rewards in prior practice.

The readout receives public cues and prior command and encoder data. It sees no score, test arm identity, simulator state or setup information during testing. Erasure removes only the paired evidence and exactly reproduces all 48 original CL1667/1668 release scores. Reversal exchanges which response receives which practice return. The original table-derived joint learner keeps updating in both. Reset and fixed are the original CL1667 controls. The most recent completed movement alone reproduced every updating command on the two original panels.

On [Desk 65](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv), observe 41–50 before predicting 51–58, then keep updating between activations. Average the paired forecasts over donors. First-nine-interval mean absolute errors were 1.280 counts with weighting, 1.507 erased, 1.888 reversed. The mean absolute weight difference exceeded .999 on each later activation. That near-certainty distinguishes two practice responses and cannot establish that either models the real arm. The calculation treats reads as evenly spaced and uses the zero reference before each first request. It cannot regrade any physical contact.

## Chronological control

Six releases per installation, four installations per panel. CL1652 uses carry films. CL1668 uses flexible films. Each player gets its own evolving commands, encoder feedback and observer. Count consecutive powered strikes starting at impact two, before expiry, requiring upward speed above 50 mm/s and subsequent rise at least 45 mm. Keep inactive offers at zero. There were 22 and 23 activations. Every median on the original panels was one and no player reached four or eight. Held controls are outside these films.

| Player | CL1652 hits / pairs / triples | CL1668 hits / pairs / triples |
|---|---:|---:|
| Paired evidence | 23 / 2 / 0 | 30 / 6 / 1 |
| Erased | 24 / 3 / 0 | 35 / 10 / 2 |
| Reversed | 24 / 3 / 0 | 33 / 8 / 2 |
| Opening adjustment alone | 24 / 3 / 0 | 33 / 8 / 2 |
| Continuation adjustment alone | 24 / 3 / 0 | 32 / 8 / 1 |
| Reset response | 24 / 4 / 0 | 33 / 8 / 2 |
| Fixed response | 26 / 5 / 1 | 34 / 10 / 2 |

First offers tied erasure at four and five hits. By offer the new learner earned 4, 3, 5, 5, 3, 3 on CL1652 and 5, 5, 4, 4, 5, 7 on CL1668. Losses against erasure were 165203, 166802, 166805, 166806, 166829 and 166833, all on .78. Omitting one installation left differences of −1 to zero and −5 to −2. At 40 and 50 mm combined totals were 58 and 49 against 66 and 54. Summing the worst of −10, zero and +10 ms on each fixed movement gave 52 for both players. Timing shifts advance or retard only ballistic motion.

| Response | CL1652 updating / erased / reversed | CL1668 updating / erased / reversed |
|---|---:|---:|
| Shoulder and elbow lag exchanged | 25 / 25 / 23 | 28 / 30 / 28 |
| Exchange on offers 3–4 then restore | 23 / 23 / 23 | 31 / 35 / 33 |
| Earlier Desk fit | 23 / 22 / 26 | 29 / 32 / 32 |
| Delayed fit | 13 / 15 / 15 | 25 / 25 / 24 |
| Rotated fit | 23 / 23 / 23 | 30 / 30 / 28 |

These are dependent reissues under changed mechanics. On CL1668, issued rapid turns fell from 38 to 25 but measured rapid turns rose from 21 to 27. On CL1652 those counts changed from 21 to 22 and 11 to 10. Median measured speeds changed from 17.51 to 17.41°/s and 18.17 to 18.52°/s respectively. Peak travel over 500 ms of held commands was 2.15° in both gentle runs and 2.51° to 2.54° on CL1652. The results retain issued and measured speed, jerk per speed, reversals and individual pitch commands.

## Where the choices matter

For each active offer, start at the ordinary flexible player's incoming body estimate separately on the original and exchanged arms. Grade every opening and continuation. Both choices refer to rate coefficients, so actual commands can still differ between arms. Preserve each arm's original feedback history through the previous offer. The following comparisons grant knowledge of every outcome on the current offer. Each cell shows nominal hits and then the sum of each arm and drop's worst score across the three timings.

| Choices allowed in hindsight | CL1652 | CL1668 | Both panels together |
|---|---:|---:|---:|
| Original flexible choices | 49 / 44 | 65 / 59 | 114 / 103 |
| One fixed opening and continuation | 54 / 46 | 72 / 68 | 123 / 112 |
| One fixed opening, continuation per arrival | 61 / 55 | 82 / 78 | 142 / 133 |
| One fixed opening, continuation per arm and arrival | 61 / 55 | 84 / 80 | 143 / 135 |
| Original opening, continuation per arm and arrival | 62 / 58 | 84 / 80 | 146 / 138 |
| Both choices per arrival, shared across arms | 70 / 63 | 101 / 97 | 171 / 160 |
| Opening per arrival, separate continuation by arm | 70 / 63 | 102 / 99 | 172 / 162 |
| Both choices per arm and arrival | 71 / 63 | 102 / 99 | 173 / 162 |

The combined fixed comparisons require the same opening across panels. Different choices by arm could still help under imperfect arrival information. A changed action also makes borrowed later images and expiry potentially stale.

### Transfer of a fixed opening

[Follow-up](FIXED.md) · [Code](../../scripts/continual/paired_opening_fixed.py) · [Data](fixed.json.gz)

In separate chronological replays, choose one opening using only the other panel's timing floors with a shared informed continuation per donor drop. Apply it throughout the target history using the original CL1667 public continuation readout. Opening 14 from CL1652 scored 37 vs 35 on CL1668 and 32 vs 30 exchanged. Each gained three hits and lost one. Both lost 166811 and gained on 166820 and 166828. Removing the continuation adjustment reduced scores to 31 and 30. The reverse transfer of opening 18 gave 23 vs 24 and 26 vs 25 on CL1652. Timing floors fell from 22 to 20 and 22 to 21. Opening zero chosen from average backed practice value gave 22 and 23 on CL1652, 32 and 29 on CL1668. No recommendation.

### Preserving the first score

[Coverage question](COVER.md) · [Exact search](../../scripts/continual/paired_opening_cover.py) · [Data](cover.json.gz)

Require the same action indices to succeed on both arms at all three timings. Among the 15 active .78 gentle arrivals all can pair and ten can triple. **Two choices suffice for every such pair**, openings 5 and 7 both followed by continuation 1. The best single choice covers ten. This does not solve selection. Opening 5 allows a robust first score on only seven of 20 active .62 drops across both panels, even with an informed continuation. Just one weak drop admits a common robust pair.

Across all 45 activations, 44 admit at least one guaranteed first score in this discrete test. Only openings 4 and 20 can preserve all 44 given separate well-chosen continuations. They allow 13 and 14 robust pairs. Opening 18 enables 21 pairs but leaves only 15 of 20 weak first scores available. The counts below take the worst over all six arm and timing combinations **before** maximizing over continuations. This stricter criterion gives one guaranteed score per drop and differs from the arm totals above.

| Opening | Weak first scores | Lively first scores | Pairs | Triples |
|---|---:|---:|---:|---:|
| 0 | 18 | 24 | 17 | 3 |
| 4 | 20 | 24 | 13 | 2 |
| 5 | 7 | 24 | 18 | 8 |
| 7 | 17 | 24 | 9 | 0 |
| 14 | 15 | 24 | 19 | 4 |
| 18 | 15 | 24 | 21 | 3 |
| 20 | 20 | 24 | 14 | 3 |

For each of openings 4 and 20, 72 of 101 continuations preserve all 44 available first scores even with one fixed choice across arrivals. The combination (20, 95) retains all 44 and covers ten pairs and one triple on those histories. The same combination selected on CL1668 transfers to CL1652 with 22 hits on each arm in chronological replay, below 24 and 25.

Test whether public evidence **before commitment** can identify when a more specialized opening is safe for the first score. Include ambiguous and unexpectedly weak rebounds. An apparent material cue arriving at revision is too late to recover every weak case. No change to authorization, launchers or hardware.

## Reproduce

Use a clean copy retaining these protocols and the CL1675 gentle film cache. Remove only the four generated gzip outputs in the copy. Each contains input hashes. The grid is indexed by arm, timing, opening and continuation. Coverage witnesses index the flattened opening × continuation grid in row-major order.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.paired_opening_room
.venv/bin/python -m scripts.continual.paired_opening_screen
.venv/bin/python -m scripts.continual.paired_opening_fixed
.venv/bin/python -m scripts.continual.paired_opening_cover
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_paired_opening_credit.py
```

Recorded CPU seconds were 87.52 grid, 13.36 screen, 4.24 fixed and 1.16 coverage. A filename collision with CL1351 during development was corrected and its exact original contents verified. The unchanged grid script's input path was updated and all hashes verified. Rerunning the screen after renaming took the place of a 13.70 s pass with identical results. Test passes used 2.17, 2.38 and 2.94 CPU seconds. Seven tests passed. Approximately 128 CPU seconds total for these runs, excluding short inspections and reused practice.
