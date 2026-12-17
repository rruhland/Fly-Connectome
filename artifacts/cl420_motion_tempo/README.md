# CL420 · Pace changes made ten losses recoverable but learned timing lost ground

[Protocol](PROTOCOL.md) · [Clock](../../scripts/continual/motion_tempo.py) · [Trials](../../scripts/continual/motion_tempo_trials.py) · [Audit](../../scripts/continual/motion_tempo_score.py) · [Results](results.json) · [Transfer design](TRANSFER.md) · [Fit](../../scripts/continual/tempo_transfer.py) · [Transfer results](transfer.json) · [Tests](../../tests/test_motion_tempo.py)

Resample cumulative joint commands along the acquired CL404 path using a quadratic clock that passes through the cue and requested arrival phase at a selected speed. Rate clipping and 4096-step reference rounding can change the path. The reference action uses the same quantization. These are 81 CL387 and 55 CL410 opportunities with regular sensing. Distinct launch identifiers between panels and from practice. Development histories and the existing assisted forecast. Stability here and in CL421–424 means a legal award at nominal and both ±1 mm height changes.

| Clock at arrival | Contacts | Legal | Stable | Stable rescues of a nominal failure |
|---|---:|---:|---:|---:|
| Original | 121 | 96 | 82 | 0 |
| Half speed | 114 | 25 | 15 | 2 |
| 1.5 times | 120 | 96 | 83 | 3 |
| Any of three phase changes | 122 | 101 | 91 | 3 |
| Any of three speeds | 122 | 104 | 93 | 5 |
| Any of nine | 123 | 108 | 104 | 10 |

The last three rows give a separate hindsight ceiling per column. Phase settings include the unchanged clock. Five stable rescues in each panel with all nine settings. Three rescues move a joint at least .10 rad by tick 18 relative to the original. Support passed. The scorer rebuilds all commands from public input. An early implementation used the wrong sign on the quadratic term. A monotonicity assertion halted it before results. The corrected code tests endpoints, slope, monotonicity and integrated displacement.

Learn the clock from the other panel using centered practice awards and a linear plus Gaussian kernel. The same practice inputs include repeated physical attempts. Choosing the best constant on practice selected the original on both panels. Wins-only learns a distribution over successful settings.

| Policy | Legal / stable A | Legal / stable B | Saved / displaced |
|---|---:|---:|---:|
| Original or practice constant | 55 / 49 | 41 / 33 | 0 / 0 |
| Award differences | 52 / 46 | 41 / 36 | 4 / 7 |
| Wins only | 48 / 42 | 38 / 33 | 8 / 18 |
| Shuffled contexts | 55 / 48 | 38 / 29 | 3 / 6 |

**Stop.** Comparing outcomes on the same inputs was better than imitating successful settings in isolation, but learned timing returned three fewer balls than the unchanged motor. No online or live-game claim.

With CL161 settings run `python -m scripts.continual.native_batch motion_tempo_trials 0 1 2 3`, then run modules `scripts.continual.motion_tempo_score` and `scripts.continual.tempo_transfer`. The 2,424 native branches used 86.88 worker CPU seconds in 39.76 seconds elapsed. Nine command arrays took 11.42 ms median as a batch. Scoring the transfer used .29 CPU seconds. Costs exclude the aborted development run, compilers and verification.
