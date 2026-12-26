# CL1580 · A movement change with the same immediate awards

[Protocol](PROTOCOL.md) · [Native intervention](../../scripts/continual/aligned_pair_native.py) · [Scoring](../../scripts/continual/aligned_pair_score.py) · [Trials](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_aligned_pair.py)

**Every first command changed. All 423 nominal awards stayed the same.** The aligned response retained two additional legal returns across the three heights and lost none. This is a useful intervention for studying the opponent's next reply. It cannot explain improved nominal awards at the present stroke.

Use the same CL908 donor bank, local weights and six-coordinate assisted camera forecast. The original response blends integrated joint travel, end rate and clock offset before decoding. The alternative first interpolates each example's accumulated rates to the current clock, then blends the resulting rates. The actor uses no movement search. The comparison changes no observation, action limit or history threshold. Keep the original short-history revision outside these trials.

| Approaches | Count | Nominal, both | Original / aligned stable | Original / aligned contacts | Command variation | Velocity variation |
|---|---:|---:|---:|---:|---:|---:|
| Opening | 72 | 72 | 70 / 70 | 72 / 72 | 2.619 / 2.616 | 20.84 / 19.83 |
| Ordinary follow-ups | 351 | 289 | 264 / 266 | 315 / 316 | 2.817 / 2.812 | 24.47 / 23.38 |
| First ordinary per game | 70 | 62 | 56 / 57 | 63 / 64 | 2.911 / 2.900 | 26.06 / 24.80 |

The last row is a subset of the second. Stable means receiving the legal award at nominal and ±1 mm. The original and aligned movements had identical nominal awards on all 141 CL909, 101 CL914 and 109 CL1102 ordinary follow-ups. CL914 and CL1102 each contributed one extra stable return. Measurements sum absolute consecutive changes across five joints over common prefixes, with measured joint velocity estimated at 60 Hz. The common horizon differs slightly from [CL1576](../cl1576_packet_duel/README.md), which compared against a different second movement.

Direct retrieval median / p99 on ordinary replies was .63 / 3.54 ms original and .63 / 2.77 ms aligned. No retrieval alone exceeded 16.67 ms. This excludes the sensors and all other processing. The original motion was always timed first. No performance guarantee.

The prespecified first-ordinary gate passed. Seventy of 72 games supplied one and all 70 changed at the cue without a displaced nominal win. [CL1584](../cl1584_aligned_play/README.md) tests delayed outcomes in complete simulated games. The subsets were specified before those new games. They are not new rosters.

## Reproduce

The native process independently verified 2,538 original and perturbed movements with 72-read observation horizons and zero rates following the 46-rate command. Recorded CPU was 109.98 seconds plus .90 for scoring. Use the CL1576 environment and a disposable checkout without generated trials for regeneration.

```sh
taskset -c 2 .venv/bin/python -m scripts.continual.aligned_pair_native
taskset -c 2 .venv/bin/python -m scripts.continual.aligned_pair_score
taskset -c 2 .venv/bin/python -m pytest -q tests/test_aligned_pair.py
```
