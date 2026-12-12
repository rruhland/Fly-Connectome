# Does the wrist forecast cutoff transfer?

**All three wrist players earned the same score on each of eight new TT478 starts.** The [earlier causal result on 6910](../tt1441_retained_play/README.md) motivated a prospective check. Here, expiring the forecast changed commands on just one start, which both players lost.

## What was frozen

The [protocol](protocol.json) enrolled eight measured openings and 16 continuations before play. The TT1126 allocator used 2,536 [supplied manifests](sources.json.gz) and 84 additional stock files. It excluded previously reserved measured releases and duplicate flight fingerprints. Four compact and four lateral assignments alternated in order. This is a small simulation transfer check on the same opponent family.

All three players used the corrected TT1057 assembly, the 134° wrist camera, TT1110 registration learned during earlier stereo practice, and the TT1348 waiting pose. Each game restored the same TT937 motor checkpoint. Only 30 Hz wrist RGB, capture-time encoders, 60 Hz reference and public outcomes entered play. Motor memory updated within each game. An opponent miss triggered another point. The count excludes serves. A plus means the game stopped at two paid returns. Other games ended on an arm fault.

| Start | TT1371 previous | TT1416 extended | TT1440 cutoff |
|---|---:|---:|---:|
| 9896 | 2+ | 2+ | 2+ |
| 6389 | 2+ | 2+ | 2+ |
| 4734 | 2+ | 2+ | 2+ |
| 3407 | 0 | 0 | 0 |
| 8318 | 2+ | 2+ | 2+ |
| 5333 | 0 | 0 | 0 |
| 9573 | 1 | 1 | 1 |
| 11237 | 2+ | 2+ | 2+ |

Each player had five censored and three complete games, totaling 11 paid returns. TT1416 and TT1440 both retain the fitted crossing and supporting rays for up to 240 ms. TT1440 restores the TT1371 output expiry after 145 ms without a successful fit, switching to the ordinary optical fallback. TT1371 clears old rays sooner. Its commands matched TT1440 throughout the panel. TT1416 first differed from TT1440 at tick 83 on 3407.

## What the camera could estimate

[TT1486](../../scripts/experimental/tt1486_wrist_witness.py) reissued all 1,572 TT1440 commands in native physics across nine points. All RGB hashes, native ball state labels, events and placement digests matched. Reconstructing the optical and motor decisions from wrist observations, encoders, reference and public outcomes reproduced every command and final memory. Native rerender covered the TT1440 trajectories. All 24 live games had an independent event and score recount.

[TT1487](../../scripts/experimental/tt1487_wrist_review.py) compared all three optical readouts on the same [public histories](../tt1486_wrist_witness/evidence.json.gz). The evaluator selected incoming control ticks with longitudinal position from −1.53 to −0.50 m and velocity below −1.1 m/s, including propagation ticks. Across all deliveries on the TT1440 trajectories, the previous tracker supplied 187 estimates out of 226, the extended tracker 205 and the cutoff tracker 191. On 187 common ticks all three had 9.31 mm median position error and 30.05 mm at the 90th percentile. Their corresponding velocity errors were 0.150 and 0.294 m/s.

On the 14 incoming ticks affected by the cutoff, the ordinary fallback was empty. The extra TT1416 forecasts had median position error 32.11 mm and 90th percentile 44.30 mm. There was also one output difference outside this incoming window. Four of the eight games had at least one output difference. The [summary](summary.json) reports the age of each edited estimate in control ticks.

The live first-delivery comparison allows arm movements to differ while requiring identical native ball states until the first near contact. On 110 common ticks out of 130, all three had 11.93 mm median position error. TT1416 supplied 13 additional estimates. These results show no score advantage for either forecast horizon. The short cap precludes conclusions about sustained rallies.

The first preflight failed while converting a feed path outside the repository to a relative path. The successful protocol pins the feed by content hash. Play and verification took about 144 CPU seconds. Including the failed preflight brought the total to roughly 157 CPU seconds against a 150-second budget.

Run the lightweight saved checks from the repository root.

```sh
taskset -c 2 .venv/bin/python tests/test_tt1485_wrist_transfer.py
```

To reconstruct the live comparison from saved evidence, use the repository environment with `PYTHONPATH=.:src`, `MUJOCO_GL=egl` and one thread each for BLAS, OpenMP and Mesa. Run `python -m scripts.experimental.tt1487_wrist_review`. The [live runner](../../scripts/experimental/tt1485_wrist_transfer.py) prevents enrolling over an existing protocol.
