# CL1399 · Anticipating a third contact helped one set of setups

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/next_flight.cjs) · [Independent reconstruction](../../scripts/continual/next_flight_score.py) · [Results](results.json)

Repeated both development panels with complete simulated camera and body feedback. Keep the table arm prior, learn from earlier ordinary attempts within each setup and keep real-time corrections and the same physical preparation as CL1389. The new motor anticipates one more crossing and learns a gradual follow-through in simulated bounce practice. It uses the same 40 ms side-view delay assumption. The pitch estimate is relative to activation. Existing absolute and incremental limits apply. Verified every new movement independently from the public inputs and checked identical initial conditions before the first different command.

| 32 drops per panel | Hits | Powered second / also third / also fourth | First offers | On switches | Other repeats | Third rise per drop |
|---|---:|---:|---:|---:|---:|---:|
| CL1389 | 29 | 21 / 8 / 0 | 4 | 9 | 16 | 18.70 mm |
| New on CL1389 | 32 | 21 / 9 / 2 | 4 | 9 | 19 | 21.77 mm |
| CL1391 | 25 | 23 / 2 / 0 | 3 | 6 | 16 | 20.56 mm |
| New on CL1391 | 23 | 22 / 1 / 0 | 3 | 6 | 14 | 20.61 mm |

The first contact is excluded. Consecutive powered hits require blade speed over .05 m/s and rise at least 45 mm. Both players missed activation on 138830 and 139128, held all eight waits, had median one and no runs of eight. New gained 138808, 138829 and 138835, lost 139116 and 139122. The direction on each panel held at all five thresholds from 35–55 mm. No consistent play gain. Stop before another frozen comparison. The two players here both update from earlier movements. See [CL1401](../cl1401_profile_swap/README.md) for a fixed history test.

| Matched movements, new vs old | CL1389 histories | CL1391 histories |
|---|---:|---:|
| Measured rapid reversals/s | .939 vs 1.095 | 1.250 vs 1.573 |
| Measured median speed, degrees/s | 17.43 vs 16.65 | 15.65 vs 14.96 |
| Median measured jerk per speed | 563 vs 556 | 561 vs 612 |
| Issued rapid reversals/s | 2.581 vs 2.347 | 3.629 vs 2.581 |
| Median measured travel over 133 ms from last active command | .559° vs .972° | .664° vs .892° |
| Maximum over the same windows | 1.845° vs 1.873° | 1.637° vs 1.817° |

Matched within each pair of runs, 25.57 and 24.80 seconds. Stopping farther from the activation position can reduce subsequent travel. Issued reversals worsened on both panels. The [independent pitch calculation](../../scripts/continual/next_pitch.py) matched 790/790 and 743/746 synthetic Ready receipts after applying separate absolute limits. Those limits altered 268 and 242 proposals. Three estimates differed slightly on 139102, 139120 and 139121. No real recordings or device test. Keep the previous player and offline kit.

Run `python -m scripts.continual.native_batch next_flight 0 1 2 3` then slots 4–7. Run `python -m scripts.continual.next_flight_score repeat`, then with `fresh`, then without arguments. CPU 425.07 s generation and 154.41 s verification and comparison, excluding external processes.
