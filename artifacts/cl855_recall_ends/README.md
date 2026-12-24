# CL855 · Recall gained hits over pooling on the switched visits

[Protocol](PROTOCOL.md) · [Continuation forks](../../scripts/continual/recall_ends.py) · [Replay](../../scripts/continual/recall_ends_score.py) · [Scores](results.json) · [Tests](../../tests/test_recall_ends.py)

**All 30 unfinished [CL854](../cl854_response_recall/README.md) flights ended by eight seconds.** Recall went from one active hit behind pooling at two seconds to 15 ahead. The entire difference came on the switched visits. Both methods reached the same number of active hits on restoration. Against reset, recall gained five active hits, lost three hits in the 140–180 mm band and reached eight consecutive hits on the same three releases. Dropping the most favorable visit left one fewer active hit than reset. Keep the original decision to stop this version of recall.

## Whole flights with short prior histories

Every arm had 12 offers and six waits. All missed 85402 and 85416. All waits stayed at their prepared references. Active hits require local paddle upward speed above 50 mm/s and rise of at least 45 mm. A pair requires active contacts two and three. Through four also requires the fourth. The first impact was passive. Runs count consecutive active hits anywhere in a flight.

| Learner | Active second | Pair / through four | Active at 2 s → end | In band at 2 s → end | Runs ≥8 | Median / best run | Edge / settled |
|---|---:|---:|---:|---:|---:|---:|---:|
| Play, start at permission | 9 | 9 / 6 | 35 → 55 | 10 → 24 | 3 | 2.5 / 14 | 8 / 4 |
| Reset, include preparation | 9 | 9 / 6 | 34 → 58 | 12 → 30 | 3 | 2.5 / 16 | 8 / 4 |
| Pool earlier motion | 10 | 8 / 7 | 37 → 48 | 11 → 21 | 1 | 3.5 / 11 | 8 / 4 |
| Recall earlier fits | 10 | 8 / 7 | 36 → 63 | 12 → 27 | 3 | 3.5 / 16 | 8 / 4 |
| Recall with axes rotated | 10 | 9 / 6 | 35 → 56 | 9 → 26 | 2 | 2.5 / 19 | 7 / 5 |
| Fixed from 18 earlier releases | 10 | 8 / 5 | 31 → 41 | 5 → 11 | 1 | 2 / 10 | 7 / 5 |

Of the 30 continuations, 29 ended at the edge and 85405 with rotated axes settled. The last impact across all arms was at 6.8 s on 85404 with rotated axes. No earlier contact's active status changed. Recall still lost a pair on 85411 and gained a fourth on 85413 against reset. Early pair and through-fourth outcomes matched pooling on every release.

## Where the later hits came from

The first three columns give active hits / hits in band over four offers each. Stream A used the original shoulder and elbow responses, then exchanged them, then restored them. Stream B followed the reverse order. The last two columns give total active hits split two ways, six offers per side. Each visit also changes other conditions, so these splits cannot isolate a tool or switch effect.

| Learner | First | Switched | Restored | Stream A / B | Rigid / flexible |
|---|---:|---:|---:|---:|---:|
| Play | 12 / 3 | 30 / 12 | 13 / 9 | 38 / 17 | 19 / 36 |
| Reset | 12 / 3 | 33 / 18 | 13 / 9 | 41 / 17 | 19 / 39 |
| Pool | 11 / 3 | 23 / 6 | 14 / 12 | 31 / 17 | 20 / 28 |
| Recall | 11 / 3 | 38 / 13 | 14 / 11 | 41 / 22 | 25 / 38 |
| Rotated | 12 / 3 | 31 / 15 | 13 / 8 | 42 / 14 | 16 / 40 |
| Fixed | 11 / 0 | 17 / 1 | 13 / 10 | 22 / 19 | 22 / 19 |

- **85404, flexible.** Recall and pooling were tied at five active hits. Recall finished with 16 and pooling with five. Reset also reached 16 and rotated axes reached 19, the overall best. The largest recall weight shifted from fresh (.458) at the first pitch readout to the previous wait 85403 (.639) at two seconds. That wait included a supervised adjustment. Its weight was .600 at the eight-second read. This is an association, with no evidence that the wait caused the longer run.
- **85405, flexible.** Recall favored the immediately preceding release with weight .786 at the first readout. It went from one hit ahead of pooling to one behind. Its six active hits all fell below 140 mm. Reset produced seven active hits with six in band.
- **85414, rigid.** Recall trailed pooling five to six, then reached 12 while pooling stayed at six. Reset reached eight. All 12 recall rises were between 114 and 138 mm. Recall lost one active hit against pooling on 85413 despite both having active hits through four.
- **Restoration.** On 85408 recall placed .979 of the weight on 85401 at two seconds. Recall, pooling and reset each reached 11 consecutive hits there. Recall's only additional active hit over reset on the restored visits was the second on 85407.

## Sensitivity to outliers

Each cell gives recall minus the named learner in active hits / in-band hits / runs reaching eight. Remove each metric's most favorable paired release and its most favorable two-release visit separately. The last column removes the common panel maximum, 85404. All differences use matched releases.

| Comparator | All | Drop best release | Drop best visit | Drop 85404 |
|---|---:|---:|---:|---:|
| Play | +8 / +3 / 0 | +4 / +1 / 0 | +2 / +1 / 0 | +6 / +3 / 0 |
| Reset | +5 / −3 / 0 | +1 / −5 / 0 | −1 / −5 / 0 | +5 / −2 / 0 |
| Pool | +15 / +6 / +2 | +4 / −3 / +1 | +5 / +1 / +1 | +4 / −3 / +1 |
| Rotated | +7 / +1 / +1 | 0 / −2 / 0 | −2 / −2 / 0 | +10 / +5 / +1 |
| Fixed | +22 / +16 / +2 | +8 / +5 / +1 | +4 / +5 / +1 | +8 / +5 / +1 |

Dropping each arm's own longest release leaves 41, 42, 37, 47, 37 and 31 active hits in the first table's order. Best remaining streaks are 11, 11, 7, 12, 10 and 7. This removes 85408 for pool and fixed and 85404 for the others. Recall's five-hit net advantage over reset comes from gains on 85407, 85413 and 85414 offset by losses on 85405 and 85411. Removing 85413–14 gives the negative result above. Keep [CL854's matched expiry screen](../cl854_response_recall/README.md) and its four common holds. Comparing final movement after unequal durations would confound play length with motion quality.

## How the continuations preserve the earlier experiment

Every attempt begins at the original mechanical reset and uses the original 30 preparation reads. Only the camera estimates and permitted pitch statistics from the **two-second** experiment can affect the next start. Reconstruct each role's own prior references and quantized observations, including misses and waits, in its own stream. Compute statistics before handing the record to the continuation. The next offer after 85404, for example, uses its two-second fit, even though the extended flight continued past five seconds. No outcome label enters the fit.

Both workers use [exact exposure reuse](../cl853_exposure_cache/README.md) within a seed. Generation compares all earlier observations, detections, measured motions and commands exactly. The scorer checks hashes, replays the camera inference in stream order, verifies all 108 issued histories and mechanical outcomes, and independently solves the adaptive models from the public histories. In [results](results.json), `histories` contains the digest of available prior statistics before each start, including for arms that ignore them. `extensions` records cutoff checks and the controller weights at two seconds and the final replay read. `groups` lists individual results, and `effects` stores paired changes relative to each comparator.

From the repository root use the [CL854 environment](../cl854_response_recall/README.md). The first Python command regenerates the 30 tails. The score command also works from the committed files. No 30-second runs were needed. Generation used 165.90 Python and 14.99 child CPU seconds. Verification used 48.84 Python and 17.32 child CPU seconds. Total 247.05 CPU seconds excluding tests. These are continuations of a small simulated roster. They do not measure how a learner trained on longer flights would perform, table retention or physical transfer.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.continual.recall_ends 8
python -m scripts.continual.recall_ends_score
python -m pytest -q tests/test_recall_ends.py tests/test_response_recall.py
```
