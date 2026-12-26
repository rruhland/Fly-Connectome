# CL1548 · Predicting a missed stroke from the arm in motion

**The model flagged all three faults after the read-four motor revision and before the optical lesson for future strokes.** At 12 reads before rounded arrival, predict the blade path from two encoder readings, the current reference and the motor plan. Flag a transverse distance over 76 mm at the predicted face crossing. On the same 24 [CL1543](../cl1543_local_drive_play/README.md) second shots, all three faults triggered and none of 21 nominal wins did. One win had no predicted crossing and abstained. This reused development panel motivated the test.

[Protocol](PROTOCOL.md) · [Geometry](../../scripts/continual/blade_error.py) · [Scorer](../../scripts/continual/blade_error_score.py) · [Results](results.json) · [Tests](../../tests/test_blade_error.py)

## Which error mattered?

At the camera crossing interpolate ball minus blade center in the plane of the learned face. Project each term onto the direction of that displacement. The last three columns sum to the observed miss, up to rounding. Positive numbers increase the distance. The reference center is the geometric pose of the commanded joint angles. It need not be an intended strike position.

| Shot | Lead before ordinary cue (reads) | Observed miss (mm) | Camera minus forecast | Forecast minus reference center | Reference minus encoder center |
|---|---:|---:|---:|---:|---:|
| 12507 | 9 | 95.0 | −7.8 | 100.0 | 2.8 |
| 13492 | 21 | 203.0 | 16.6 | 399.8 | −213.5 |
| 7278 | 2 | 168.5 | 21.6 | 134.5 | 12.3 |

**Clock correction for [CL1547](../cl1547_reply_turn/README.md).** One earlier unplayable feed occupied 36 reads on 12507. Request 199 is read 163 within the active point. Subtract 36 from both recovery and cue before looking up observations. The first inward packet was read 154, giving **nine** reads of lead. This replaces the earlier exploratory 45. Every other lead and the zero extra lead on these three misses were reproduced. The reference and six encoder samples around the CL1543 edit matched its nominal archive at absolute tolerance 1e−10.

On 12507 the ball passed left and below the center, making an unsuccessful contact. On 13492 it passed about 200 mm left. At this instant the actual lag narrowed that error. A servo tracking the same references more closely could make it worse. On 7278 the ball was about 139 mm below center. A perfect ball forecast alone would still leave estimated errors of 105, 186 and 147 mm at these comparison times with the same motion. These are geometric decompositions, not isolated causal effects. Packets near contact can already contain impact effects.

## Can the controller see it in time?

Use the [CL1539](../cl1539_local_drive/README.md) response learned on CL632 games 12–23 and the TT1065 rotary map. Project the original public forecast near arrival and compare it with the predicted blade, then with the measured blade using that same ball forecast. Median absolute difference in transverse distance on 23 readable predictions was 1.70 mm, maximum 12.89 mm. On 12507 the predicted and delivered estimates were 104.7 and 104.6 mm. On 13492 they were 160.7 and 171.1, on 7278 153.0 and 152.6. These differ from the first table because they use the forecast ball at each predicted crossing. The later camera measurements arrived after this decision on all three faults.

The archived command comparison assumes the original direct movement was already available. [CL1556](../cl1556_crossing_transfer/README.md) tests this by rebuilding it from a short prefix. [CL1552](../cl1552_crossing_edit/README.md) tests direct changes. No full games or online improvement measured here.

Regenerate only in a disposable checkout as later studies pin this evidence. Analysis CPU 3.05 seconds.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.continual.blade_error_score
taskset -c 3 .venv/bin/python -m pytest -q tests/test_blade_error.py
```
