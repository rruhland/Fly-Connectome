# CL795 · The desk ball moved farther toward the tip between visible lows

[Analysis](../../scripts/continual/desk_landmarks.py) · [Results and inputs](results.json) · [Tests](../../tests/test_desk_landmarks.py)

**Exploratory.** We examined the landmark rule and these histories before writing this audit. Six of the eight [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) activations showed more lateral displacement between the first two visible lows than any of the 72 [CL791](../cl791_ball_replication/README.md) original drops. All eight shifted in the direction of the tip in the side image. The lows were usually closer in time on the desk. The exact count outside the simulated time range depends on how missing observations are handled.

## Observations

For each activation keep table marks consumed at or after the first active read. Use the logged desk gap and horizontal offset in held ball radii. For simulation divide face y minus ball y and ball x minus face x by the median of the first five consecutive held ball radii with a visible face. Start at the first verified read. Positive horizontal change is rightward. Find the first two strict local minima of gap below 3.8 radii using neighboring valid marks. This uses the following image and is only suitable for retrospective scoring. Interval uses the host frame stamps. Read interval uses the control reads that consumed the images. Drift is the second horizontal offset minus the first. Rise is the largest gap between lows minus the first gap.

| Measure | Desk 65, eight activations | CL791 plain, 72 offers |
|---|---:|---:|
| Pairs found | 8 | 72 |
| Rightward | 8 | 27 |
| Signed drift, radii, median [range] | +2.409 [+.888, +3.583] | −.236 [−.960, +1.026] |
| Frame interval between lows, ms | 224 [128, 304] | 320 [256, 384] |
| Read interval between lows, ms | 217 [133, 301] | 300 [233, 367] |
| Gap rise, radii | 2.19 [1.20, 5.05] | 4.52 [2.83, 7.04] |

Only 51 and 52 have paired clip reviews. The first two low stamps match that review at 111 and 303 ms, then 117 and 389 ms. Their drifts were +2.276 and +3.583 radii. Across all eight, the 3.8 rule gave five intervals below the simulated minimum. Limits of 3.0 and 4.5 gave the same results. At 2.5 one desk pair disappeared and five of the other seven exceeded the largest simulated absolute drift.

Requiring both immediate neighbors to be present and within 50 ms kept all eight desk pairs and 67 of the same simulated pairs. Five desk intervals were still shorter and six displacements larger. Allowing later lows to substitute gave 71 simulated pairs. This left six larger displacements but only one shorter interval. For example, in 79159 the chosen pair shifted from 65–337 to 337–497 ms. Comparisons to an extreme are particularly sensitive to such substitutions.

## When a rising mark is missing

In the first 450 ms, the median frame spacing was 32 ms on R8 and both simulated modes. The [slow setting](../../scripts/continual/drift_views.py) changes shutter, image age and gain. [Delivery](../../scripts/continual/separation.py) still produced 438 of 473 intervals within half a millisecond of 32 ms in slow and 436 of 471 in roll. Earlier R7 activations had a 48 ms median. Frame stamp to read medians were 15.3 ms on R8, 27.1 on roll and 23.9 on slow. These delays exclude exposure and transport before the stamp.

For a separate sensitivity check, take consecutive visible ball centers no more than 85 ms apart. Detect the first upward image difference after verification and the first pair of successive upward differences. Score by the consuming read against the **original simulated second collision**. Mask a single table mark, clear the difference history there and recompute. All 72 offers remain in the denominator. A timely detection leaves at least 100 ms, a diagnostic cutoff.

| Table marks | Timely first difference | Timely pair | Timely pair at .70 | Timely pair at .84 |
|---|---:|---:|---:|---:|
| Original | 72/72 | 69/72 | 33/36 | 36/36 |
| Hide mark immediately preceding first rise | 69/72 | 55/72 | 19/36 | 36/36 |
| Hide first rising mark | 55/72 | 32/72 | 4/36 | 28/36 |

The last mask reduced median time left at the first positive difference from 192.5 to 122.5 ms. Five second differences never arrived before the collision. The masks deliberately target an informative frame. Actual R8 retained optical points in both reviewed rises, while oversized marks earlier in the descent cleared its phase history. The mask estimates sensitivity to loss only. It leaves release verification, later detector outputs, movement and impact times fixed. No policy ran again.

## Interpretation and replay

These are selected activations with different cameras, release conditions and openers. R8 lifted on the first approach. CL791 opened passively with [initial lateral speeds](../../scripts/continual/flexible_desk.py) bounded by 55 mm/s per axis and a normal impulse. The two simulated modes share assumed geometry. Projection, changing grip, face motion and observation error can all move an image landmark. The data cannot identify collision times on the desk, true horizontal speeds, restitution or the cause of any mismatch.

A useful test would cross shorter flights and lateral motion in both directions with independently varied camera cadence, missing marks and biased centers. Check visible drift and time left before comparing active hits and failed offers. Keep waiting controls. No hardware, controller change or physical improvement claim.

From the repository root use Python 3.12 and the local Git objects listed in [results](results.json). The script reads only the public optical CSV from the pinned real-bouncing commit and checks all eight CL791 original file hashes against the pinned manifest. Generation took about .39 Python CPU seconds and .56 seconds elapsed.

```sh
python -m scripts.continual.desk_landmarks
python -m pytest -q tests/test_desk_landmarks.py
```
