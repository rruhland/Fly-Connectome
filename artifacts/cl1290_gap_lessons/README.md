# CL1290 · Restore calibration feedback after a camera gap

[Protocol](PROTOCOL.md) · [Generation](../../scripts/continual/gap_lessons.py) · [Verification](../../scripts/continual/gap_lessons_score.py) · [Tests](../../tests/test_track_loss.py) · [Results](results.json)

**A missing face measurement can change learning even when every joint command on that drop stays identical.** In [CL1288](../cl1288_track_loss/README.md), dropping the face marks changed the calibration correction on 125322 from +.92° to −1.08°. The next drop then started at a different pitch.

On matched CL1272 histories, use only a copy of the completed drop to reconstruct the calibration lesson. The [CL1284](../cl1284_face_gap/README.md) model predicts missing coordinates from joint history at frame delivery. Never train it on its own output. The measured ball, release and expiry stay untouched. Of 28 originally available labels, masking cost two. All three filling methods recovered both with no new labels on the other four offers. On the 26 common labels, mean absolute deviation from the clean correction was .478° omitting missing data, .072° holding the previous center, .054° using frozen predictions and .055° adapting.

Rerun actual continuous play with the CL1288 paddle gaps, four simulated histories of eight releases and a held control per history. The only intervention is what to learn after each drop. All arms keep the standard joint updates. [CL1288](../cl1288_track_loss/README.md) scoring applies. Each row had 26 powered seconds, four triples, a median of two, three early stops and one missed start.

| Missing center treatment | Pairs | Hits | Later hits | Sustained warnings |
|---|---:|---:|---:|---:|
| Leave blank | 18 | 52 | 45 | 1 |
| Repeat center | 20 | 54 | 47 | 1 |
| Frozen prediction | 20 | 55 | 48 | 0 |
| Continual prediction | 20 | 55 | 48 | 0 |
| Clean CL1272 comparison | 20 | 55 | 48 | 0 |

Both predictors regained pairs on 125323 and 125330 with none lost, and removed the warning on 125307. Matched rapid turns fell from 3.71 to 3.27/s versus leaving blanks. Hit changes by room were −1, 0, +3, +1. The leading two approaches issued identical active trace commands on all 32 releases and differed from clean play on three. This supports protecting feedback. The adaptive map did not establish an incremental benefit in play. Retain frozen as the simpler comparison. Four rooms with predetermined losses cannot establish general recovery or hardware readiness.

Run `python -m scripts.continual.native_batch gap_lessons 0 1 2 3` then `python -m scripts.continual.gap_lessons_score`. Reported Python CPU 589.52 s generation, 146.75 s core verification. The extra driver timing in the results partially overlaps verification.
