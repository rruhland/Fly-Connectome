# CL354 · Starting posture sharply narrows the predicted contact set

[Protocol](PROTOCOL.md) · [Fit](../../scripts/continual/speed_envelope.py) · [Score](../../scripts/continual/speed_envelope_score.py) · [Results](results.json)

Use the same 40 future-camera crossings as [CL353](../cl353_native_access/README.md). Fit any depth in the search band, both blade faces and both landing halves using the earlier optical body model. Test each fitted pose under all four assumptions. For a drive, intersect signed velocity intervals that keep the arm within joint bounds three ticks before and one tick after contact, including the available travel to start that drive. Convert to normal speed at the point of impact using the local fitted joint response. This estimates available speed, with no guarantee that a real motor can deliver it.

| Screen | Opening 65 / 6 | Opening 53 / 6 | Later / 28 | Known stable later / 20 |
|---|---:|---:|---:|---:|
| Static geometry | 6 | 6 | 28 | 20 |
| Room for speed, free start | 6 | 6 | 28 | 20 |
| Actual start, speed without room constraint | 0 | 3 | 23 | 19 |
| Actual start, room for speed | 0 | 3 | 23 | 19 |

No nested screen violations. Ten of twelve best free opening fits used a positive shoulder angle. The actual opening posture starts near −1.745 rad. From that posture all selected fits used a negative shoulder. Median fitted depth moved from −1.501 to −1.690 m. Median transverse error rose from essentially zero to 92 mm, past the 60 mm criterion. Median available normal speed fell from 2.76 to .97 m/s for a median .90 m/s request in the actual-start fit. The screen misses one known later success. It ignores most obstacle and arm collisions, uses approximate travel and can extrapolate outside the learned posture support. A free fit is especially uncertain in the opposite shoulder configuration.

**Stop altered-surface teacher development here.** Geometry from the current starting posture is restrictive even before requiring room for drive. Changing the commanded speed alone cannot address the observed deficit. Keep these openings in future tests. Do not change the native mount, initial posture or opponent to claim an improvement. No new native play or learner gains in this screen.

Successful worker CPU 37.81 seconds. Under CL161 settings use `python -m scripts.continual.native_batch speed_envelope 0 1 2 3` then `python -m scripts.continual.speed_envelope_score`. [Tests](../../tests/test_native_access.py)
