# Where practice falls short on fast, deep replies

The widest earlier archive contains **eight distinct legal examples** of a fast, deep arrival projected below 1 m from the public camera at +6. The verified TT1158 repairs and successful TT1211 strokes from independent launches bring that to **17**. The held panels returned **2 of 9** such deliveries in TT1189 and **0 of 4** in TT1251.

| Source | Fast and deep, legal / seen | Fast, deep and projected low, legal / seen | Distinct legal fast, deep and projected low launches |
|---|---:|---:|---:|
| TT1155 wide archive | 24 / 46 | 8 / 20 | 8 |
| TT1158 recorded repairs | 7 / 7 | 5 / 5 | 5 |
| TT1211 selected wins on launches outside TT1155 | 5 / 5 | 4 / 4 | 4 |
| TT1189 ongoing replies | 2 / 11 | 2 / 9 | 2 |
| TT1251 ongoing replies | 2 / 6 | 0 / 4 | 0 |

Fast and deep means longitudinal speed at the near bounce of at least 4 m/s and bounce depth of at least 0.75 m. Projected low means the TT1132 estimate from +6 camera data puts the ball below 1 m at (y=-1.53) m. Using actual contact below 1 m gives 10 distinct TT1155 wins plus seven from repairs and independent TT1211 examples. TT1155 has 696 recorded approaches on 126 launches that supplied at least one approach. Four other launches supplied none. Its named low schedule contributed two wins on two distinct fast, deep and projected-low launches. TT1211's original speed selection alone yielded 111 wins on 45 launches, of which seven met the joint fast, deep and projected-low criterion. Its other three such wins recur on TT1155 launches and were excluded from the expanded bank.

## Missing experience by side

| Fast and deep misses | Misses | Any earlier optical neighbor | Earlier legal neighbor after repairs | Also close in body readings |
|---|---:|---:|---:|---:|
| Projected left of −0.20 m | 6 | 0 | 0 | 0 |
| Projected between −0.20 and +0.20 m | 1 | 0 | 0 | 0 |
| Projected right of +0.20 m | 6 | 6 | 6 | 1 |

The neighbor test uses the established TT1132 features and practice radius of 1.252, holding out both launch ID and launch fingerprint. Body distance compares the five joints, one-tick changes and reference error at +6. Its threshold is the 90th percentile of the closest body match among optical neighbors on distinct successful practice launches, calibrated on 531 available archive examples. The threshold is a descriptive measure of posture similarity. At 0.75, 1 and 1.25 times the optical radius, the earlier bank including repairs supplies a legal neighbor for 3, 4 and 5 of 9 TT1189 misses, and 0, 2 and 2 of 4 TT1251 misses.

The original paddle contacted all 13 fast, deep misses. Median outgoing longitudinal speed was 0.97 m/s on TT1189 misses and 2.15 m/s on its two wins, and 0.56 m/s on TT1251 misses and 3.24 m/s on its two wins. All four fast, deep TT1251 misses contacted the ball less than 150 ms after the bounce. One ended in fixture contact after the racket strike. The public onset speed and projected-depth cue at 4.4 m/s and 0.65 m identified all 11 measured TT1189 arrivals and all six TT1251 arrivals, with two additional TT1251 activations. The cue can identify relevant practice deliveries early. Returns on the left lack nearby observed flights, while the nearby practice on the right rarely reached a comparable arm state.

## Transfer check

TT1245's onset teacher repaired four of the nine fast, deep TT1189 misses. Across the archived onset-timing, face correction and teacher variants, six of the nine had a legal response somewhere. This uses each archived intervention's result on the same historical arrival. TT1246's cross-launch joint correction changed no awards.

TT1276 tried to transfer the recorded TT1245 teacher drives from +6, using the same arm state and incoming ball as each TT1251 original and recomputing encoder feedback. The donor bank contains 13 verified legal strokes from ten TT1189 launches. For every TT1251 response with public onset speed greater than 4.25 m/s, it takes either the nearest independent donor by optics or the nearest by a joint optical and body distance. Both rankings returned **2/12**, compared with **5/12** for the original, with zero saves and three lost wins. Both returned **0/6** on the fast, deep subset, compared with **2/6** originally. The two rankings changed the donor on three arrivals. Three targets had a donor within the optical radius, and no chosen donor was within both thresholds. All 12 original awards reproduced. This test holds the first six controls fixed and replays the rest of a historical drive with encoder feedback. It tests isolated arrivals in TT1105 and omits the teacher's earlier preparation and later camera feedback. TT1251 shares opening assignments with TT1189, and both source launch identifiers are excluded for each transfer.

[Coverage and individual receipts](summary.json) · [Transfer results](../tt1276_teacher_drive/summary.json) · [Coverage code](../../scripts/experimental/tt1275_fast_practice.py) · [Transfer code](../../scripts/experimental/tt1276_teacher_drive.py) · [Tests](../../tests/test_tt1275_fast_practice.py)

From the project root, run `.venv/bin/python -m scripts.experimental.tt1275_fast_practice`, then `.venv/bin/python -m scripts.experimental.tt1276_teacher_drive --core 2` with `PYTHONPATH=.:src`, `MUJOCO_GL=egl`, and one BLAS, OpenMP and LP thread, using the verified TT1280 fixture.
