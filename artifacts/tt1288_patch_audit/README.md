# TT1288 · Where the low shots went

All three forecast low crossings happened before the arm struck the ball.
The arm hit each one later, above 0.95 m. The [TT1287 census](../tt1287_court_audit/summary.json)
reports one low opportunity because its TT1015 fallback checks TT261 and
TT256 only when both a touch and a TT273 witness are absent. The two
additional low crossings were visible only in TT261. Neither was hidden
by TT273. A later touch ended the search.

| Launch / leg | Independent source | Crossing x, y, z (m) | Until touch | Touch z (m) | Legal return |
|---|---|---|---:|---:|---|
| 5717 / 2 | TT273 and TT261 | 0.239, −1.139, 0.933 | 95 ms | 1.033 | Yes |
| 5717 / 5 | TT261 | −0.184, −1.246, 0.918 | 94 ms | 0.964 | No |
| 4360 / 1 | TT261 | 0.133, −1.049, 0.942 | 134 ms | 0.960 | No |

Four of 11 low requests followed arm shots that failed before a legal
far bounce. Of the seven earned deliveries, three had a low preview.
All three crossed the same timed blade patch as forecast, with less
than 0.044 mm position error at the predicted time. The four other
requests had ordinary reachable previews and no measured low patch.
The arm touched all seven above 0.95 m and returned two legally.

## All 34 earned deliveries

The [audit](../../scripts/experimental/tt1288_patch_audit.py) reconstructed
each uninterrupted flight from the recorded table departure to the
last step before arm contact or termination. The maximum position residual
against the recorded pre-impact state was below 1.4 × 10⁻¹⁵ m. Every
independent TT256, TT261 and TT273 pose was eligible under its original
timing and geometry rules. Counts below use one entry per ball in each
sector. The union includes a timed patch, a contact in that sector, or both.

| Sector | TT1287 | Timed patch | Contact | Union | Legal contacts in sector |
|---|---:|---:|---:|---:|---:|
| Low z < 0.95 | 1 | 3 | 0 | 3 | 0 |
| Forward y ≥ −1.20 | 3 | 4 | 0 | 4 | 0 |
| Deep y < −1.60 | 1 | 0 | 1 | 1 | 1 |
| High z ≥ 1.25 | 4 | 4 | 3 | 4 | 2 |
| Left x ≤ −0.40 | 2 | 2 | 2 | 2 | 2 |
| Right x ≥ 0.40 | 5 | 5 | 5 | 5 | 5 |

Fourteen of 17 extreme previews crossed the same timed patch. The three
deep forecasts were intercepted 16–25 ms earlier. The sole actual deep
contact came on launch 6801 leg 3, a high request. Separately, regular
launch 8862 leg 1 was 32.6 mm from its forecast position at the predicted
time, after a 7.17 mm bounce discrepancy. It crossed other supported
positions and was returned legally.

**Recommendation** — Keep TT1287 for comparisons on its original definition.
For future supply measures, scan all three atlases before the first hit
regardless of a subsequent touch. Report contacts separately. A timed
patch documents a previously attained pose and leaves recovery from the
current swing untested. The next question for low returns is whether the
arm can meet those earlier crossings. These observations give no reason
to alter the flight physics.

Run `python -m scripts.experimental.tt1288_patch_audit` from the repository
root. This reads archived events only and runs no new games.

[Summary](summary.json) · [Per-shot evidence and source hashes](witnesses.json.gz)
