# CL1768 · Which side of the paddle will the ball reach?

**All eight recorded drifts went right. One ball still ended left.** At that return the first rise left only 33 ms to the next visible low assuming 40 ms image age. Earlier attempts helped predict the amount of variation in simulation, but on Desk adding that correction increased error. Keep the forecast for offline inspection. No movement, settings or eligibility changes.

[Run the local reader](START.md) · [Download kit with two examples](desk-sideways.zip) · [Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/desk_sideways.py) · [Evaluation](../../scripts/continual/desk_sideways_score.py) · [Results](results.json.gz) · [Tests](../../tests/test_desk_sideways.py) · [Hashes](files.sha256)

## What changed during the drop

In the [public Desk 65 extract](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65), x is the ball's horizontal position relative to the moving face, in held ball radii. A local low requires the vertical gap to be below 3.8 radii and both adjacent available gaps. As in [CL1695](../cl1695_drift_evidence/README.md), require a face, point, recorded batch retention and radius ratio strictly between .65 and 1.45. This approximates usable marks. It cannot reconstruct the player's complete observation state.

Each forecast targets x at the second visible low. Positive means image right. The first three numeric columns give the learned forecast at activation, the first subsequent read with usable marks by 50 ms, then the first rise. Frozen uses only this drop's observations at the same rise. The next column gives the learned forecast one more mark later. The last column gives milliseconds left at rise, next mark and first visible decline. Use the target's stamp less 40 ms assumed image age and the actual receipt, including any batch delay.

| Drop | Start | Follow-up | Rise | Frozen rise | Next | Observed | ms left |
|---|---:|---:|---:|---:|---:|---:|---:|
| 51 | −.02 | −.42 | 1.16 | 1.16 | 1.24 | 2.26 | 96 / 63 / 30 |
| 52 | 2.88 | 2.21 | 3.24 | 2.15 | 3.40 | 4.03* | 182 / 116 / 49 |
| 53 | 2.23 | .94 | 2.93 | 1.83 | 2.24 | 2.31 | 181 / 149 / 81 |
| 54 | 2.63 | 3.80 | 4.43 | 3.74 | 4.99 | 2.81 | 213 / 180 / 79 |
| 55 | 1.41 | −.12 | 1.24 | .94 | .59 | −.93 | 33 / .1 / −33 |
| 56 | 1.89 | 1.43 | 1.01 | .97 | .91 | .38 | 88 / 54 / −13 |
| 57 | .98 | — | .94 | 1.17 | .79 | 1.48 | 88 / 55 / 22 |
| 58 | .98 | 1.51 | 1.23 | 1.64 | 1.49 | 1.28 | 118 / 84 / 51 |

Drop 52 lacked a confirmed retained second low. The value marked with an asterisk uses all readable marks for sensitivity only. It never trains the model. On 57 the first retained low came 32 ms later than the all-readable version. These are optical landmarks, with no real contact truth. A negative lead means the event may already have happened.

- **Direction.** The first rise got 6/7 retained sides right, identical to guessing right. On 55 the follow-up did point left with 134 ms left. Its forecast of −.12 had a sensitivity range of ±1.79. The next mark after the rise restored a negative frozen estimate with only .1 ms left. With 10 / 40 / 70 ms age, the first rise left 100 ms on 6 / 3 / 2 of seven retained returns.
- **Variation around the usual return.** At the rise, learned got 2/3 above-mean and 3/3 below-mean cases right. Frozen got 1/3 and 2/3. The learned estimate worsened five of six later absolute errors versus frozen. It improved three and worsened three versus the mean. Including 52 for scoring only gave .915 learned and .918 frozen. This single missing label changes the comparison.

## How earlier offers contribute

Use current x and projected remaining displacement u. At activation u is zero. For the follow-up use the opening secant and [CL1664](../cl1664_grant_clock/README.md) return time. At the rise project the low-to-current secant to 250 ms after the first low. Thereafter use the same secant and fit vertical motion under gravity to every retained mark from the low through this read. Estimate the descending crossing of the first low's gap with 20 mm per radius. Stop on post-low gaps above 85 ms. These simplifications ignore blade acceleration and actual departure time.

Fit a separate centered regression at each event on earlier completed retained pairs in this history. Both slopes start at one with four squared radii of shrinkage each. The prediction is the earlier mean outcome plus the weighted changes of x and u from their respective means. A stage can learn only from a later confirmed return after its own receipt. Frozen always uses x + u. Bias adds mean residual to frozen. Reverse negates the learned shift from the prior mean. Position and motion fit one feature each. Only image data enter these updates.

Mean absolute errors in radii at first rise. First gives number of scored opening offers and cold error shared by frozen and learned. Other columns refer to later offers.

| Target | First n / error | Later n | Mean | Position | Motion | Frozen | Bias | Learned | Reverse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Desk retained | 1 / 1.10 | 6 | .90 | .73 | 1.16 | .76 | .92 | .94 | 1.74 |
| Simulated retained | 37 / .64 | 113 | 1.06 | .77 | .95 | .65 | .59 | .57 | 1.77 |
| Simulated physical | 37 / .62 | 113 | 1.04 | .76 | .94 | .62 | .58 | .56 | 1.76 |
| Latest 40 physical | 18 / .65 | 20 | 1.28 | 1.10 | .94 | .66 | .57 | .54 | 2.21 |

The protocol's requirement of a 10% gain against mean and frozen without losing clear signs failed. The simulated optical error advantage over frozen survived dropping any panel by at least .057 radii. Learned gained seven later physical signs and lost ten. Frozen got **73/73** physical sides beyond one radius, learned 72/73. On remount 174930 the second collision was at −1.07. Frozen predicted −.80. Learned predicted +.414 and bias alone +.413. The fitted slopes were still 1.001 and 1.002. The inherited offset reversed a useful sign.

## How often was there time?

Use the same 160 development recordings as [CL1760](../cl1760_strike_revision/README.md) in 24 histories of six plus 16 individual first drops. Each history starts empty. The latest 40 above are CL1749 and CL1750, reported separately. In simulation substitute size and visibility for real retention. A separate [CL1294 evaluator](../cl1294_sliding_impact/README.md) reports the signed y component of displacement from the face center on the original commands. All stored contact times, radii, vertical positions and rises matched within 1e−7. Of 158 second collisions, 150 had a paired retained optical target. Their signs agreed 149 times including all 73 beyond one physical radius. Mean discrepancy was .095 radii.

Physical time from read to second contact. Count each cue independently. Last column gives learned correct sides with at least 100 ms. The columns are descriptive response benchmarks. No controller or action benefit was tested.

| Cue | Matched | ≥67 ms | ≥100 ms | ≥133 ms | ≥200 ms | Correct at ≥100 ms |
|---|---:|---:|---:|---:|---:|---:|
| Start | 154 | 154 | 154 | 154 | 154 | 103 |
| Follow-up | 139 | 139 | 139 | 139 | 139 | 97 |
| First rise | 150 | 150 | 145 | 123 | 38 | 122 |
| Next mark | 150 | 145 | 121 | 71 | 9 | 104 |
| First decline | 150 | 5 | 0 | 0 | 0 | 0 |

If the learned slopes are a and b and the remaining-to-elapsed time ratio is f, the current and earlier x coefficients are a + bf and −bf. Compute the exact change bound by adding .10 times their absolute sum to the absolute weighted gap sum times tan(8°). This allows independent horizontal errors and common mixing of vertical gap into horizontal measurements. The calculation fixes memory, detection choices, gaps, scale and clocks. It measures sensitivity of a forecast, without bounding its actual error.

Taking the first post-low forecast with a stable sign and at least **predicted** 100 ms left yielded one Desk case, 54. Only five of 160 simulated offers qualified. All five were timely and correct. In hindsight 14 stable estimates at the second mark had 100 ms of true lead. Realizing that advantage requires a reliable time estimate.

## Standalone check on saved files

[Additional protocol](KIT_PROTOCOL.md) · [Reader](../../scripts/continual/desk_sideways_ready.py) · [Format and sensitivity checks](../../scripts/continual/desk_sideways_kit.py) · [Results](kit.json.gz)

In the supplied simulated example the second low is −.88 radius and drift is −.82. The first rise predicts −1.05 with 222 ms apparent lead under the middle age assumption. Its full ±3.97 range overlaps center. The missing example has no confirmed second low, so every lead is unknown.

The kit uses single-drop frozen forecasts. It checks the recorded point when present. Simulated exports omit that field and live retention. Of 156 activated exports, 150 had a visible second low, 85 left and 65 right. All 150 appeared to have 100 ms at first rise, but five were late against the physical collision. At the next mark 21 of 141 apparent opportunities were late. Requiring both optical signs to survive the wider uncertainty range left zero early agreements at first rise and eight of eight at the next mark. Removing all post-activation balls removed every label.

With 100 ms of physical lead, frozen first-rise side was correct on 125/145 original exports. Rotating the same archived coordinates by −8° and +8° reduced this to 86 and 83. This separate rotation test also changes vertical coordinates, preserving detector visibility. It does not simulate a physical remount. Real Ready v3 file accuracy and clock alignment remain unknown. A setup with few left or right examples provides weak evidence about both directions.

## Reproduce

From repository root use the CL1725 environment with one numerical thread, C++17 and the public Git object above. Default commands verify the recorded values and packaged files. Use `--record` only for the initial creation in a copy missing the generated outputs. Preserve the study output when generating the kit.

```sh
.venv/bin/python -m scripts.continual.desk_sideways_score
.venv/bin/python -m scripts.continual.desk_sideways_kit
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_desk_sideways.py
sha256sum -c artifacts/cl1768_desk_sideways/files.sha256
```

Single-thread CPU seconds were 3.95 for scoring and 3.68 for the kit. Verification took 3.98 and 3.54. Seven tests passed. The public Desk extract and logger source supplied the real-world evidence. No private recordings, live devices or qualification seeds were used.
