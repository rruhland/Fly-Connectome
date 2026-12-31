# CL1959 · Measured recovery on a slow arm

**Twenty pairs survived all timing and shoulder-wave checks on 512 simulated Desk drops, up from ten. No triple survived all checks.** At nominal timing, the full learned choice made 46 pairs, four triples and one four vs 41 pairs and zero longer runs. It lost two openings in aggregate. A choice using only the current reading matched all four longer runs and kept three more openings. The [primary gate](PROTOCOL.md) failed. Keep the acquired movements available for research. There is no case here for replacing a player or operating hardware.

[Comparison lock](COMPARE.md) · [All offers](results.json.gz) · [Paired cameras](camera.json.gz) · [Timing sensitivity](stability.json.gz) · [First changed commands](heights.json)

## What changes the motion

Use the [CL1956](../cl1956_field_rates/README.md) Desk motor from a stationary hold and fit three corrections by population search. Each predicts pitch rates directly from delayed optical gap and secant, measured pitch positions and changes, and actual reference positions and increments. A nine-read history summarizes three windows of movement and optics. One correction scales with recent positive optical speed. A second uses the height of a visible rise and short projection from rising speed. A third uses this evidence two reads later and lets it fade faster. The projection assumes a nominal read interval and ignores blade acceleration. It is an approximate feature. The training score rewards lift, observed energy and margin with motion penalties. These are previously practiced motors.

At the **first differing proposal** learn to predict how much a correction will help. Training alone tests all four consequences on the same 16,384 drops. The available observations through that decision are identical. In 16,380 cases proposals differed. Fit 64 regression trees using only the public data through that read. At evaluation each drop starts fresh. The predictor sees current evidence, initial gap and speed, and the six preceding public readings, once. It selects feedback for the remainder. Independent reissues reproduced every selected command and contact exactly. No future outcomes, simulated contacts, labels, trajectory search or backpropagation in action. No online parameter updates, probing, Real-Bouncing checkpoint compatibility, cross-skill or physical success claims. The current-only ablation limits information in the **choice**. Its acquired motors still have sensory histories.

[Public rate models](../../scripts/continual/soft_contact.py) · [Public choice](../../scripts/continual/soft_contact_choice.py) · [Motor practice](../../scripts/continual/soft_contact_train.py) · [Credit fit](../../scripts/continual/soft_contact_choice_fit.py) · [Scoring](../../scripts/continual/soft_contact_score.py)

## Direct comparison

Count consecutive powered contacts after the initial collision, upward blade speed above 50 mm/s and measured peak at least 45 mm above separation through the final active read. The 50 mm check uses the same movements. Each cell gives drops reaching **one / two / three / four**. Every delayed-side offer activated. No powered initial impacts and no runs of eight on these three panels.

| Motor | Prior Desk 192 | New Desk 512 | New Desk 50 mm | Changed 256 |
|---|---|---|---|---|
| CL1956 Desk | 121 / 7 / 0 / 0 | 349 / 41 / 0 / 0 | 273 / 29 / 0 / 0 | 151 / 4 / 0 / 0 |
| Recent ascent | 124 / 8 / 0 / 0 | 346 / 42 / 0 / 0 | 273 / 29 / 0 / 0 | 149 / 7 / 0 / 0 |
| High rise | 112 / 19 / 0 / 0 | 324 / 54 / 3 / 0 | 235 / 38 / 1 / 0 | 148 / 8 / 0 / 0 |
| Delayed high rise | 118 / 13 / 1 / 0 | 341 / 45 / 3 / 1 | 265 / 31 / 3 / 1 | 151 / 5 / 0 / 0 |
| Full choice | 120 / 14 / 1 / 0 | 347 / 46 / 4 / 1 | 272 / 33 / 3 / 1 | 152 / 8 / 0 / 0 |
| Current-only choice | 121 / 14 / 1 / 0 | 350 / 46 / 4 / 1 | 271 / 33 / 3 / 1 | 152 / 8 / 0 / 0 |
| Shuffled outcomes | 123 / 8 / 0 / 0 | 346 / 42 / 0 / 0 | 272 / 29 / 0 / 0 | 150 / 7 / 0 / 0 |
| High rise, remove history | 125 / 3 / 0 / 0 | 354 / 14 / 0 / 0 | 293 / 8 / 0 / 0 | 154 / 0 / 0 / 0 |
| High rise, retrain without history | 116 / 16 / 0 / 0 | 330 / 49 / 3 / 0 | 242 / 35 / 2 / 0 | 146 / 5 / 0 / 0 |

Full choice gave 398 vs 390 total powers, median one each. Against Desk, it gained three openings and displaced five, gained eight pairs and displaced three. On prior Desk the same figures are +1/−2 openings and +8/−1 pairs. The high-rise motor alone gained 15 pairs but lost two pairs and 25 openings on new Desk. Its matched refit without history recovered three triples. No clear advantage from the extra history. On changed slower smoothed responses with more camera failures and no assumed shoulder wave, full gained one opening and four pairs without displacing any. No triple there.

**Sensitivity.** In a [post-comparison check](STABILITY.md), moving the delayed camera by −10, −5, 0, +5, +10 ms gave full 44, 48, 46, 51, 55 pairs vs Desk 33, 42, 41, 43, 35. Retain only identities succeeding at all five delays. Openings tied at 297 with seven gained and seven lost. Pairs improved from 13 to 25 with no losses. Requiring a pass with no shoulder wave as well gave full 288 / 20 vs Desk 287 / 10 and current-only 290 / 22. These are reused releases. All four nominal full triples occurred with restitution .646–.650 near the upper bound and the same 27 rad/s first flex mode. At −10 ms none survived.

**Prior skills.** Trials used all five CL1956 groups. On the other three 192-offer panels the full Desk choice reached 18 quick, 32 lively and 40 broad pairs vs 177, 138 and 81 with the respective CL1956 quick, quick and broad motors. This is a severe loss outside practice. The performance of individually selected specialists cannot be added together.

## What a powered rise means

![Simulated camera and motion traces for two selected improvements](heights.svg)

The [height check](../../scripts/continual/soft_contact_height.py) is diagnostic. Among the eight new Desk pair gains, the median change in separation height was −9.1 mm and local blade speed increased by a median 40.6 mm/s. Only four ball peaks were higher in world coordinates. Seven increased peak gap above the moving face center after subtracting 26 mm. On simulated JPEG drop 9, earlier vs full measured rise was 31.6 vs 48.4 mm, absolute peak 85.7 vs 90.0 mm and maximum moving-center gap 19.7 vs 26.9 mm. Drop 265 is the selected longest run. The first changed target at 433 ms kept the elbow at +4 counts instead of −1. A later 41.6 mm rise became 52.4 mm and a fourth reached 54.7 mm. Neither example validates physical clearance.

## Strict paired-camera transfer

The [CL1958](../cl1958_field_session/README.md) strict gate, proposal/receipt handling and expiry were retained in [simulated transfer](../../scripts/continual/soft_contact_camera.py). All registered the held blade. Every rejected activation remains in the denominator. The prior 12 rendered drops are a subset of the prior 48 using a different sensor implementation. All counts give openings / pairs. No triples.

| Simulated camera | Activated / offered | CL1956 Desk | High rise | Full |
|---|---|---|---|---|
| Prior proxy | 39 / 48 | 21 / 0 | 21 / 1 | 21 / 1 |
| Prior shifted proxy | 25 / 48 | 15 / 0 | 14 / 1 | 16 / 1 |
| Prior MJPG | 9 / 12 | 7 / 0 | — | 7 / 1 |
| New proxy | 82 / 96 | 60 / 3 | 58 / 5 | 61 / 3 |
| New shifted proxy | 37 / 96 | 26 / 0 | 24 / 0 | 26 / 0 |

The new proxy full gained two openings and lost one. All three previous pairs remained, none gained. Six shifted activations occurred after initial contact. In the new base proxy, full increased mean measured rapid turns from 1.83 to 2.34/s, worst half-second retained travel from 1.41 to 13.19 counts. The JPEG pair missed 50 mm. Median per-offer p95 decision and simulated receipt time on JPEG was 1.30 ms full, with a single maximum 33.05 ms on a shared CPU. No evidence about real bus deadlines or safe activation near a hand.

## Weak historical arm

Hindsight search with unrestricted knowledge per drop, bounded commands and optically reissued expiry reached 41 openings but just one pair on 48 soft drops vs five openings with Desk. On 48 fitted Desk drops the corresponding result was 38 / 10 vs 29 / 2. [Search](../../scripts/continual/soft_contact_capacity.py) · [Pilots](pilots.json). These are mechanical examples.

Separate training on weak historical responses (195911) gave **133 openings vs 116** for CL1956 broad on 256 new soft drops. Twenty-three gained, six displaced, all eight earlier pairs lost. At 50 mm the result was 95 / 0 vs 79 / 4. On prior soft it gave 91 / 0 vs 83 / 3. The strict proxy transfer gave 36 / 0 vs 29 / 1 with 86 of 96 activated, then 16 / 0 vs 13 / 0 shifted with 40 of 96 activated, three late. This movement often differs before the arm produces a measurable response. No automatic choice between arm families was established.

## Motion cost and limits

Five-axis motion at 30 Hz through all 60 reads. Pan and roll are held. During activation each pitch remains within ±34 counts, ±8 per read and ±4 change. Expiry holds the target without further rate proposals. Travel uses the next 15 intervals from expiry or the end of the trial, including a separate held continuation. The final mean joint reference norm is 58.82 counts full and 58.89 Desk, both close to three saturated pitches. Low residual motion alone does not demonstrate recovery to Ready.

| New panel and motor | Issued / measured RMS speed rad/s | Issued / measured RMS jerk per speed s⁻² | Rapid turns/s issued / measured | Mean / max retained travel, counts |
|---|---|---|---|---|
| Desk prior | .203 / .162 | 650 / 500 | 2.86 / 3.06 | .05 / 3.12 |
| Desk full | .204 / .162 | 674 / 508 | 4.00 / 3.32 | .38 / 8.03 |
| Desk current-only | .204 / .162 | 672 / 508 | 3.92 / 3.33 | .38 / 13.06 |
| Desk high rise | .206 / .161 | 708 / 542 | 5.17 / 3.73 | 1.07 / 13.67 |
| Soft broad | .229 / .172 | 770 / 531 | 6.76 / 5.44 | 4.60 / 20.05 |
| Soft specialist | .239 / .199 | 379 / 285 | 1.52 / 1.53 | .04 / 2.93 |

At measured speed within 10% on matched drops, normalized measured jerk was 508 vs 500 full vs Desk over 510 of 512. Weak vs broad 330 vs 577 on only 46 of 256. On shifted paired cameras the weak specialist had worse worst-case retained travel, 22.57 vs 16.48 counts. Do not infer a safe stop from averages.

## Reproduce

Use the [CL1725 environment](../cl1725_preparation_effect/README.md), CL1956–58 dependencies, NumPy 2.5.4 and scikit-learn 1.10.0. Start with generated NPZ, JSON, gzip and SVG outputs absent in a separate checkout. Preserve protocol files. From the repository root run `bash artifacts/cl1959_soft_contact/reproduce.sh`. Use a different assigned core if CPU 1 is unavailable. Timings and archive metadata can vary. The recorded study used 755.88 CPU seconds including all saved fits, pilots, both searches, the refit, comparisons and height audit, excluding exploratory inspection, builds outside the measured processes and tests.

For offline CL1958 tests use a fresh `soft_contact_score.player("full").infer` as the session's infer callback on each drop. Numerical inference itself imports only [public models](../../scripts/continual/soft_contact_choice.py) and NumPy. Keep receipt handling independent and do not use this research callback to enable motion.

[Inputs](inputs.sha256) · [Replay checks](../../tests/test_soft_contact.py) · [Commands](reproduce.sh) · [Checksums](files.sha256)
