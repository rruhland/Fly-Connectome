# CL1664 · What the first accepted image can tell us

[Protocol](PROTOCOL.md) · [Clock](../../scripts/continual/grant_clock.py) · [Replay](../../scripts/continual/grant_clock_score.py) · [Predictions and hashes](results.json.gz) · [Tests](../../tests/test_grant_clock.py)

**A single accepted mark at activation predicted the first visible low to 10.9 ms mean absolute error across eight public Desk 65 activations. Learning the error of the second low failed the primary test.** In the follow-up, the first estimate helped distinguish when the initial lift reached 1 mm. A plausible range of camera delays left only one of seven classifications unambiguous. Keep this as an offline measurement. No changes to permissions, expiry, movements or devices.

## Which evidence gets lost?

On [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) six of the eight [CL1660](../cl1660_arc_belief/README.md) anchor marks exceeded 1.45 times the held radius. All 12 oversized frames within the first 150 ms across seven activations had a reconstructed point and a cleared history flag. The first mark at activation passed on all eight.

[Rebound8](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_rebound8.py#L39-L63) requires a radius strictly between .65 and 1.45 of held size. Its single-blank exception requires an absent ball together with wrist and approach evidence. A present oversized detection clears the previous mark, approach and phase. Other checks can clear history too. [The caller](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/attempt.py#L357-L388) separately forwards reconstructed points. The [pitch logic](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_stroke8.py#L44-L67) uses the rebound history for phase selection. A cleared phase alone cannot establish that the player stopped. As in [CL1594](../cl1594_size_play/README.md), the newer simulated observation path uses a wider .50–1.85 interval. No cause of enlargement can be identified from these CSVs.

## Predict before the enlarged images

At activation use the last accepted side image in the delivered batch. On Desk require a visible ball and face, a reconstructed point, the size check and the recorded retention flag. Retention describes the batch after ingestion. On simulation apply the size check to paired side marks relative to the first five consecutive held marks. This approximates just one historical check. Missing activation positions get no forecast.

Treat a held radius as 20 mm. Assume 65 ms of descent already elapsed at the image stamp. For gap g in radii, set h to .020 × max(g − 2, 0) metres. Under gravity the fall from rest would last T = √(.065² + 2h/9.81) seconds including that initial descent. Forecast the first low at the image stamp plus T − .065, then add 2 × .55 × T for the second. The apparent gap of 2, initial descent time and [CL1432](../cl1432_opening_phase/README.md) rebound ratio are modeling assumptions. They ignore perspective, spin and paddle movement.

The frozen clock never updates. Carry adds the mean error on earlier completed attempts, separately for each low. Wrong subtracts it. Mean forecasts previous observed times, with 100 and 350 ms as first guesses. Pair estimates the initial speed from the next delivered image batch within 50 ms if usable, otherwise keeping the original estimate. The updated pair uses its own earlier paired errors. [CL795](../cl795_desk_landmarks/README.md) image minima require a gap below 3.8 and higher neighboring valid gaps, including a later confirmation. Only accepted positions supply learning labels. Changing every ignored center left all estimates and final memories unchanged.

## Timing of the return

Mean absolute error in ms against the second unrestricted apparent low. Later means after the first offer in each history. The CL1546 clocks share launches. Each simulated panel has four separate histories and excludes holds. No activation or no second low means no error label.

| Development history | Forecasts / offers | Labels, all / later | Frozen | Carry | Wrong | Mean | Fixed 350 | Pair | Updated pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Desk 65 | 8/8 | 8 / 7 | 46.5 | 57.2 | 35.9 | 96.1 | 77.4 | 45.5 | 54.7 |
| CL1546 even | 16/16 | 13 / 10 | 38.6 | 45.8 | 74.1 | 63.8 | 51.0 | 40.1 | 47.5 |
| CL1546 locked | 16/16 | 12 / 10 | 43.5 | 43.8 | 75.9 | 51.9 | 43.3 | 45.9 | 47.0 |
| CL1570 mixed | 21/24 | 18 / 16 | 95.3 | 52.1 | 173.2 | 48.0 | 44.4 | 97.1 | 52.9 |
| CL1652 switch | 22/24 | 21 / 17 | 84.9 | 37.6 | 171.8 | 39.6 | 30.4 | 86.3 | 38.2 |

On Desk, activation 51 missed by 30.9 ms. Carry improved three subsequent forecasts and worsened four against frozen. Each kept two of seven within one 30 Hz interval. Against mean it gained two and lost none. The biggest carry error was 105 ms late on 55 after longer flights. Desk 52 lacked a retained second low. On the seven retained pairs including 51, carry averaged 50.9 vs 44.7 frozen. Perturbing the current activation by half a radius in either direction kept only one of eight carry forecasts within one interval under both signs. Persistent offsets across the whole stream kept two.

All eight initial forecasts preceded the second image stamp minus 10, 40 or 70 ms by at least four command intervals. Revisions used another image on seven attempts. At 70 ms assumed age the revised estimate left too little time on 55 while predicting enough. On simulated second contacts, subtract 40 ms from image forecasts and compare against the original player's first horizon. Carry vs player errors were 40.5 vs 33.7, 42.7 vs 34.2, 56.6 vs 73.8 and 41.5 vs 62.9 ms respectively. A fixed 350 ms image time gave 41.9 and 25.9 ms error on the last two. Every scored simulation contact preceded expiry. No alternative action was applied.

## The first encounter

[Supplementary protocol](MOTION.md) · [Motion evaluation](../../scripts/continual/grant_clock_motion.py) · [Records](motion.json.gz)

The first image clock missed Desk 51's first low by 5.0 ms and the next seven by 11.8 ms on average. Seven of eight were within a command. On 57 the earliest low was rejected. Filtering changed its label from 52.9 to 85.0 ms and reduced the eight-activation error from 10.9 to 6.9 ms. Both labels are optical.

| Simulation | First contacts | ≥1 interval left | First low MAE, ms | First contact MAE, ms | Original player, ms |
|---|---:|---:|---:|---:|---:|
| Even | 16 | 15 | 13.0 | 11.4 | 13.2 |
| Locked | 16 | 15 | 11.2 | 12.0 | 13.6 |
| Mixed | 21 | 16 | 13.9 | 10.0 | 12.5 |
| Switch | 22 | 17 | 12.4 | 10.5 | 11.8 |

The frozen clock minus 40 ms and the original player's first approach forecast both got all 75 simulated first contacts within one interval. The clock incorrectly predicted at least one interval remained on 157002, 157028 and 165210, vs zero for the player. It missed no actual one-interval leads while the player missed eight. A time estimate alone cannot justify delaying an action.

## Would an earlier lift have arrived?

[Uncertainty check](BANDS.md) · [Bounds](../../scripts/continual/grant_clock_band.py) · [Results](bands.json) · [Plot](../../scripts/continual/grant_clock_plot.py)

![Median historical lift prediction and modeled lift on each later Desk activation](lift.svg)

At activation, sample each earlier Reactive 8 lift trace at the predicted first time and take the median. No current commands or future readings enter the forecast. Grade at the apparent first low on the current trace. Both use an assumed 40 ms camera age. Lift is the public five-joint kinematic estimate from encoders. On 52–58 this gave .83 mm error vs 2.54 using the same traces at a fixed 60 ms. All four lifts reaching 1 mm and three smaller lifts were distinguished, vs one correct classification at the fixed time. Using the ten earlier Reactive 7 traces instead gave .78 mm with one miss on those seven. On 51 that older history estimated 2.41 vs 1.72 mm.

Estimate speed over ±33 ms when both endpoints exist. On six matched attempts the earlier Reactive 8 median found all four >50 mm/s and gave one false positive on 55. At the second low, lift error rose to 9.58 mm, with two false speed positives and one correct positive among seven.

The 1 mm result held under continuous ±.5 radius error at 40 ms. Holding predictions fixed and grading at 10 ms produced two misses. At 70 ms there were two false positives among six supported observations. To bound both uncertainties, interpolate every earlier lift trace across all plausible times. Check endpoints, interpolation knots and every crossing where the median can change slope. With 10–70 ms age only **54** cleared 1 mm throughout. Speed cleared 50 mm/s in the prediction on 52–54, but on 54 the observed range spanned 42–93 mm/s. Out-of-trace windows are missing. These are sensitivity ranges for recorded trajectories, with no allowance for errors in the timestamp of the visible minimum, compliance or changes to the stroke.

**Decision.** Keep the accepted activation gap for comparing initial timing and preserve the observer checks. The later impulse needs independent evidence of the rebound. Before interpreting a millimetre of lift, establish exposure age against motion. All records are previously examined development activations. No measured physical contact times, real hit rates or control benefit follow.

## Reproduction

Use the repository root with the public real-bouncing object at aa3cc1bef6b0. Running without flags checks the complete saved outputs except CPU time. To regenerate in a clean copy, remove generated artifacts there and pass `--record` to the first three modules in order. Each writes its own hashes. Generation used 2.09 CPU seconds for those modules and .09 for the figure. Verification used 1.83 and seven tests used 1.14. Timings exclude inspection and test development.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.continual.grant_clock_score
taskset -c 3 .venv/bin/python -m scripts.continual.grant_clock_motion
taskset -c 3 .venv/bin/python -m scripts.continual.grant_clock_band
taskset -c 3 .venv/bin/python -m scripts.continual.grant_clock_plot
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_grant_clock.py
```
