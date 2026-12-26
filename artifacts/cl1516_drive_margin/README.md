# CL1516 · Can the arm add drive without tipping the blade?

[Protocol](PROTOCOL.md) · [Joint correction and public readouts](../../scripts/continual/drive_margin.py) · [Active trials](../../scripts/continual/drive_margin_trials.py) · [Analysis](../../scripts/continual/drive_margin_score.py) · [Tests](../../tests/test_drive_margin.py) · [Measurements](results.json)

**Reject the correction.** The intended +.15 m/s increase in drive produced no case with +.05 m/s of forward exit speed at both fine resolutions. The forward component fell on 23 of 24 pairs, with loft increasing on all 24. All 12 of the large speed changes went in the same direction. The better public readout tied simply predicting a decrease.

## Active results

Each cell gives the original / corrected legal award. First openings only. The velocity and angle columns show corrected minus original at nominal height from the separate 16× integration, with velocities in m/s and angles in degrees.

| Weaker launch | −1 mm | Nominal | +1 mm | Δ drive | Δ loft | Δ forward | Δ upward |
|---|---|---|---|---:|---:|---:|---:|
| 11812 | 0/0 | 0/0 | 0/0 | −.082 | +1.67 | −.135 | +.121 |
| 3456 | 0/0 | 1/0 | 1/0 | −.020 | +.21 | −.058 | −.005 |
| 13880 | 0/0 | 0/0 | 0/0 | +.008 | +.55 | −.046 | +.055 |
| 8806 | 0/0 | 1/0 | 0/0 | +.005 | +.35 | +.004 | +.058 |
| 15518 | 1/0 | 1/1 | 1/1 | −.117 | +1.43 | −.144 | +.121 |
| 15766 | 0/0 | 0/1 | 1/1 | −.021 | +.16 | −.065 | −.015 |

The weaker openings fell from 3 to 2 nominal and 7 to 4 over all heights. No stable rescue. Both arms retained all six stock openings at nominal height, though stock forward speed fell by a median .227 m/s at 16×. At both fine resolutions, two nominal weaker launches improved drive and three kept loft within .5°. Zero of six met all three conditions, below the required four. All 48 contacts passed exact 1× replay, with isolated projections matching all 48 active awards. At both fine resolutions each arm projected 12 far-table arrivals with identical winners. Fine projections matched 41 of 48 active awards. In particular the only active rescue on 15766 disappeared. Its native first overlap increased by 7.63 mm and forward speed by .348 m/s.

The first command difference occurred 15–22 intervals after the cue. No proposed rate exceeded .8. All 12 nominal baseline histories reproduced the archived commands, encoder positions and awards through the decision, as did all nine CL1511 first-opening motion hashes. These openings retained the normal optical revision logic. There was one motor retrieval per shot, so no second retrieval corrected this intervention.

Across the same duration within each pair of nominal weaker shots, mean issued turns rose 1.50 → 2.33, measured turns fell 16.67 → 15.50 and measured travel fell 3.72 → 3.66 rad. Measured jerk relative to speed fell 1423 → 1406. At stock, measured turns increased 16.17 → 19.17 and jerk relative to speed rose 1237 → 1254. The signed drive at the actual moving contact point changed in the intended direction on just six of 24 pairs at both fine resolutions. Preserving a modeled posture is insufficient evidence of delivered drive or angular control.

## The single intervention

At each CL1507 opening, restore the same earlier public history to the player carrying the last optical response. Preserve its practiced blend, optical revision and recovery. Starting from the retrieved intercept pose, use the earlier [rotary body model](../../scripts/experimental/tt1065_rotary_transfer.py) and the incoming position forecast. Project the gradient of signed speed at the intended contact point onto joint changes that leave the face normal unchanged to first order. In that direction request another .15 m/s.

Shape the change with [CL1501's response filter](../cl1501_velocity_window/README.md) learned from 8,208 public reference and encoder changes on disjoint CL651 launches. Approximate a smooth pulse in measured speed using one linear solve per axis. The filter constrains predicted position change to zero at the retrieved time and total change in reference to zero over the pulse. These equalities are in the linear model before clipping and possible interruption by recovery. Scale the correction to at most .15 of normalized rate per command and retain the existing ±.8 limit. No simulator information, search or new online fit enters the correction.

Regenerate all observations following each cue. The standard arm reproduces the CL1507 experience at nominal height. For weaker openings repeat with ±1 mm of vertical shift immediately after obtaining the first command. Each individual trial stops on an award or fault. Earlier history is reinstated for the next trial, so this tests a motor intervention on shared prefixes. The arrivals are familiar. There is no new streak or learning result.

Use [CL1512](../cl1512_impact_resolution/README.md) to integrate a separate 33⅓ ms window beginning two native steps before the earlier sampled contact pose. Keep each branch's applied targets, torque caps and external inputs fixed over each original interval. Reproduce the native integration state and separation velocity at 1×. Subdivide each interval 8 and 16 ways for the sensitivity test. The velocity contrasts use the same physical endpoint. Far-table projections use an isolated ball flight after the window. Only the original active evaluator awards a legal return.

## Public signals

Use CL319's camera and encoder contact detection after the strike. For the packet signal, back-project up to five departing velocity estimates to 10 ms after estimated arrival and take the median forward component. The other signal uses the approaching packet and measured blade motion. It approximates exit velocity as .9 v + n (1.7 u − 1.6 n·v), with incoming velocity v, normal n and signed speed u. Both use the same detection, which requires at least two departing packets. Neither signal sees contact depth or simulation timestamps.

Compare the signs of the paired changes with the common-time evaluator changes. The primary signal test counts cases with the same sign and at least .05 m/s of forward change at both fine resolutions. Missing readings count against the signal. Cases repeated at different heights share a launch.

All 24 pairs yielded both readings. On **12 large changes across eight launches**, the moving-face approximation agreed 12 times versus eight from departing packets. At nominal height alone this was seven versus four on seven large changes. The approximation passed the numerical screen but every large change was negative. A constant prediction of slower forward exit matched it. Across the other 12 pairs, signs agreed on ten and six respectively, while a constant decrease agreed on eleven. No evidence here for learning when to change direction. Before fitting a controller, seek a public motion predictor that can distinguish beneficial and harmful effects in held-out active trials, including both signs of the same local action.

## Reproduction

Use the CL1512 environment and a single CPU. Scoring and tests read the saved panel. Regeneration writes exclusively in a disposable checkout with no CL1516 results file.

```sh
python -m scripts.continual.drive_margin_score
python -m pytest -q tests/test_drive_margin.py tests/test_impact_resolution.py
python -m scripts.continual.drive_margin_trials --pilot
python -m scripts.continual.drive_margin_trials
```

The completed panel recorded 189.59 CPU seconds including child processes through measurement. Through process exit the panel took 191.29 and the rehearsal 17.37 CPU seconds, a total of 208.66 for simulation commands. Combined tests took 1.54 CPU seconds. No hardware or benchmark changes.
