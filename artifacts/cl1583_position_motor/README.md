# CL1583 · A learned joint position is less sensitive to camera timing

[Protocol and references](PROTOCOL.md) · [Motor and fit](../../scripts/continual/position_motor.py) · [Parameters](fit.json) · [Evaluation](../../scripts/continual/position_motor_score.py) · [Results](results.json.gz) · [Clock correction](CLOCK.md) · [Matched replay](../../scripts/continual/position_clock.py) · [Clock results](clock.json) · [Tests](../../tests/test_position_motor.py)

**The position readout gained seven powered hits in practice and one across both development screens.** On all three sets it kept every previous nominal powered run and reduced rapid measured turns. The constant rebound screen tied, neither screen added a pair, and worst settling grew on both. No promotion. [CL1587](../cl1587_position_play/README.md) found three fewer hits in a different active panel.

## What the learner does

At the first published optical revision after a bounce, keep the current approach clock, speed and rebound estimates, the estimated early response of each joint, Ready reference and last issued position. A linear readout uses 16 normalized Gaussian time functions with these features and an axis coordinate. Fit 112 shared coefficients. At each subsequent exchange target the position for the current phase in encoder counts. Round .65 times the gap to the learned position plus .35 times the previous rate. Enforce position and braking constraints, eight-count step limit and permitted acceleration. Earlier commands and other axes use the existing player. The pitch readout uses the locked context and issued commands. It cannot correct a bad forecast using later vision or encoder surprises within that drop.

Initialize by regularized regression against the positions that would reproduce each past rate before clipping. Refine by 45 generations of population sampling, using positive and negative perturbations and the best seven of 36 proposals. Reward powered runs and contact margins over the unperturbed estimate and ±4 ms. Penalize displacement, radial escape and squared changes in requested rate. Include all 56 histories from CL1502, CL1508 and CL1519. The first two share 12 seeds. This is assisted offline practice using simulated scoring. The actor receives only public features.

## Results

Each cell with counts shows powered hits / runs reaching two / reaching three. The constant and combined contact laws reuse the same 24 releases and four setups from [CL1557](../cl1557_flight_exchange/README.md). Twenty-two activated in each. Earlier camera marks, permission, arm estimates, pan and roll remain those of the recorded player.

| Player | Practice | Constant .62 | Speed and radius dependent |
|---|---:|---:|---:|
| Archived rate control | 54 / 8 / 0 | 20 / 0 / 0 | 24 / 6 / 0 |
| Imitated position | 53 / 6 / 1 | 20 / 0 / 0 | 23 / 4 / 0 |
| Trained position | 61 / 13 / 1 | 20 / 0 / 0 | 25 / 6 / 0 |
| Initial response estimate in new head | 54 / 9 / 0 | 20 / 0 / 0 | 23 / 5 / 0 |
| Exchange shoulder and elbow estimates | 55 / 9 / 0 | 20 / 0 / 0 | 23 / 4 / 0 |

The single transferred gain on 155511 moved its second rise from about 44 to 46 mm at 75 mm radius. Imitation and the swapped estimate also got it. The ordinary estimate protected wins that the fixed and swapped estimates lost. This is conditional on the recorded history. First attempts tied across both screens. Practice includes one four by imitation, no trained fours. No eight.

The count of runs with fewer than three recorded contacts went from 11 to 13 on constant and stayed 11 on combined. This proxy cannot distinguish a true edge escape from a short remaining contact window. The proposed edge-failure count remains unresolved.

## Matched clock and motion comparison

Independent review caught an asymmetric perturbation. The training and original evaluation perturbed phase but held the position player's acceleration transition at the nominal time. The rate comparator moved both. [Corrected evaluation](clock.json) perturbs both using the frozen fit. It changed six practice trajectories, one constant and four combined, with no change in nominal results or aggregate worst-case counts. It does not refit the player. Later camera renewals for the original player remain recorded, so the comparison isolates error in the first revision.

| Histories | Sum of per-drop minima over three clocks | Median peak pitch command difference, counts | Maximum | Measured rapid turns | Peak post-stop travel |
|---|---:|---:|---:|---:|---:|
| Practice | 53 → 60 | 4 → 2.5 | 12 → 6 | 56 → 48 | 3.11 → 2.46° |
| Constant | 20 → 20 | 4 → 2 | 14 → 5 | 25 → 22 | 2.06 → 2.49° |
| Combined | 23 → 24 | 4 → 2 | 17 → 6 | 28 → 23 | 2.45 → 2.67° |

Medians of measured speeds on the screens were 17.00 → 16.55 and 16.54 → 16.47°/s. Shift-induced command gaps use available interventions only. Monitoring uses each archived active window with the subsequent reading. Worst travel includes 500 ms after expiration. Results do not establish physical smoothness or adaptation.

Run the modules `position_motor`, `position_motor_score` and `position_clock` in that order with `python -m scripts.continual.MODULE` in a disposable checkout with generated outputs absent. CPU 39.81 and 5.95 seconds plus the follow-up in clock.json.
