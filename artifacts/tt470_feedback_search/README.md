# TT470 · Learn a continuous direct feedback residual across full points

TT421 perturbed five constant offsets late in an approach. It changed few openings and did not move the held median. TT452 tested model-generated short corrections. TT465 learned when a finite movement might help, but its two held interventions did not pay. TT470 replaces fixed offsets, discrete action choice and stored motor examples with one continuously evaluated matrix acting on every visible incoming ball.

At each clock the frozen TT458 direct actor issues its ordinary prediction. The residual reads four terms for each of five motor axes. They encode the currently intended joint rate, measured joint-rate and actuator tracking lag, early lateral stereo flow and later vertical stereo flow. A smoothly tapered, current-camera envelope allows changes before the bounce and continues through the visible approach. The learned 5×4 coefficients map these terms directly to signed rates with a correction envelope of 0.29 on the ordinary normalized drive. The gripper, rate and position limits, same physical far opponent, clamp and cameras are unchanged. There is no stored trajectory, shot ID, intercept solver, CAD state, native ball state, replay or per-shot selector in deployment.

## Preassigned physical training

- Two waves use five orthogonal perturbation directions with both signs, four same-seed independent native launches per direction, and 16 *distinct* training launches. Groups are balanced by width and independently requested lateral sign. Every branch plays through the natural point, including opponent non-deliveries and losses.
- Whole-point official returns determine the search signal, capped at five so a single unusually long point does not set the direction. There is a small explicit first-pay weight and a tie-break up to 0.07 when the final missed ball has reliable current stereo samples. The latter is an achieved camera-to-blade separation derived from a pre-existing encoder-to-camera calibration, used only during scoring. The actor never sees that map or a target blade position. Positive landing always earns full official credit even when the far side fails to answer.
- Eight disjoint development games independently judge each whole-matrix update and select one frozen nonzero endpoint. Both roles then play all 16 unrelated held games. Six previously paid TT458 shots are checked for retrospective retention separately. No held score supplies a parameter update. Expected cost is 80 signed whole games, 24 development games, 32 held games and six retention games before a separate exact-command verification.

The antithetic update is inspired by simple random search for continuous control. Unlike that baseline this learning problem preserves an existing policy and perturbs a structured feedback residual under a single fixed arm. [Mania, Guy and Recht](https://arxiv.org/abs/1803.07055)

## Physical result

| Full-point panel | Legal returns / deliveries | Median | Zero-return points | At least 5 |
| --- | --- | --- | --- | --- |
| Separate development, incumbent | 27/34 | 1.5 | 3 | 1 |
| Separate development, first update | 10/17 | 1 | 3 | 0 |
| Separate development, second update chosen for assessment | 17/24 | 1 | 3 | 1 |
| 16 fresh held starts, incumbent | 29/41 | 1 | 7 | 2 |
| 16 fresh held starts, learned | 25/37 | 1 | 7 | 1 |

Neither update cleared the preassigned development guard, so wave two started again from the incumbent. Its nonzero fit was the better of the two and was frozen before held play. The 16 held points include one non-delivery on each arm. Both paid 9/15 actual openings. All first physical incoming fingerprints matched. The shared feedback changed 13 of 16 event tapes, turning one exact same-ball miss into a legal winning shot (12349, 0→1) and losing another exact previously paid opening (8798, 4→0). The 12349 pair independently reproduced all incumbent and learned native events and placements under issued commands only. Both physically touched nearly the same point on the ball's path. The ordinary stroke fell on its own half, whereas the learned one legally landed and won before another powered answer. Other held score changes occurred after the trajectories diverged.

All six archived paid retention openings remained legal. Their full-point total rose 21→28 across a mix of four gains and two regressions, including an actual 4→10. This selected older group does not override the fresh decline or the unchanged median. One development point similarly rose 1→8, while another declined 17→4 once the legal opening changed the following trajectory. **Do not promote the residual.** This continuous shared rule can make real useful movements, but it did not make fresh points more reliable.

The study spent 142 simulated full points and 40,922 ordinary action clocks, about 671 CPU seconds of measured game execution (before packaging and the independent replay). [Complete outcomes](results.json) · [Independent native reissue](native-reissue.json)

## Reproduction

Use the project Python, EGL and one CPU. `protocol.json` fixes the real launches, independent seeds, score objective, paired directions, carry checkpoint and public observation calibration.

```sh
python -m scripts.experimental.tt470_feedback_search all --core 2
python -m scripts.experimental.tt470_feedback_report reissue --core 2
```
