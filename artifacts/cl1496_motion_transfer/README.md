# CL1496 · Does a common change transfer to another installation?

[Protocol](PROTOCOL.md) · [Readout and evaluation](../../scripts/continual/motion_alternative_transfer.py) · [Results](results.json) · [Failure analysis](FOLLOWUP.md) · [Code](../../scripts/continual/motion_alternative_losses.py) · [Loss records](losses.json) · [Tests](../../tests/test_motion_alternative_transfer.py)

**Reject the learned correction.** It lost 15 powered hits on livelier surfaces and four on the original surfaces with no gains on either online history. The correction also lost ten and four on the previous motor's held-out releases. Most livelier failures still reached the blade. Upward speed fell too low.

## Transfer into the renewed player

Train on the [CL1494](../cl1494_motion_alternative/README.md) assisted common changes. Exclude the entire target installation from both source histories together, including all its repeated launch seeds. Each fit has 46 or 48 examples from three installations. Within the original histories the same launch can appear on two surfaces. Include failures. Keep outcomes, true contact, spin, identity, future duration and apparatus labels out of the readout. Use only first-revision public lateral position and velocity, optical ratio and arrival time, anticipated flight duration, reference error, previous pitch increment and travel at the joints. Predict a common additive pitch change with a ridge fit over Gaussian functions of elapsed flight phase. A pooled control uses phase alone. Exchange contextual features with the next different launch while retaining phase for the association control. Invert the full correction as a direction check.

Apply this fixed readout to [CL1442](../cl1442_renew_motion/README.md) archived proposals with both position bounds, step and step-change limits and original expiry. Keep each original arm profile history. The online and frozen designations refer to those histories only. Every comparison uses 32 offers per row, with the same releases reused across rows. Hits require speed above 50 mm/s and rise at least 45 mm consecutively from contact two.

| History | Unchanged | Full | Pooled | Exchanged | Inverted | Full gained / displaced | Full first offers |
|---|---:|---:|---:|---:|---:|---|---|
| Livelier online | 41 | 26 | 27 | 30 | 43 | 0 / 15 | 1, 1, 1, 1 |
| Livelier frozen | 39 | 28 | 28 | 29 | 38 | 0 / 11 | 1, 1, 1, 1 |
| Original online | 25 | 21 | 21 | 20 | 23 | 0 / 4 | 1, 0, 0, 2 |
| Original frozen | 20 | 19 | 19 | 18 | 18 | 1 / 2 | 1, 0, 0, 2 |

The online livelier full readout reduced runs through one, two and three powered hits from 21 / 13 / 7 to 20 / 4 / 2. On original, 17 / 7 / 1 became 17 / 4 / 0. The first offers scored identically across archived arm roles for every intervention. The inverted readout gained four and lost two livelier online hits, including one displaced triple. Removing its strongest installation left a net loss of two. The original online readout lost two under inversion. No candidate passes.

## Why the losses matter

After the failed screen, replay the fixed fits on the earlier motors' own withheld launches. Livelier fell 33 → 23. Original fell 24 → 20. Neither gained a hit. Changing the destination motor cannot fully explain these losses.

On 11 renewed livelier offers that got worse, the first lost strike was at encounter two once, three eight times and four twice. Ten still met the blade. Median speed across those contacts fell from +75 to −7 mm/s. Nine still rose at least 45 mm but all ten fell short on speed. On original, all four displaced contacts still touched and all fell short on rise. Median rise fell from 52.9 to 38.1 mm. A useful next test would ask whether the sign of an impending velocity change can be identified from public motion before shaping more of the flight.

## Holds and movement

The [CL1458](../cl1458_support_hold/README.md) first support interruption left online scores 41 versus 26 livelier and 24 versus 20 original for unchanged versus full. Crossing each offer with eight archived Desk interruption schedules gave 286 versus 196 and 187 versus 160. Inverted scored 282 and 176. These 256 crossings per panel reuse the same physical starts. All 16 inactive holds remained without a revision or changes.

Over matched five-axis active intervals, measured reversals fell 453 → 405 on livelier but median speed also fell 18.16 → 15.91°/s and jerk per speed rose 531 → 568 s⁻². Issued turns fell 582 → 569 with jerk per speed rising 576 → 684. Original measured turns fell 210 → 203, speed fell 16.81 → 15.84°/s and jerk per speed fell 563 → 553. Issued turns fell 350 → 342 and jerk per speed 671 → 664. Median simulated travel during the following 500 ms of unchanged targets rose .538 → 1.197° on original and fell 1.863 → 1.716° on livelier.

**Limits.** After the first change, the inherited proposals, optical support, interruption times and arm history are from the unchanged player. The readout sees no future proposal or clock. This is a fixed-command diagnostic of an assisted prior. It cannot verify live feedback, a new learner updating during play, independent generalization or physical readiness. No hardware, player or safety changes.

The original 384 simulation branches reproduced 1,052 contacts within 2.3 × 10⁻¹³ in SI units. Transfer took 7.03 CPU seconds, follow-up 2.27 and eight tests across CL1494 and CL1496 took 2.66. Rebuilding changes CPU fields and dependent hashes.

```sh
.venv/bin/python -m scripts.continual.motion_alternative_transfer
.venv/bin/python -m scripts.continual.motion_alternative_losses
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_motion_alternative*.py
```
