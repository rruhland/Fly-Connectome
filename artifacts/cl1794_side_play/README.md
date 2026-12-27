# CL1794 · Six blank attempts became six two-lift runs in the original simulation

**Median powered lifts rose from one to two. Rapid measured reversals increased from 11 to 32.** Only one drop improved over checking the apparent size at rest. The [optical challenge](../cl1795_side_realism/README.md) failed. Preserve the current player. This is evidence about the cost of losing a measurement during a fall on specific simulated rigs. No hardware readiness, sustained play or table-only transfer.

[Movement replay](../../scripts/continual/side_play_score.py) · [Totals](../../scripts/continual/side_play_results.py) · [Plot](../../scripts/continual/side_play_plot.py) · [Speed study](../cl1796_side_fast/README.md)

![Paired powered lift counts for 24 drops and shoulder movement on drop 24](recovery.png)

## What changed in the control loop

All 24 [CL1784](../cl1784_travel_play/README.md) releases and four extra unlaunched holds. Each new player gets its own rendered cameras and encoder stream. Both retain the same setup motion, table-derived prior, practiced bounce feedback law and within-drop joint model updates. The new code only tries to measure a ball when the ordinary side detector was blank in already active play. Learn only from earlier delivered ordinary marks. The [area check](../cl1793_side_mass/README.md) supplies a pixel center and radius from the current exposure. The original interruption, release check, expiry, motor limits and stopping logic still apply. Replay verifies each prefix, motor commands, joint measurements, actual contacts and timing sensitivity. Every extra power came after both an artificial interruption and a natural loss. Four holds remained inactive in each role.

| Measurement | Powers at 45 mm / minimum | Powers at 50 mm / minimum | 45 mm rises | Reach 1 / 2 / 3 / 4 | Measured rapid turns / s⁻¹ | Mean jerk per speed, s⁻² |
|---|---|---|---:|---|---|---:|
| Original | 31 / 30 | 29 / 29 | 31 | 18 / 10 / 3 / 0 | 11 / .51 | 494 |
| Resting area | 41 / 40 | 39 / 36 | 41 | 23 / 15 / 3 / 0 | 28 / 1.08 | 508 |
| Moving area | 43 / 42 | 41 / 38 | 44 | 24 / 16 / 3 / 0 | 32 / 1.18 | 494 |

Minimum sums each drop's lowest grade over 13 timing perturbations at fixed feedback. Count consecutive powered strikes starting with the return after the first contact. Rises omit the drive speed requirement. No run reached eight. Motion includes longer active exposure and settling. Issued rapid turns were 17, 39 and 42. No displaced opening or lost power at nominal timing. All six gains survived the 45 mm timing check. Three of eight additional powers on the first affected setup survived every shift at 50 mm.

## How much came from learning?

The first mark deliberately withheld in the earlier study remains unavailable to every player. Recovering a later real simulated image changed movement on 178405–08 and 178423–24, two quick arm setups in the same camera family. Removing either setup leaves four or eight extra powers over ordinary. Moving and resting size estimates produced identical trajectories on every start except 178424. On that release the moving estimate admitted a second reading. The blade rose at 159 and 194 mm/s on the two powered returns, then descended at 15 mm/s on the following contact. Removing this drop erases the learning advantage. The inactive controls never challenge a recovery already gated by movement.

Eight moving and seven resting recovered measurements fit nominal slack (ordinary cost estimate 4.81 ms plus measured extra processing). Simulated delivery assumes this cost fits. **The full implementation can miss that deadline.** In the moving role 61 of 1,440 ordinary updates exceeded nominal slack, including every fifth frame used for settling the background. There were 33 overruns after stamp zero, including five of 34 area lessons. These wall measurements depend on load. No deployment timing guarantee. The [faster reader](../cl1796_side_fast/README.md) tests a separate implementation. Simulation and replay CPU 452.56 s.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Code](../../scripts/continual/side_play.py) · [Tests](../../tests/test_side_play.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
for mode in moving rest
do
  .venv/bin/python -m scripts.continual.side_play "$mode" 0 28
done
.venv/bin/python -m scripts.continual.side_play_score
.venv/bin/python -m scripts.continual.side_play_results
.venv/bin/python -m scripts.continual.side_play_plot
.venv/bin/python -m pytest -q tests/test_side_play.py
```
