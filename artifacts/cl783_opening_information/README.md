# CL783 · The angle and the response model each cost four sustained sequences

[Protocol](PROTOCOL.md) · [Offline optimization](../../scripts/continual/opening_information.py) · [Verifier](../../scripts/continual/opening_information_score.py) · [Data](results.json)

**Do not imitate this planner with public inputs.** Against the full [CL781](../cl781_cross_blade/README.md) flex source, changing the pitch objective lost four active sequences through fourth with no gains. So did replacing the learned movement's true response with the available table estimate. Replacing all four inputs produced six through fourth against seven using gradual directly. The pitch substitution still reached all 16 active pairs. [CL786](../cl786_launch_components/README.md) varies what happens to the departing ball.

| Input replaced | Active pair / through 4 | Active hits | Speed gain mm/s | Rise gain mm | Settled / edge / open | Ended near Ready |
|---|---:|---:|---:|---:|---:|---:|
| CL761 gradual | 11 / 7 | 37 | 0 | 0 | 10 / 6 / 0 | 2 |
| Full teacher | 15 / 11 | 53 | 83 | 22 | 6 / 6 / 4 | 1 |
| Time | 13 / 9 | 45 | 45 | 11 | 7 / 5 / 4 | 1 |
| Pitch | 16 / 7 | 46 | 87 | 19 | 9 / 5 / 2 | 2 |
| Speed | 14 / 10 | 48 | 21 | 5 | 7 / 6 / 3 | 0 |
| Response | 12 / 7 | 40 | 94 | 24 | 8 / 7 / 1 | 0 |
| All four | 12 / 6 | 35 | 19 | 5 | 12 / 4 / 0 | 4 |

Changes are paired medians at contact two vs gradual. Active requires local upward speed above 50 mm/s and rise at least 45 mm. Pairs count both second and third. Through fourth adds the fourth without interruption. All 16 openings activated and had passive first and active second contacts. Changing only time lost two sequences and changing speed gained one and lost two vs full teacher. The four-input change gained one and displaced two vs gradual, losing five vs full teacher. No run in the all-four condition reached the target band.

Use all 16 [CL775](../cl775_launch_energy/README.md) original .70 starts with the same two camera modes, two rackets, both actuator orders and both signs of recurrent settling or zero. Recreate the original constrained teacher references to within 1e−10°. Supply the true flex-source horizon, pitch and speed contributions of the original future increments including the extra speed, and the per-seed flex-source actuator and surface response. Replace time by the first provisional camera forecast, pitch by its aim minus the current sum of three references, speed by the current gradual demand, and response by the [CL779](../cl779_free_motion/README.md) table mean. The initial aim happened to be zero. These substitutions still use an optimizer and the shared vertical geometry. This is a two-second simulation diagnostic. The public-input planner is recomputed independently from the actual prefix. No collision data enter that optimization.

Each single change with the original horizon executed all 134 requested pitch writes before or at collision, with no clipping. Of 138 targets with public horizon, 134 were used, including one teacher write after actual impact for time and two for all four. The wrapper still decides whether to request motion. No early writes. Median jerk / speed, reversals per moving second, path after expiry and count of full-size writes were 690, 17.10, 1.58° and 433 for gradual, 643, 16.81, 1.21° and 545 for the full teacher, and 646, 15.48, 1.14° and 398 with all substitutions. Compare only within these exact assumptions. No new hardware or active table evaluation.

Use the CL775 environment. Completed generation and scoring about 274.87 Python CPU seconds excluding Node and partial runs before fixing integer serialization.

```sh
for i in 0 1 2 3
do
    python -m scripts.continual.opening_information "$i"
done
python -m scripts.continual.opening_information_score
python -m pytest -q tests/test_opening_information.py
```
