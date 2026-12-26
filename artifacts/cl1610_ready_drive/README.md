# CL1610 · Learning to use the current Ready movement

[Protocol](PROTOCOL.md) · [Response learner](../../scripts/continual/ready_displacement.py) · [Practice](../../scripts/continual/ready_drive.py) · [Fit](fit.json) · [Play](../../scripts/continual/ready_drive_play.py) · [Results](results.json.gz) · [Tests](../../tests/test_ready_drive.py)

**Immediate access to the Ready estimate gained five powered hits over delaying it by six decisions. Exchanging shoulder and elbow estimates tied the total. The previous CL1604 actor still won by eight and made fewer rapid measured turns. Reject the new motor.**

## What learned during Ready

[CL1606](../cl1606_ready_transient/README.md) found that ordinary motion before activation can reveal the current actuator, but scoring historical responses by that evidence earned no extra hits. Here a separate estimate is fitted directly to the new public encoder and issued command displacements from rest. Each sample predicts encoder displacement with the eight most recent positions. Accumulate the normal equations on each pitch joint, with ridge weight four centered on the table prior. Take the first three coefficients' sum for the motor. An entirely stationary preparation retains the table value.

Practice a fresh [CL1600](../cl1600_monotone_drive/README.md) unrestricted readout using the resulting estimates as inputs. Each of the 56 earlier practice offers is simulated with original and exchanged shoulder and elbow dynamics. Hold this response input constant during a practice stroke and evaluate all three subsequent disturbance signs. The final model reached 123, 124 and 119 powered hits for zero, positive and negative disturbance, 116 summed over the lowest score per offer. The actor never sees those mechanical settings or grading inputs.

## What changed during play

Cross all eight CL1604 orders on the same 24 launches under two laws. The primary panel repeats both alternating orders, 96 offers with 88 activations. The simulated actuator receives the player's actual pitch commands. The original camera histories, permission windows, Ready commands and remaining axes are fixed. Each active update uses the encoder before the next write. Prior is the previous CL1604 motor using its own latest estimate. Other rows use the same new motor. Gains and losses compare Ready to the named row, counting displaced hits individually.

| Input | Hits / pairs | First / after change / first back | Ready gains / losses | Zero / positive / negative | Floor | Rapid issued / measured | Hold travel ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ready estimate | 73 / 9 | 14 / 15 / 10 | — | 82 / 86 / 66 | 64 | 63 / 56 | 3.064 |
| Ready plus active | 75 / 9 | 14 / 15 / 10 | 1 / 3 | 79 / 87 / 65 | 64 | 57 / 50 | 2.999 |
| Active alone | 73 / 8 | 14 / 15 / 10 | 2 / 2 | 79 / 87 / 63 | 62 | 55 / 45 | 2.993 |
| Frozen table | 68 / 8 | 12 / 14 / 10 | 5 / 0 | 77 / 84 / 58 | 57 | 72 / 60 | 3.078 |
| Exchange estimates | 73 / 8 | 15 / 15 / 10 | 3 / 3 | 75 / 86 / 62 | 61 | 56 / 57 | 3.086 |
| Latest completed activation | 77 / 10 | 14 / 16 / 10 | 2 / 6 | 80 / 89 / 62 | 61 | 57 / 45 | 3.028 |
| Pool Ready and active | 76 / 9 | 14 / 16 / 10 | 2 / 5 | 79 / 88 / 61 | 60 | 62 / 49 | 3.063 |
| Ready delayed six decisions | 68 / 8 | 12 / 14 / 10 | 5 / 0 | 77 / 84 / 57 | 56 | 63 / 56 | 3.064 |
| Prior CL1604 latest | 81 / 13 | 16 / 14 / 10 | 3 / 11 | — | — | 38 / 17 | 3.252 |

Ready changed no first decision against frozen, 78 of 88 within the first six and 80 overall. Delaying erased all five gains, including two on the first offer. The exchange control also recovered three of those five. With active updates in both arms of the comparison, adding Ready gained two and displaced none. Carrying pooled learning over those updates then added three and displaced two. Across all eight orders, Ready tied active alone at 292. Ready plus active scored 300, pooling 306, latest 308 and prior 328 on 384 offers. No learner reached three powered strikes on either nominal panel. On alternating orders Ready scored 35 constant and 38 combined against the prior's 35 and 46.

The floor sums the minimum per offer across the three persistent stress signs, with the nominal preparation retained. Ready's floor of 64 beat 62 active alone and 61 latest, tying Ready plus active. Nominal median measured speed was 18.07°/s vs 17.70 prior and median jerk per speed 400 vs 435 s⁻². Travel is the largest five-axis path over 500 ms after stopping. The immediate transition to a forced hold changed rates by more than four counts on 22 Ready activations and 18 with active updates. A forced hold remains immediate. None of these measurements supports a safety change.

## Reissuing the coordinated return

[Follow-up protocol](RETURN.md) · [Replay](../../scripts/continual/ready_drive_return.py) · [Results](return.json.gz)

Reproduced every original 60-write preparation and its pitch readings. Exchanging the actuator at the same initial reference changed the preparation commands themselves on 38 of 48 offers. Encoder histories differed on 44. The coordinated return slows a leading joint. Restore this feedback and start each preparation from each player's own last issued command, keeping the final Ready reference fixed. The new actuator starts settled after each interruption. Camera measurements and activation still come from the archive.

On the alternating orders, Ready changed 57 preparation command histories and 49 active pitch histories. It gained one hit on 155519 under the combined law in order 101, a first offer with the same initial pose. It kept all previous scores, now 74 hits, nine pairs and 53 rapid measured turns. All eight silent starts remained silent on 155515 and 155523. The exchanged estimate gained one and lost one. The other six learners preserved every hit count. No active behavior changed when using only previous or current active estimates or the frozen table prior. This reproduction cannot test vibration across an interruption, late camera evidence or mechanical continuity at a body change.

## Is any practiced estimate enough?

[Follow-up protocol](MEAN.md) · [Replay](../../scripts/continual/ready_drive_mean.py) · [Results](mean.json.gz)

A single frozen mean over the 112 earlier practice responses scored 70 hits and nine pairs. It gained three and displaced one vs frozen table. Ready recovered five and displaced two vs this mean, but omitting installation 2 erased the net gain. The mean scored 76, 87 and 57 across signs, floor 57. All 384 frozen table commands and outcomes matched the earlier replay. These comparisons used familiar releases and previously studied arms. They do not demonstrate transfer to a real actuator or a new camera.

Run the following modules in order from the repository root with new outputs absent.

```sh
python -m scripts.continual.ready_drive
python -m scripts.continual.ready_drive_play
python -m scripts.continual.ready_drive_return
python -m scripts.continual.ready_drive_mean
python -m pytest -p no:cacheprovider -q tests/test_ready_drive.py tests/test_ready_transient.py
```

CPU 76.62, 118.02, 31.31 and 7.58 seconds for practice, play, coordinated returns and the mean control. Six tests passed across CL1606 and CL1610.
