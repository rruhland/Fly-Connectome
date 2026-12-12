# Online calibration of a signed correction

A ball that barely grazes the lower edge of the moving paddle often drops onto the arm's own half. [TT750](../tt750_signed_height/README.md) showed that moving down helped some of these shots. [TT753](../tt753_native_allocation/README.md) showed that a bounded motor response could move contact farther from the lower edge. Excessive correction could change a perfectly good shot and induce a difficult next reply. How can the arm infer its working tolerance from the outcomes of its own decisions?

## From the camera to the motors

Begin with the [rolling controller](../tt747_rolling_games/README.md). Retrieve the 80 closest examples in the six scaled optical coordinates for the current observation time. Local affine regression predicts cosine coefficients of a 20-control movement. At each tick read out the current row and subtract a learned feedback matrix applied to the five joint positions, their last changes and the reference tracking errors. Clip the normalized rates to ±0.8. The gripper command is zero. The integrated reference is clipped again to the motor limits. The first 11 camera readings refresh the movement. After that only the live joint feedback changes the predicted drive.

At cue +10, use the TT691 learned response to the current drive and the TT395 optical paddle map to project the signed height of the ball relative to the moving face. The current drive is the only trajectory predicted. If the ball looks too low, apply [TT752](../tt752_bounded_response/README.md)'s constrained linear inverse to the remaining ten drives. The target is a 25 mm downward translation within the paddle plane, maintaining face orientation across three predicted contact samples. The limits allow individual drive changes up to 0.4. The actor does not simulate the ball in the native court, try alternative strokes or evaluate rewards to choose a command.

## Experience and memory

Store log probabilities for tolerances from 42 to 82 mm, with an initial normal distribution centered at 62 mm and standard deviation 8 mm. Correct if the projected downward error reaches the median tolerance minus 7 mm. The initial trigger is 55 mm. For updating, subtract the vertical shift predicted by the learned impulse response for the issued correction. Use zero shift when uncorrected.

For a tolerance hypothesis τ and that effective error e in millimeters, the modeled probability of a legal return is

    0.05 + 0.93 / (1 + exp((e − τ) / 5))

After the referee decision, multiply each hypothesis's mass by that probability for a success or its complement for a fault. Renormalize in log space. A difficult win supports a more permissive threshold. An unexpected fault lowers it. Only original downward projections from 0 to 120 mm enter this calibration. The action rule can still correct larger projections. The likelihood parameters are design choices. A real fault can have causes unrelated to the lower edge. The controller receives neither a counterfactual label nor the native contact geometry.

* **Frozen** uses the original threshold for every decision.
* **Reset** learns until the arm fails. It carries through opponent misses and starts each new streak at the prior.
* **Carry** preserves the entire distribution and update count between starts.

All games use the historical TT595 closing assignments in order within each learning stream. The first 12 serve as a pilot. The [frozen controller alone](frozen-gate.json) met the prespecified extension rule. The online results for the same 12 are in [the full pilot](pilot.json). Fixed games can run independently on four workers.

## Reuse and verification

For each start first try to reconstruct the incoming branch from the corresponding TT747 point for frozen, or the frozen point for the two learners. Recompute each movement command and all threshold decisions from the recorded public inputs. The controller outside the movement windows is identical across all roles. Only a complete point with every command matching can be reused. On any difference discard the speculative memory, run the full point from its original launch with live cameras and continue natively on every subsequent serve. The audit verifies matching event, placement, control and assignment data on reused points and recalculates the reward, cutoff and memory timeline throughout. CPU totals in the course report exclude historical simulation time on reused points.

[Game 0](VERIFIED.md) additionally has an independent signed-command replay without any learner or optical computation, including articulated clearance checks at every native physics step and the final state.

## Handling the long fixed point

The original fixed game at index 20 hit the inherited 24,000-control cutoff. The worker rejected this censored result before writing a game file. The rerun uses the identical assignment, seed, physics and policy and increases only the non-scoring time ceiling to 1,000,000 controls. Both online roles run that start independently with the same longer limit so that a delayed frozen point cannot block their comparison. No arm failure is manufactured at a clock limit. The running progress log is diagnostic only. The completed game and its event ledger determine credit. The report permits a missing donor hash only for these two independently played points and requires zero reuse there.

All three controllers' other games started with the original or extended clock limit and completed below 24,000 controls per point. The script below shows a reproduction schedule including the horizon adjustment. Already complete assignments are skipped with protocol and memory checks. Use a separate checkout or preserve archived outputs if recomputing from scratch.

```bash
m=scripts.experimental.tt754_tolerance_course
r=scripts.experimental.tt754_report
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
for role in carry reset; do python -m "$m" "$role" & done
wait
python -m "$r" frozen-gate
python -m "$r" pilot
python -m scripts.experimental.tt754_long_point 0 &
for i in 1 2 3; do python -m "$m" "$i" extend & done
wait
```

```bash
for role in carry reset; do python -m scripts.experimental.tt754_finish "$role" & done
wait
python -m scripts.experimental.tt754_report report
python -m scripts.experimental.tt754_report witness
python -m scripts.experimental.tt754_checkpoint
python -m scripts.experimental.tt754_fixed_witness 16
```
