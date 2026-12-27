# CL1691 · When does the arm have room for more lift?

On these two saved development panels, the useful direction is already close to its limit when the first rising point arrives. On weaker launches, none of 32 short rate interventions at the first positive side observation or CL1683's following point adds 3 mm of rise even at nominal timing. There are still 108–145 ms to the target in the median case. The problem is directional control authority.

## Reachable changes under the recorded limits

Both panels use the carried shared opening. Replay checks unaltered writes, measured encoder observations and contact outcomes, and maintains each original's memory into the next drop. All 48 offers are in the data. Two did not activate and stay at zero. The table reports CL1680 / CL1684 separately on the 11 / 12 weak and 12 / 11 stronger active drops. Lead is measured to original physical contact two. Extra rise is the median best nominal change in mm among paired contacts before expiry, including the unchanged action. Two strong drops lack a target contact. Opportunities require the prespecified improvement on all three timing variants, including the original.

|Cue|Weak lead ms|Weak extra rise|Weak opportunities|Strong opportunities|
|---|---:|---:|---:|---:|
|Activation plus two reads|212 / 225|1.82 / 0.91|2 / 0|6 / 4|
|First positive|145 / 141|0 / 0|0 / 0|2 / 3|
|Following mark|108 / 109|0.79 / 0.48|0 / 0|7 / 7|
|Ratio revision|72 / 74|1.50 / 1.06|0 / 4|11 / 9|

At revision, only two consecutive negative requests across all three axes qualify on the weak drops. On strong drops, two reads of wrist flex alone at −20 suffice for 20 robust opportunities. At the following mark the strong opportunities instead require two reads with negative requests and include nine reachable with elbow alone. All 62 qualifying two-point interventions first change the issued command **one read after** the cue. A learner that discards a motor option solely because its first write is unchanged would miss this later authority. Compare at least the next two clipped writes during practice.

A descriptive contrast uses menu entry 31, a two-read −20 request on all three joints before existing rate and braking limits. On weak launches it changes the immediate write on 22, 1, 0 and 23 of 23 respectively. Median added contact speed is 24.50, 0, 4.51 and 7.81 mm/s. At the following mark 21 changes first appear a read later. Reversing the sign at the first positive mark changes all 23 immediate writes and leaves just one powered hit.

* Weak baseline scores 22 hits nominally, 22 and 15 with ∓10 ms ball shifts, and 17 nominally at 50 mm. The early negative pulse gives 23, 23, 19 and 19, with two measured rapid turns instead of zero. The same pulse at each later cue gives baseline totals. Even choosing separately with hindsight among all later single pulses cannot improve 17 at 50 mm.
* On stronger drops that early pulse lowers nominal power totals from 38 to 34. Used indiscriminately it gives 57 instead of 60. All four strong losses occur on the replication panel. In a supplementary comparison, shortening to one read at −6 gives 32 / 28 total hits against 31 / 29 originally, or 28 / 28 against 27 / 26 at +10 ms. Even this smaller change trades one nominal hit between panels. The true weak/strong label is unavailable to the agent. This descriptive finding motivates earlier practice with mixed outcomes and later braking adjustment, without assuming the weak-only improvement can be captured.

## Can practice on the other panel identify opportunities?

Gaussian smoothing uses exp(−squared distance / 2) after the fixed scaling in `features`. Inputs are the delivered forecast, cue age and last optical motion, with the full model adding origin, prior position, command difference, encoder lag and current response estimate. Each panel trains on the other, including both launch strengths. At revision the Brier scores for any opportunity are 0.257 / 0.253 with practice frequency, 0.114 / 0.203 with public clock and optics, and 0.237 / 0.225 adding posture. At the following mark clock improves 0.212 / 0.212 to 0.195 / 0.197 but no pulse clears the 0.5 selection threshold.

At revision the clock model elects to intervene on all 23 strong and zero weak cases. It finds 18 robust improvements and preserves first hits but loses two pairs. Measured rapid turns increase from 18 to 29. Reversing those actions preserves nominal totals. The full model selects four shared weak cases without a robust improvement and loses three strong pairs overall. No case for adopting these changes. More height alone can disrupt the next stroke.

## Scope and reproduction

These are local mechanical counterfactuals on seen panels. The cameras, stop times and next offer stay recorded. The actuator and later encoder feedback respond to changed commands. The timing shifts regrade the resulting tapes. All interventions from the first positive cue preserve passive contact one exactly, including shifted evaluations. The early comparison does not require this. The study neither determines a global bound nor validates physical motion.

From the repository root run the following modules in order with the repository environment in a clean output location containing the protocol. Data writers use exclusive creation.

```
.venv/bin/python -m scripts.continual.rise_authority
.venv/bin/python -m scripts.continual.rise_authority_score
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rise_authority.py
sha256sum -c artifacts/cl1691_rise_authority/files.sha256
```

Replay took 6.16 CPU seconds, scoring 1.23 and tests 2.32. The compressed responses record SI targets by timing (nominal, −6, +6 ticks) and menu entry, actual first write offsets (−1 means unchanged), issued changes at the cue, labels, features and source hashes. Results give all panel, stage, cohort and model totals, selected indices, rise and speed medians in mm and mm/s and times in ms. Floor sums the per-drop timing minima. Rapid counts are repeated pitch reversals at most three reads apart excluding speeds ≤3 degrees/s during the active window. The final following measurement is unavailable on one unexpired recording. The replay stores a variable CPU timestamp, so verify file hashes on the supplied snapshot.
