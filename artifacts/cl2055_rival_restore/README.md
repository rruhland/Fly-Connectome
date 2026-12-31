# CL2055 · Can the same feedback restore different strokes?

**Retain the fixed proportional withdrawal for an exploratory combined game test. The learned motor failed its development test.** A public five-joint response model predicted changed motion more accurately, but using measured errors to drive corrections reduced legal returns. A simpler fixed rule preserved every earlier nominal and stable withdrawal success, added four legal and nine stable returns in CL2017, then added one stable return without a nominal change in CL2028. Removing the strongest game erased its nominal gain in the second CL2017 panel. No independent launch, progression in a whole game, hardware behavior or benefit from continual learning is established.

[Disturbance scores](summary.json) · [Natural scores and prediction](natural.json) · [Exploratory comparison](comparison.json) · [Public wrapper](../../scripts/continual/rival_restore55_return.py) · [Tests](../../tests/test_rival_restore55.py) · [Checksums](files.sha256)

## Fixed withdrawal and independent reissue

After the original ordinary movement has been selected, smoothly repay the difference between its intended home-relative reference and the applied reference. Multiply the current five-axis error in stride units by .2, cap the increment at ±.4 and the total issued rate at ±.8. Update the desired reference using the original ordinary rate. Preserve the underlying camera revision and cue logic. This is a fixed comparator. The pilot prompted testing reference-only feedback, and the natural results prompted the [separate exploratory check](TRANSFER.md). The original criterion still fails.

At a cue, `begin(branch, pending, limits, home)` returns a withdrawal for rejoin and high_rejoin with no pending renewal. Otherwise it returns `None`. Clear this transient object at each new point, recovery or replacement cue. Run stock bookkeeping first. For each active read call `step(ordinary, ref, stock)` with the ordinary rate before stock repayment, the public reference, and the stock result for fallback after read 45. Opening, idle and other drives retain stock behavior.

| Active withdrawals | Stock contact / legal / stable | Fixed contact / legal / stable | Measured jerk per speed, stock → fixed | Truncated prefixes, stock / fixed |
|---|---:|---:|---:|---:|
| CL2017 earlier 68 | 65 / 57 / 54 | 66 / 60 / 58 | 807 → 760 | 3 / 1 |
| CL2017 next 76 | 73 / 71 / 62 | 72 / 72 / 67 | 796 → 747 | 3 / 3 |
| CL2028 carry 60 | 55 / 51 / 49 | 55 / 51 / 50 | 826 → 777 | 5 / 5 |

The code reissued the public wrapper against all 144 earlier and next withdrawals to 1e−8 rate tolerance. It controlled the 60 [CL2028](../cl2028_rival_fresh/README.md) carry withdrawals directly after the exploratory action was fixed. CL2028 is previously examined development evidence. Across 33, 27 and 13 empty waits, the largest reference discrepancy at the cue was 1.23e−13 rad. Applying the fixed correction to the first two panels changed no wait rate by more than 2.83e−13. The wrapper bypasses these waits exactly.

The 480 Hz geometry replay covered 102,237 state samples across both controllers and all three panels. No sampled intersections. Minimum sampled separation was 14.20 mm. The query covers the original approach horizon or available physical trace, whichever ends first. Truncation means the trace ended before that horizon. Recovery and collision-free operation between samples remain unverified. In the next panel one contact was lost while the legal count rose. No previous nominal or stable win was lost in any panel.

## Natural movements

Use [the ordinary movement decoder](../../scripts/continual/intercept_memory.py) and the original fourth-read optical revision from the public packet stream when available. For ordinary withdrawals, retain the forecast, the carried revision gain and the original home-relative movement. The changed controller replaces only repayment of the existing preparation gap. It receives the current requested rate as it is issued. Waits and both kinds of withdrawal share the same rule. Preserve the existing stock movement as one common opening control. Exclude no eligible failure.

Reference only uses the acquired reference-error and previous-correction columns. The unaltered-history control uses the same columns estimated from unchanged demonstrations. Simple clips .2 times the reference error in stride units. Rates starts its missing-state estimate with the measured distance and velocity relative to the ready posture. Pursue uses frozen paired feedback toward a home-relative trajectory inferred by the absolute response model. Carry updates that absolute model after every eligible movement, keeping the paired gain fixed. Reset restarts the absolute memory at each game. These last two use only their own completed movement transitions to adapt.

The intended portable interface is `Memory.update(observations(q, ref, stride))` on a completed public sequence, or `Memory.update(difference(target, actual))` on aligned transition arrays. Call `read()` when a fit is available. Pass paired, direct and prior readouts to `Restore` at a new movement. Feed the current encoder, reference and desired rate to `command` each read. The five-joint, 60 Hz motor assumes incremental references with known step sizes, limits and a ±.8 rate cap. It needs a separate agent to select a worthwhile movement. Transfer to a different task or body has not been established.

### Natural results

Earlier started with 211 offers over 24 games, including a second opening after an opponent miss in game 3. Of 25 offered openings, all 25 were legal and 23 stable. Next had 227 offers over 24 games, including the first playable offer on the second point in game 12. Its 24 openings returned 23 legal and 23 stable. Grade the unchanged opening once for all arms. The natural comparison below covers the remaining eligible ordinary drives. The 101 earlier attempts include 33 waits, 44 rejoins and 24 high rejoins across all 24 games. Next includes 27, 44 and 32 over 21 games. Eight earlier and seven next ordinary drives received optical revisions.

| Controller | Earlier contact / legal / stable | Next contact / legal / stable | Measured jerk per speed, earlier / next |
|---|---:|---:|---:|
| Original | 96 / 84 / 79 | 99 / 95 / 85 | 757 / 736 |
| Immediate catch-up | 95 / 81 / 72 | 94 / 86 / 78 | 726 / 701 |
| Fixed .2 | 97 / 87 / 83 | 98 / 96 / 90 | 715 / 692 |
| Learned reference only | 97 / 87 / 83 | 98 / 95 / 88 | 720 / 689 |
| Unchanged histories, reference only | 97 / 86 / 81 | 98 / 95 / 86 | 776 / 756 |
| Rates | 96 / 85 / 79 | 98 / 96 / 89 | 756 / 729 |
| Pursue | 86 / 64 / 57 | 96 / 78 / 60 | 1,166 / 1,121 |
| Carry | 86 / 64 / 56 | 96 / 76 / 59 | 1,170 / 1,121 |
| Reset | 85 / 63 / 57 | 96 / 77 / 60 | 1,168 / 1,120 |

The learned reference-only controller gained three earlier legal returns with no loss, then tied on next. It gained four stable returns and lost one on next. The fixed comparator gained earlier games 11, 22 and 23 and next game 21. After dropping the best game, fixed kept +2 legal and +3 stable earlier and +0 legal and +3 stable next. On the 63 earlier movements outside acquisition it gained one legal and two stable. The two additional earlier nominal gains were on previously practiced movements. Every next movement was outside acquisition.

All precontact guards passed. Preserve the unchanged 85 earlier and 100 next drives outside this comparison. They comprise 50 / 52 wide, 11 / 16 low, 15 / 21 high rear and 9 / 11 high front with 78 / 85 original wins. These paired results are local. They cannot be added into a predicted rally length.

## What is learned

Normalize the first five joint angles and references by the per-read stride. A training read supplies the current reference minus encoder position, the latest encoder increment and the change in applied reference. The next encoder increment is its target. Fit a single 5×15 ridge model with .1 regularization, including cross-joint terms. For paired learning subtract the two histories' inputs and outputs at matching reads. For direct learning use the changed history itself. Prior repeats unchanged histories to equal the sample count. No game labels, hidden positions, gradients or online action search enter the fit.

A 12-read finite-horizon quadratic regulator converts each fitted response into a 5×20 matrix. The state combines target-minus-actual errors in angle, velocity and reference with the last correction. The per-axis squared costs are 1 for position, 12 for velocity, .15 for reference, .6 for correction and 2.5 for change in correction. The terminal quadratic repeats the state weights including 2.5 for the last correction. At each read, apply one matrix product and cap the extra rate at ±.4 and final rate at ±.8. The direct catch-up comparator instead clips the full rate needed to put the next reference back on target. There is no added observation latency.

[The feedback module](../../scripts/continual/rival_restore55.py) fits from external public streams. [The home-relative adapter](../../scripts/continual/rival_restore55_live.py) accepts the current requested rate, posture and reference. These modules contain no native state, camera or shot classifications. The gain can be refitted from 15×15 and 15×5 sufficient statistics. Reproducing the paired acquisition requires aligned examples. The natural sequential variant requires only its own completed encoder readings and reference changes to update the absolute response.

### Acquisition

Choose 16 evenly indexed cases per group from the previously examined [CL2017](../cl2017_rival_guarded/README.md) earlier development games. Reissue every recorded movement in native dynamics, then five random smooth rate changes and their opposites on the same arrivals. The original movement won 44 of 48 trials. All 48 originals matched the archived hits and credits. Keep all 12,460 paired transitions. The remaining early and next development cases were untouched by the acquisition. The next games had previously been examined in other studies.

### Disturbance method

The [plan](PROTOCOL.md), [paired assay](ASSAY.md) and [natural extension](NATURAL.md) specify the controls and boundaries. Reissue each archived action sequence with one six-read trapezoid and one bipolar timing change. Both start 18 reads before the forecast meeting clipped to reads 20 through 43. The timing change sums to zero before clipping. Apply feedback only after those six reads. The target encoder sequence in this assay comes from a demonstrated movement and can include original post-contact readings. The controller gets one target read at a time. Stock is undisturbed. Clean is tracking with zero disturbance. Open resumes the requested commands with no correction. Blind suppresses position and velocity errors and retains the learned reference and last-correction terms. Rates propagates the missing errors from changes in reference discrepancy alone. Track using the actual encoder errors for frozen, prior, direct, carry and reset. Carry updates from its paired public history only after completing each approach. Reset repeats from acquisition at every game. Error conditions remain independent.

Count contacts, nominal legal returns and returns legal at all three initial heights. The pilot used nominal height alone. All-height stability on the later disturbance panel and both natural panels uses the same nominal issued actions at ±1 mm incoming displacement. Native verification reissues those commands through a second engine. Guard checks run through the approach at nominal height and cannot certify recovery. Motion uses the shared prefix before the earliest nominal contact across arms, with [CL1777](../../scripts/continual/rally_reuse_score.py) speed-normalized jerk. Tracking errors use this prefix beginning at feedback release. Assess game removal after summing all paired changes within each original game. Games, arrivals and errors are clustered. No action here changes the next archived cue.

## Recovery from imposed rate changes

Pilot on 24 different earlier arrivals across 16 games. Measured feedback returned 37 of 48 disturbed shots, catch-up 36, open 38 and the learned reference-only control 41. Keep measured feedback primary. Designate the reference-only arm as a secondary test in the [lock](lock.json) before the next panel. The natural follow-up also fixed its choice before seeing the next disturbance results.

The next panel covered 27 waits, 44 rejoins and 64 high strokes in 23 games. The unperturbed controls both made 131 contacts, 125 legal shots and 111 returns stable to both height changes in 135 attempts. Their final joint errors matched to floating-point precision. Each disturbed arm counted both changes on these same 135 arrivals. Endpoint RMS is per joint in milliradians before contact. The paired jerk entries are measured jerk per unit speed in s⁻². Each slash separates offset and timing errors.

| Controller | Contact | Legal | Stable | Endpoint RMS | Jerk per speed |
|---|---:|---:|---:|---:|---:|
| Open | 262 | 243 | 211 | 34.9 / 15.3 | 691 / 834 |
| Immediate catch-up | 260 | 236 | 202 | 21.4 / 14.5 | 1,062 / 846 |
| Unchanged histories | 255 | 212 | 165 | 30.0 / 25.8 | 1,044 / 1,075 |
| Direct response | 254 | 223 | 174 | 26.0 / 22.7 | 1,044 / 1,059 |
| Measured paired feedback | 256 | 228 | 187 | 22.8 / 21.7 | 990 / 992 |
| Carry paired updates | 256 | 227 | 188 | 22.9 / 21.8 | 992 / 991 |
| Reset each game | 256 | 229 | 188 | 22.8 / 21.7 | 990 / 991 |
| Estimated from rates | 260 | 234 | 199 | 21.0 / 14.9 | 846 / 845 |
| Learned reference only | 262 | 244 | 212 | 11.4 / 14.8 | 727 / 832 |

Measured feedback gained four legal shots and lost twelve against catch-up. Reference only gained ten, lost two and remained ahead by five after dropping the strongest game. But it lost one wait, tied on rejoins and gained nine net on high strokes. Only the offset improved overall, with eight more legal and eleven more stable. Timing cost one stable return. Against open it gained six and lost five, tying after removing its strongest game. The reference-only offset endpoint error improved against both baselines without a persuasive benefit on the actual return. All 8,100 next-panel grades completed and no precontact guard reported a fault.

### Prediction and cost

On the 5,021 public precontact transitions after introducing disturbances to the 135 next arrivals, the mean absolute one-step increment difference error was 1.223 mrad paired, 1.295 direct, 1.331 unchanged, 1.757 retaining the most recent velocity difference and 2.212 predicting zero difference. These are forecasts on the open arm using observed reference changes. This advantage did not translate to effective measured tracking.

Successful generation and analysis recorded 728.92 CPU seconds, including 15,123 native grades. One earlier discarded run cost at least 114.34 additional CPU seconds before a final check incorrectly assumed exactly one offered opening per game. The rerun changed only the coverage assertion and retained the extra opening. Timing excludes inspections, tests and checksumming. All ten tests passed. Keep earlier archives, practice engines, stock players and the live launcher unchanged.

## Reproduce

Retain the pinned inputs and the four protocol files in a separate checkout. Run from the repository root with CL2055 generated evidence absent. The lock step below reinstates the recorded decision after verifying the pilot. JSON clocks and hashes can differ. For the existing archive just run the last two commands.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m scripts.continual.rival_restore55_data
taskset -c 1 .venv/bin/python -m scripts.continual.rival_restore55_trial earlier
taskset -c 1 .venv/bin/python -m scripts.continual.rival_restore55_score earlier
taskset -c 1 .venv/bin/python - <<'PY'
from scripts.continual.rival_restore55_trial import LOCK, pins, checked, save
from scripts.continual.rival_restore55_score import DEVELOP
files = set()
pilot = checked(DEVELOP, files)["earlier"]["totals"]
assert [sum(pilot[e+"_"+k]["earned"][1] for e in ("offset", "timing"))
        for k in ("frozen", "catch", "blind")] == [37, 36, 41]
save(LOCK, dict(transfer=True, primary="frozen", secondary="blind",
    reason="Pilot 37 vs 36 legal, 41 under reference-only. Keep all roles and both errors, unchanged gains, costs, timing, roles, pairing, controls, learning and constraints. Primary measured control and secondary reference-only judged separately. No edits or retuning from next.", pins=pins(files)))
PY
taskset -c 1 .venv/bin/python -m scripts.continual.rival_restore55_trial next
taskset -c 1 .venv/bin/python -m scripts.continual.rival_restore55_score next
taskset -c 1 .venv/bin/python -m scripts.continual.rival_restore55_natural earlier
taskset -c 1 .venv/bin/python -m scripts.continual.rival_restore55_natural next
taskset -c 1 .venv/bin/python -m scripts.continual.rival_restore55_report
taskset -c 1 .venv/bin/python -m scripts.continual.rival_restore55_check carry
taskset -c 1 .venv/bin/python -m scripts.continual.rival_restore55_check earlier
taskset -c 1 .venv/bin/python -m scripts.continual.rival_restore55_check next
taskset -c 1 .venv/bin/python -m scripts.continual.rival_restore55_clearance
taskset -c 1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rival_restore55.py
taskset -c 1 sha256sum -c artifacts/cl2055_rival_restore/files.sha256
```
