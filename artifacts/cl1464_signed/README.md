# CL1464 · The old table response misses the new arm's deadlines

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/cl1464_signed.py) · [Paired experiment](../../scripts/continual/cl1464_forks.py) · [Results](results.json) · [Follow-up](DEADLINES.md) · [Motion probe](../../scripts/continual/cl1464_deadlines.py) · [Probe data](deadlines.json)

**Reject direct transfer of the CL598 vertical response.** It requested a median 104 mm/s upward speed and delivered about 3 mm/s at the first strike. Across both sets of 32 offers it powered zero seconds. Switching back to the current player after the first forecast expired still displaced four of six opening wins across the two histories.

## What survived from earlier experience?

Replaying the four [CL598](../cl598_side_transfer/README.md) updating histories and their four frozen controls matched **1,984/1,984** original action vectors. Their first proposals came 48–56 ms before the first strike. The next forecast preceded contact two by 204–267 ms. The old signed slope −.05229606 came from the centered vertical velocities of successful [CL166](../cl166_impact_readout/) table examples in groups 0–2. This coefficient already reproduces the current public observer's first effort estimate on every offer.

Keep CL448's table inverse, CL432's axial projection and joint readout, and CL598's two internal proposals per physical write. At each active exchange feed the visible forecast's signed incoming velocity and arrival time to the axial channel. Its original deadline plus two internal ticks ends the response. Omit old lateral steering. Update only three pitch axes relative to their initial readings and references. Keep the current pan and roll proposals, authorization, expiry, absolute bounds and step limits. Refresh the rounded pitch feedback from the simulated arm under each changed command. Under unchanged commands every pre-expiry pitch encoder matched and the sliding solver reproduced 548 historical contacts across the original and small control branches.

## Where it failed

Use the same releases across the [CL1434](../cl1434_lively_surface/README.md) and [CL1420](../cl1420_as_placed/README.md) online histories. The values in each cell give livelier / lower rebound. Power requires lift above 50 mm/s and rise at least 45 mm from encounter two. Each panel also contained four inactive holds.

| Pitch behavior | Second touches | Powered seconds | Powered openings | Pairs | Powered under both spin signs |
|---|---:|---:|---:|---:|---:|
| Recorded | 20 / 26 | 20 / 17 | 4 / 2 | 13 / 7 | 5 / 5 |
| Signed, updating | 21 / 27 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Signed, frozen | 21 / 27 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Empty inverse | 20 / 28 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Zero slope | 20 / 27 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Signed with current motor deadline | 20 / 27 | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Signed opening then follow original commands | 20 / 27 | 18 / 6 | 2 / 0 | 9 / 0 | 5 / 1 |

- The optical estimate gave a median 32 ms until first contact, actually 41 ms. The modern motor instead targeted 258 ms. The signed motor requested about two counts upward per pitch joint vs seven downward. First lift was positive on 27/32 on each surface, with a maximum of only 12.52 mm/s. Median rise increased from 123 to 133 mm and 74 to 78 mm.
- When a public revision and a second contact were both available, median remaining time was 152 and 68 ms. At contact two median signed lift was −60 and −6 mm/s, vs +190 and +181 on recorded actions. On livelier material 17 second rises qualified but no lifts. On lower rebound eight lifts qualified but no rises. Removing x spin earned the signed motor zero powered seconds on either surface.
- Updating differed from frozen on one offer only, 38 exchanges after activation. Opening-only transfer gained one and lost three powered seconds on livelier material and lost eleven on lower rebound. Mean squared change of issued pitch step rose from 15.77 to 21.24 and 14.79 to 21.12 counts² in this handoff. Restoring the table prior on every release tests within-drop learning only.

## Keep the original commands and deadlines

A separate motion-only test replayed the original five-axis command increments on each of four current starting assemblies. None needed clipping. At the two verified [CL1461](../cl1461_flight_credit/README.md) deadlines the first tape originally produced +121 and +236 mm/s. Across the new arms this became +1.7 to +4.2 and −121 to −74 mm/s at the historical point offsets. Across all 16 tape and assembly combinations, **zero** cleared 50 mm/s at either historical time or on the immediately following solver step. Disabling both blade flex and reversal disturbances still gave zero. Within the following 100 ms nine first and eight second probes exceeded the threshold. This does not establish a fixed delay correction. Those later movements include later writes.

For the timing comparison, historical tick zero is release. Start from each CL1434 opening's settled prefix and set its local time origin to that same zero. Relate changes to each arm's held target and omit the old sub-count alignment at tick zero. Apply each even-tick change at its original 30 Hz exchange. Retain the current actuator's .21-exchange write timing, .96-exchange pitch knot, gains, reversal waveform and ongoing flex state. Do not shift writes to compensate latency. The old recorder timestamps the end of a 480 Hz solve, so subtract 1/480 s to recover the pre-contact pose. Use the last completed modern substep at that time, at most 1/600 s earlier, and check the next substep separately. Evaluate speed at the old ball-center offset relative to the moving face, along the new normal. The motion probe reproduced all 32 CL1434 first lift values within 3.2 × 10⁻¹⁴ m/s. Changing the grip, resting position and motor response together prevents attribution to one actuator coefficient.

These are diagnostic branches. The pitch loop receives new encoders but subsequent optical inputs, other actions and stopping decisions remain archived, including when initial x spin changes. The second test has no ball. The results isolate a major mismatch in motion response under simulated body changes and initial preparation. Test a delay-aware inverse with the same signed drive before extrapolating older success to current arms.

Run `python -m scripts.continual.cl1464_forks`, then `python -m scripts.continual.cl1464_deadlines`, then `python -m pytest -q tests/test_cl1464_signed.py tests/test_cl1464_deadlines.py`. CPU 13.58 and 1.94 s for saved runs. Seven tests passed.
