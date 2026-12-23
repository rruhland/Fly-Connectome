# Vision 14 · Camera motion and accumulated motor experience

Test an offset table camera pivot with roll during a drop. In addition to
the Vision 13 sweep, rotate about the optical axis by +6, +8, −6 and −8
degrees. Keep a local point (8, −10, 15) cm fixed as the camera turns.
Start at 400 ms with the original durations, wrist skew and color changes.
Use paired ball rays to estimate the remaining roll around the direction
to the blade. The wrist mount is fixed. Only the evaluator sees simulator
positions, camera transform, timing of the change and scores.

Development 473–476 includes pure turns and still views. On held 18401–4,
18501–4 and 18601–4 compare PIVOT against SWEEP, PAN, PIVOT with frozen
and cold motor, and unmodified CL694. For each release measure mean 3D
error on matched SWEEP stereo observations from turn onset using both
estimates. Require at least 10% lower error averaged over releases and
positive improvement without the best gain. For practice require higher
total and post-turn rises than SWEEP after removing the largest gain,
no aggregate loss of target-band rises or two-rise recoveries and exact
stationary preservation on development. Check early scores, individual
losses, change times and sensitivity to physics.

Repeat at the final view on different seeds (+10000) with saved PIVOT
motor state reloaded from disk, a fresh PIVOT table prior and fresh SWEEP.
Keep the optical fit local to each attempt. Also accumulate motor updates
across the four distinct moving-camera drops of each held panel in order,
saving and reopening after each. Compare releases two to four against the
same starting table prior reset every time. No conclusion about persistent
improvement from more saved updates alone.

## Independent repeat after the first panel set

Repeat the 12 moving drops at 18701–4, 18801–4 and 18901–4. Compare fresh
SWEEP and PIVOT again with frozen and cold PIVOT. Rehearse the actual
quarter-second checkpoint path for accumulating PAN, SWEEP and PIVOT.
Reload after every drop and verify every learned array, counter and
commit sequence. Check first-drop equivalence and subsequent differences.
Report persistence separately from camera adaptation. Require improvement
under both starts across both series before offering a practice option,
including the criteria above. Do not pool away a failed replication.
