# CL519 · Use actual timestamps during disconnected camera replay

[Plan](PROTOCOL.md) · [File-only replay](../../scripts/continual/guarded_exposure.py) · [Checks](../../scripts/continual/guarded_exposure_score.py) · [Evidence](results.json) · [Tests](../../tests/test_rebound_authority.py)

Keep [CL495](../cl495_guarded_read/README.md) stereo delivery, encoder precision and expiry. Apply the outside exposure time to each flight fit, retaining fractions of a control tick when exposures leave the regular grid. The timestamp is local to that observation. No hardware interface or command output.

The two independent synthetic CL466 recordings produced identical proposals within each recording for 5, 8 and 12 ms processing with 25–35 ms simulated transport. First movements at tick 10. Minimum optical margin 8.41 ms at the highest fixed processing cost. Overload stopped at tick nine without movement. All 50 simulated outages halted calculation four ticks after cutoff. The measured processing run dropped a late packet on the second recording and stopped at 170 of 192 ticks. Processing measurements vary with CPU contention.

**The regular trace comparison failed.** CL516 logs give the write time, with no measured packet completion time. Assigning completion at the write itself stops all eight at tick eight with zero movement. At 30 Hz the next delivery then arrives exactly 100 ms after the preceding exposure. The expiry rule is inclusive and latches. Keep the stop. [CL520](../cl520_expiry_margin/README.md) checks an explicit earlier readiness assumption. Stopping computation does not stop a physical actuator.

For a local recording use `python -m scripts.continual.guarded_exposure /private/recording` with the [CL495 input](../cl495_guarded_read/README.md). For the study use `python -m scripts.continual.guarded_exposure_score /private/center /private/changed` on the original CL466 captures. Keep raw frames and calibration private. Primary, 6.07 CPU seconds.
