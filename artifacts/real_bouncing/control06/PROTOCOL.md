# Control 06 · Use the fitted paddle normal for the table motor

Compare the Body 06 estimate with unchanged TT1065, wrong-signed correction,
and a vertical normal assumed from the first posture alone. This last
comparison is critical because the initial wrist counterturn in Body 06
could allow a successful shortcut. No post-hoc bias subtraction. Correct
only if the estimated absolute change is above 10°, since small estimates
are within the coarse error range. Use the unchanged arm map for camera
registration and the same optical pipeline as Control 05. Update only
the player's face and the local joint derivative before the first action.
Keep learned center coordinates and gripper commands unchanged.

Run four new drops each at unchanged and ±40° mounts, with fresh calibration
movements, changed fixed camera and color switches. First seed 10101,
10201 and 10301 respectively. Compare qualified 6 s rises and rise error.
Use the Goal controller with motor frozen for the principal mount
comparison given Control 05. Also run CL694 unmodified, corrected Goal with
motor updates, and corrected cold inverse with the same Goal cues. Report
per-seed deltas and first changes. Require aggregate gains over unchanged
and wrong on each changed mount, retained after dropping the best seed.
Report whether the visual estimate beats the level shortcut separately.
Do not promote controller changes automatically from this screen.
