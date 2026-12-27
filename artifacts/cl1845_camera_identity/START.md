# How sensitive was the rise flag to camera timing?

Use this offline reader on **one existing Ready v3 desk JSON** with the
original marks, processing times, position receipts and wrist stamps.
Everything runs locally. There is no connection to the arm. You can use
the two examples without any recordings. The public optical CSV alone
does not contain the wrist centers or individual times.

**For diagnosis only.** A flag cannot identify the ball, establish a
collision, measure stillness or authorize movement. Keep the arm,
camera and safety settings unchanged. The margin describes a model
calculation. It cannot measure your camera delay or calibrate a clock.

## Try an example

1. Extract the ZIP and open a terminal in the folder containing this file.
2. Use Python 3.10 or later. No other packages or installation required.
   Run these commands. Replace `python` with `python3` if needed.

```sh
python -B -E -S review.py --text examples/aligned.json
python -B -E -S review.py --text examples/disagreement.json
```

Both examples are synthetic. Both give the earlier two-view rise flag.
The first uses identical position scales and timestamps by construction.
A shift of about 3.34 ms would reverse the extra check. The second uses
a different wrist path. The vertical mismatch is +2.083 radii and no
timing margin is reported.

3. For a saved numeric file, replace the example path with its path.
   Use quotes around paths containing spaces. No upload or new recording
   is needed. Omit `--text` for the numeric JSON report.

## What the numbers mean

The earlier CL1836 reader looks at two marks after unusually large
detections in the first 150 ms. It checks timing, face and position
availability, relay history and upward changes in both views. This
reader adds a position comparison using the last two observations of
the approach. The check assumes the ball retraces its path in the
gripper image while the camera stays aligned with the face.

* `side_x` and `side_vertical` compare two fitted arcs where the incoming
  gap reaches the nominal 1.3 ball radii. Positive vertical means the
  returning arc sits higher. The separate `intersection` shows the
  apparent meeting point, with time relative to the last incoming mark.
* `wrist_vertical` compares observed side gaps to predictions from wrist
  position using the slope learned on the way down. A positive value
  means the side gap looks larger. All distances use the held side radius.
* `timing.margin_ms` appears only after the prior flag and a discrepancy
  under half a radius on each required axis. It gives the **smallest**
  clock shift in either direction that could invalidate the comparison
  on these same observations. It assumes an unchanged view and delivery.
  In earlier simulation, even a one-radius position substitution could
  pass.
* The JSON `wrist` list reports each mark's age at its consuming read,
  its timestamp minus the side timestamp in ms and any issue. These
  numbers exclude unknown exposure delay.
* Missing, reused or mistimed frames can leave fields unavailable.
  A null field supplies no evidence. An empty event list means no
  qualifying early interruption with known scale. A skipped file did
  not pass the reader's format or timing checks.

Keep private records local. The reader skips symbolic links and files
over 32 MiB. It prints only fixed messages and numeric observations.
