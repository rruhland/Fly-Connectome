# Ready feedback replay with earlier encoder samples

Use Python 3.10 or later. Extract the ZIP, open a terminal in the extracted folder and try the two simulated drops first.

```sh
python ready_history.py example
```

The two example forecasts should be about 266 and 299 milliseconds. The rebound estimate carried into the second example should be about .567, up from .55.

## Replay your existing records

Use the original numeric Ready v3 JSON drop files, in timestamp filename order, from one session with one setup. Keep these files local. The script reads a folder without modifying it or accessing any device. It starts fresh each time, carries experience across that folder and saves nothing.

```sh
python ready_history.py "/path/to/runs/ready/drops"
```

- **Prior** is the apparent rebound strength estimated before this drop. The initial .55 is a hypothesis for short rebounds.
- **Arrival** is the predicted time in milliseconds from activation to a possible second paddle encounter. A dash means no usable forecast. The default exposure age is 40 ms. If independently measured, an age between 20 and 80 ms can be supplied with `--delay-ms`.
- **Short proposals** counts times the short-flight component could contribute on the *recorded* history. It may have only partial weight or defer to another component. It cannot play on its own.
- **Lesson** estimates the rebound from a later trajectory and encoder readings. A dash means no lesson was available. Missing evidence leaves memory unchanged.

Use `--json` for the per-reading diagnostic. The three values in `delta` are relative shoulder, elbow and wrist pitch changes in encoder counts from a single expert, before blending and absolute limits. Do not send these values to motors. The tool has no actuator interface, pan or roll control, safety checks or authorization to move. It uses logged references at each step. The recorded next image is the result of the original action.

Needed fields include the timestamp of activation, a resting blade survey, side and wrist detections with wrist availability times, measured joints and continuous previous and issued references. Inactive records yield no motion proposal. The first five consecutive close, jointly visible observations set image scale. The fixed camera uses landscape 640 by 480 coordinates and the wrist uses portrait 480 by 640. Demo files, clips and summary CSV exports cannot supply this input. A recording interruption or incompatible logger can prevent replay.

Validated with simulated numeric records following the Ready schema. Actual user drop JSON files were unavailable for this research. This tool cannot verify physical success or readiness to move.

The reader now keeps the final 250 ms of encoder samples before activation. If the first inferred crossing lacks a nearby joint reading on both sides, the reader explains why it skipped the lesson. A later bounce cannot replace a skipped first lesson. There is no requirement to record a new motion or to change the hardware settings.
