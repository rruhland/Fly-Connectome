# Review a saved Ready drop on your own computer

Use this after a session to check whether unusually large ball detections
interrupted phase tracking while the arm still received positions. The
reader also looks for a possible rise on the next two observations.
It cannot confirm that the cameras saw the same ball, that contact took
place, that a movement was safe or that the arm could have recovered.

## Try the examples first

Extract the ZIP and open a terminal in its folder. Use Python 3.10 or newer.
The reader needs only the standard library. It reads local JSON files and
prints to the terminal. It has no connection to Ready, a camera, the arm
or a network. No Git checkout or new recording is needed.

On Windows use PowerShell.

```powershell
py -3 -I -B ready_phase_audit.py examples
```

On macOS or Linux use a terminal.

```sh
python3 -I -B ready_phase_audit.py examples
```

Expect three synthetic size interruptions. In the first, two cameras
show a possible rise at about 167 ms. In the second, two table frames
share a wrist image. In the third, the recorded control loop held its
last target. Both of those results should be inconclusive.

## Review your saved numbers

Replace `examples` with a single existing Ready v3 desk JSON file or
the directory containing the numbered drop files. For example, on Windows
the command below uses a folder under the current directory.

```powershell
py -3 -I -B ready_phase_audit.py "runs\ready\drops"
```

Add `--json` for the measurements and timing comparisons. Files stay local.
Keep the terminal output private too. A folder is scanned once in filename
order, using only numbered JSON files directly inside it. A single file
can have any name. Results are numbered and omit filenames, absolute
timestamps and raw images. Symlinks and files over 32 MiB are skipped.
An exit code of 1 means no file was reviewed.

## What the numbers mean

- **Early** covers reads in the first 150 ms after recorded activation.
  A size interruption begins when the side ball radius is at least 1.45
  times the recovered scale. This clears a separate observer on Reactive 8.
  The first position alone cannot establish scale. A count of zero can
  reflect missing measurements.
- **Flight checks** summarize completed feedback polls from the interruption
  through the second following mark. `table` means a recent reconstructed
  position was available with no logged fallback or hold. It does not say
  a motor write occurred. Unknown or interrupted evidence prevents a
  positive report.
- **Opposed signs** means the long vertical slope disagreed with the slope
  from the most recent large mark. The ball may have turned, or a measurement
  may be wrong. Read time tells when information arrived. The preceding
  mark's age is shown at two polls. Camera exposure happened before the
  host stamp and its delay is unknown.
- **Possible rise** requires normal side size, upward image movement and
  increased separation from the face, together with fresh, separately
  timed wrist motion. This flag also passed many substituted measurements
  in simulation. **Never use it as permission to move.**
- **Logged phase actions** are recorded software decisions. Unavailable
  means the relevant receipt was absent. A skipped file can lack a
  completed activation, the required desk fields or consistent timing.

Use the original non-demo numeric records with samples, centers, the
resting blade survey, exchanges and wrist timing. Cropped videos and the
public Desk 65 CSV files omit required evidence. Do not fill in missing
values. No device, camera or controller adjustments follow from this check.
