# Inspect a saved Ready drop

Check what the cameras measured during a recorded drop. You can do this on a computer without the arm, cameras, repository or extra packages. The script reads numeric Ready v3 JSON locally and prints a report. It never writes to the drops folder, sends data or connects to motors.

## Try it

Unzip the kit. In that folder run the following with Python 3.10 or newer. On Windows use `py -3` in place of `python3` if needed.

```sh
python3 -I -B ready_optical_check.py example.json
```

The simulated example should show −86.35 mm/s drift, 0.68° apparent gravity and −0.68° blade minus gravity. It repeats a single measured ellipse to exercise the outline calculation.

## Check existing recordings

Pass one saved drop or its containing folder. The default folder in the surveyed Ready code is `runs/ready/drops` relative to where Ready was launched. Some sessions use a different root. Use the path to an existing file or folder on your computer.

```sh
python3 -I -B ready_optical_check.py "/path/to/runs/ready/drops"
python3 -I -B ready_optical_check.py "/path/to/drop.json" --json
```

The script reads only JSON files at the top level of a supplied folder, sorted by filename. It reports by number so filenames and absolute timestamps stay out of the report. It treats each drop separately. A skipped file produces exit code 1. A dash or JSON null means the record could be read but that measurement lacked support. The program explains the gap below each row.

## Read the result

- **Drift** compares two sightings of the ball near the same image height on its first visible rebound. Positive means rightward in the saved table image. The approximate scale assumes a 40 mm ball. A timed wrist sighting corroborates the held reference.
- **Gravity** estimates the direction of downward image acceleration. Positive means falling acceleration tilts left from vertical. A moving camera, motion blur or a mistaken track can bias this result. The report lists which visible flights supported it.
- **Blade minus gravity** estimates one apparent tilt component. Positive means the blade slopes down toward image right relative to the inferred horizontal. This needs three consistent stationary table outlines. Older files may lack them.
- **Largest one-mark shift** is the biggest change in gravity after omitting one fitted point with segment boundaries held fixed. A large shift flags a fragile result. A small one does not rule out systematic errors.

A recorded activation does not verify a release or an impact. These estimates cannot establish the grip angle, motor response, contact energy or a safe adjustment. Keep recordings local. No new drops or changes to the arm are needed to inspect existing evidence.
