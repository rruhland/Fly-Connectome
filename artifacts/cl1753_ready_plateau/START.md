# How far did the blade appear to move during a pause?

Use this offline reader on existing, non-demo Ready v3 drop files. It looks
for a pause **inside the recorded attempt** after motion has begun. Ready
ends this recording before its separate return. It cannot show how the arm
settles after the final stop or on the way back to Ready.

Keep your recordings local. This reader requires Python 3.10 or newer.
It reads numeric JSON and prints a report. It has no device, network or
motor access and writes no files. No new drops or hardware are needed.

## Try the examples

Unzip the kit. In that folder run the commands below. On Windows replace
`python3` with `py -3` if needed.

```sh
python3 -I -B ready_plateau.py example.json
python3 -I -B ready_plateau.py simulated.json
```

The constructed example moves up 4 mm and back in the image. The second
uses five visible centers over 128 ms in a simulated attempt. Its equal
readings show about 3.19 mm of vertical range.

## Inspect saved attempts

```sh
python3 -I -B ready_plateau.py "/path/to/runs/ready/drops"
python3 -I -B ready_plateau.py "/path/to/drop.json" --json
```

The usual folder is `runs/ready/drops` under the Ready working directory.
A folder is read in filename order, top level only. Reports use row numbers
and times relative to recorded activation. Unsupported, malformed or
unreadable files are skipped with exit code 1. Direct symbolic links and
files over 32 MB are skipped.

## Read the report

- **Equal** requires matching encoder values on all five arm axes under
  an unchanged target. **Within one count** permits up to 0.088° per
  axis across the whole interval. It may cover a different part of the
  movement. The two results can use the same observations.
- **0–100 ms age** keeps images that fit within the pause for that assumed
  range of delays before the recorded camera stamp. Shorter assumptions
  are shown to reveal timing sensitivity. They can include images taken
  while the arm was still moving. Use the first line for review.
- **Vertical range** is the difference between the highest and lowest
  visible table-camera centers in the longest supported span. Heights
  start at zero with image up positive. The approximate conversion assumes
  a 76 mm blade radius. **Return** measures the largest excursion beyond
  the first and last heights. A nonzero result may be noise.
- **Minimum omitting one mark** shows how much range survives removal
  of any single sighting. **Allowing ±0.5 px** subtracts a pixel from the
  range before converting units. This tests an assumption about noise.
- **Registration change** is how far the saved camera mapping moved
  one reference point from the first selected frame. Missing registration
  is shown as a dash. An unchanged mapping can coexist with camera motion.
  The JSON output includes relative stamps and heights for longer traces.

Use only with a fixed table camera. A moving camera, tracking errors,
exposure blur or changes in viewing angle can imitate or hide movement.
A small result, a dash or insufficient matching images cannot establish
stillness. The reader has been tested on simulated observations. Real
measurement accuracy is unknown. It gives no clearance or motor advice.
