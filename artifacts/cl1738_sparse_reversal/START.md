# Which way did the first rebound appear to travel?

Review an existing numeric Ready v3 drop on your computer. The program reads locally and prints its report. It needs Python 3.10 or newer. It needs no packages, repository, video, network, camera or arm. No settings change and no new drops are required.

**Use only with a fixed table camera.** If the camera moved or you are unsure, treat the result as inconclusive. Even a small camera shift can produce a wrong direction. This tool has been tested on simulated observations in the public recording format. Its accuracy on real drops is unknown.

## Run it

Unzip the kit. In that folder, first run the included simulation.

```sh
python3 -I -B sparse.pyz example.json
```

Expect −86.0 mm/s, method `reversal`, review `left`. On Windows you can use `py -3` in place of `python3`. Then supply a path to an existing file or folder.

```sh
python3 -I -B sparse.pyz "/path/to/runs/ready/drops"
python3 -I -B sparse.pyz "/path/to/drop.json" --json
```

The usual folder is `runs/ready/drops` relative to where Ready was launched. Yours may differ. The script reads top-level JSON files in filename order. The report gives row numbers without filenames or timestamps. A skipped file sets exit code 1. The Python sources are inside `sparse.pyz`, which is a ZIP archive.

## Read the result

- **Left** and **right** mark recordings worth reviewing for visible sideways motion. Positive means toward image right. A mirrored view reverses these labels. The rough speed assumes a 40 mm ball. The camera may see only part of its motion.
- **No flag** means the recording gives insufficient evidence for a large sideways movement. The number, if present, is the direct estimate before checking its stability. A dash means no estimate. Repeated blanks do not demonstrate a centered bounce.
- **Reversal** uses at least three steady table sightings and six marks spanning a fall and rebound. **Chord** is a fallback using sightings near the same height and a timed wrist reference. Neither establishes a physical impact.
- A flag requires at least 40 mm/s nominal motion and the same direction after four simulated image shifts. The shifts are sensitivity checks. They cannot determine whether the camera actually moved.

Use this to pick out recordings for inspection. The result cannot establish a grip angle, required correction, contact power or safe motor setting.
