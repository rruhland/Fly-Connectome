# Which side measurements went missing?

Use this offline reader on an **existing non-demo Ready v3 JSON record** with a
fixed upright side camera. It reads numbers locally. There is no camera,
network, robot or settings interface. Keep the records private. No additional
recording is needed.

Unzip [side-search.zip](side-search.zip) and try the simulated example from
its folder with Python 3.10 or newer. On Windows use `py -3` in place of
`python3`. No other packages are required.

```sh
python3 -I -B review.pyz simulated.json
python3 -I -B review.pyz "/path/to/existing/drop.json"
python3 -I -B review.pyz "/path/to/runs/ready/drops" --json
```

The example has two missing marks, 66.7 and 100.0 ms after activation.
Both are labeled “descent” and “within test”. **Only one was a detector
failure.** The simulation deliberately hid the first detection. Numeric
records alone cannot tell these causes apart.

## Read the report

* Each result covers side samples at and after activation up to 850 ms,
  including several samples that may have arrived on the same read. A frame
  missing from the file cannot be counted. “Missing” means no side ball
  detection is recorded. “Large” means at least 1.45 times the reference
  radius, enough to fail one historical phase check.
* The reference is the median of the first five detected ball radii in
  the 900 ms before activation. If unavailable, the reader gives counts only.
  If their centers span at least .18 of a radius on either axis, it flags a
  moving reference. Even a steady image can have the wrong scale.
* “Within test” checks only the timing assumptions used in one simulation.
  The read must be after activation and at least 9 ms after the side stamp.
  Exposure age, processing time, expiry and the actual state of the motor
  are unknown to this reader.
* “Descent” means the two previous measured centers moved downward more
  than .35 reference radii, 12–85 ms apart, with the last stamp no more
  than 115 ms old at the current stamp. One check keeps all previous marks,
  another excludes earlier large ones. A large mark's parenthesized distance
  compares its measured center with a forecast in reference radii under
  gravity at 20 mm per radius. No distance is supplied for a missing mark.
* “Repeated radius” means exact equality with the last visible measurement.
  Some existing tracker paths reuse an earlier radius when the center moves.
  Equality alone cannot determine which path ran.

The report cannot test the pixels, recover a detection, identify a real ball
or verify a bounce. It gives no permission for motion or change to any check.
It was tested on simulated exports. Public Desk 65 extracts lack the absolute
center coordinates needed by this tool.

A folder is processed in top-level JSON filename order. The output omits
paths, absolute clocks, coordinates and joint readings. Unsupported files,
direct symbolic links and files larger than 32 MiB are skipped. An empty
selection or skipped file gives exit status 1.
