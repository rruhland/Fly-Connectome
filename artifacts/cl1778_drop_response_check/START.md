# How short was the second rebound?

Use this local reader on **existing, non-demo Ready v3 JSON records only**. It needs a stationary upright table camera with the ball and blade in view. It reads stored numbers. It has no hardware, settings or network interface. Keep the recordings private.

Unzip the package. In its folder run these examples with Python 3.10 or newer. On Windows use `py -3` in place of `python3`.

```sh
python3 -I -B review.pyz simulated.json
python3 -I -B review.pyz missing.json
```

To inspect a saved drop or all top-level JSON files in one folder, give the path directly. The usual location under the Ready working directory is `runs/ready/drops`. Use `--json` for numeric output. Drops appear in filename order and are processed independently.

```sh
python3 -I -B review.pyz "/path/to/drop.json"
python3 -I -B review.pyz "/path/to/runs/ready/drops" --json
```

## Read the result

1. **Check coverage.** The report needs five steady views of a held ball, valid activation marks and two visible low points near the face. The second low needs three previous images and two following ones, each separated by at most 85 ms. A missing mark stays missing. If a reconstructed point field is logged, its value must be present at each used mark. Enlarged detections can still be unreliable. No second low, an unsupported clock or a missing window gives no conclusion.
2. **Check the image offset.** Right of blade center is positive, in held ball radii. The reader flags horizontal projections beyond a nominal 76 mm disk at 20 mm per radius. Even a small measured offset cannot establish a contact or rule out an edge hit.
3. **Read launch as a speed range in mm/s.** The reader fits free flight on each side of the second low, skipping the low itself. It combines host times and equal frame spacing. Both need a compatible fit. A 45 mm ballistic rise requires about 940 mm/s of upward ball speed. An early encounter, camera motion, spin or tracking error can invalidate this model.
4. **Read minimum extra as a conditional lower bound.** It asks how much faster a local blade patch would have to rise, keeping contact time, location and incoming ball unchanged. The calculation grants up to two units of ball speed per unit of blade speed. Zero leaves the answer open. A result above 50 indicates a relatively large shortfall under the stated assumptions. No value guarantees that a change is possible or enough. This is separate from the 50 mm/s absolute blade-speed test sometimes used for scoring.
5. **Compare sensitivities.** Primary assumes a 20 mm held radius and allows 2 mm vertical error at each mark. Wide tests scales of 18, 20 and 22 mm and allows 3 mm. Allowing drift adds a favorable 60 mm/s of apparent vertical motion under the assumed clock. Changing both camera orientation and timing can cause larger errors. In JSON the additional intervals for .46, .62 and .84 assume constant restitution for each separate comparison.

In the simulated example the minimum is about 91 mm/s, falling to about 30 under the wider assumptions with drift. The missing example provides no estimate. The method has been tested on simulated exports only. The public Desk 65 extracts lack the separate ball coordinates needed here.

The reader skips unsupported records, direct symbolic links and files above 32 MB and returns exit code 1 for skipped files or an empty selection. Supported files without usable measurements can return exit code 0. The report omits paths and absolute times. No result identifies the actual material, validates physical contact or recommends a change to motor commands, limits or operation.
