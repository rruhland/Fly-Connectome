# Did the wrist camera show anything newer?

The [offline reader](wrist-clock.zip) reports the **host timestamps** of wrist ball detections when a side ball detection was missing. It cannot establish when light reached each camera, which ball was in view or whether a release occurred. A later stamp can describe an older image. Keep independent stops and limits unchanged.

The reader uses Python 3.10 or newer and its standard library. Use existing non-demo Ready v3 numeric records with recorded activation, survey and paired camera fields. Unzip the package and run the simulated example from that folder. On Windows replace `python3` with `py -3`.

```sh
python3 -I -B review.pyz simulated.json
```

The example has two missing side detections. At 66.7 ms after activation the wrist stamp is 33.9 ms later than the previous visible side stamp. If the wrist exposure was 16 ms older relative to its stamp than the side exposure, the lead would shrink to 17.9 ms. More than 33.9 ms extra age reverses the order. The 16 and 32 ms comparisons are illustrations. Neither is a measured latency or a guaranteed bound.

To check a saved drop or a folder of saved drops locally, supply its path. No additional recording is needed. There is no camera, device, network or motor interface. Files stay local. The optional JSON output contains relative times.

```sh
python3 -I -B review.pyz "/path/to/drop.json"
python3 -I -B review.pyz "/path/to/runs/ready/drops" --json
```

* Each row corresponds to a recorded side sample at or after activation with no side ball mark. A missed frame absent from the file cannot appear here. Several rows can share one read time.
* A lead requires a measured wrist mark with a distinct stamp and a visible side mark from a strictly earlier read. A missing or repeated observation remains ungraded. The JSON field `wrist_age_ms` is time from host stamp to read, excluding unknown sensor latency. A positive lead alone says nothing about detection quality.
* Folder results follow filename order, with one entry per top-level JSON file. Unsupported, unreadable or oversized records over 32 MiB and direct symbolic links are skipped. Exit status 1 means a file was skipped or none were selected. No absent value is filled with an estimate.

This audit was tested on simulated numeric records only. It cannot run the color streak test from a numeric log. The public Desk 65 extracts lack independent wrist timestamps and coordinates.
