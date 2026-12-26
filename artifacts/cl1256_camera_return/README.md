# CL1256 · Carrying the adapted camera model back hurt the old skill

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/camera_return.py) · [Results](results.json)

Select [CL1255](../cl1255_camera_future/README.md) predictions after the replay using public frame times and the second visible low confirmed by adjacent marks. These are image landmarks. No physical contact is inferred. Absolute errors in held ball radii, lateral / vertical.

| Desk 65 window | n | Cold | Frozen | Reset per drop | Online |
|---|---:|---:|---:|---:|---:|
| First graded per recording | 8 | .39 / 2.02 | .94 / 1.83 | .94 / 1.83 | .33 / .87 |
| Issued within 250 ms | 42 | .52 / 2.54 | 1.08 / 1.47 | 1.03 / 1.52 | .52 / 1.33 |
| Second visible low | 8 | .44 / 2.85 | .59 / 1.03 | .65 / .89 | .42 / 1.01 |
| Second low after first recording | 7 | .37 / 2.35 | .52 / .99 | .59 / .84 | .32 / .97 |

At the second low, earlier experience helped sideways and gave up vertical accuracy vs reset. Carrying the entire final fit back into each simulated room failed the 10% retention requirement on both axes.

| Simulated revisit | Graded | Original online | Carried | Carried weights with reset precision |
|---|---:|---:|---:|---:|
| First | 78 | .265 / 1.133 | .694 / 1.601 | .498 / 1.475 |
| Later | 707 | .286 / 1.076 | .412 / 1.413 | .299 / 1.171 |

Both alternatives regressed in every scored room on each axis. Three rooms had graded first offers. All four contributed later. Removing accumulated confidence helped subsequent recovery. [CL1257](../cl1257_camera_context/README.md) tests recall without a setup label.

Run `python -m scripts.continual.camera_return`. Python CPU 1.26 s.
