# CL1118 · Estimate where the ball will come back from the first camera reading

[Protocol](PROTOCOL.md) · [Streaming estimator](../../scripts/continual/return_spot.py) · [Scorer](../../scripts/continual/return_spot_score.py) · [Results](results.json) · [Tests](../../tests/test_return_spot.py)

At activation, add the mean horizontal shift from earlier drops to the current ball position relative to the paddle. Update once a later image confirms the second visible low. Use held ball radii throughout. Camera timestamps identify the low, while the receipt time determines when the observation can be used. In simulation, when multiple frames arrive together, begin with the first verified frame. On the published record only the activation read is available.

| Later mean absolute error in radii | Count | No shift | First example only | Continue learning |
|---|---:|---:|---:|---:|
| Recorded Desk 65 | 7 | 1.77 | 0.93 | 0.91 |
| CL1096 simulated drift | 22 | 1.76 | 0.81 | 0.69 |
| CL1094 simulated | 28 | 0.61 | 0.63 | 0.65 |

**Setup history helped with pronounced drift.** Further updating gave little extra benefit on the recordings and made errors slightly worse on CL1094. First recorded error was 2.28 radii. Attempt 55 reversed the expected side, missing by 2.61 radii. The camera result alone cannot establish a successful hit. CL1096 had six missed activations out of 32 offers. All eight recorded activations had a usable pair of lows. The number of untriggered real drops is unknown.

## Try the recorded desk without connecting the arm

Run from the repository root with Python 3.10+ and the published real-bouncing commit available locally. The [read-only replay](../../scripts/continual/desk_replay.py) uses only the standard library and the two CSV extracts in [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65).

```sh
python -m scripts.continual.desk_replay
python -m scripts.continual.desk_replay --json
```

To inspect an existing local export, append the folder containing matching `optical.csv` and `readings.csv` files from one session in that schema. Keep IDs and frame order intact. For an optical export alone, use `python -m scripts.continual.return_spot path/to/optical.csv`. The forecast uses only the camera. The arm report is retrospective and never sends commands.

Positive positions point right in the image. The report estimates lift speed by differencing encoder-derived heights over the samples flanking the nearest read at each low. It checks whether all three pitch targets stayed unchanged over those same three samples. A missing neighbor or gap over 55 ms leaves the motion unknown. For attempts 51 and 52, estimated speed changed from +157 and +146 mm/s near the first low to −14 and −12 near the second, with unchanged targets around the second. These are host frame times. Camera delay, arm geometry and flex prevent interpreting these values as physical impact speeds. No movement authorization follows.

Run `python -m scripts.continual.return_spot_score` to regenerate the optical comparison. CPU 0.86 s. [CL1119](../cl1119_spot_control/README.md) tests the predictions in simulated control.
