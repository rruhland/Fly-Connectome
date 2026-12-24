# CL752 · Two simulated flights reached 48 and 44 active hits

[48-hit replay](bounce-48.mp4) · [Protocol](PROTOCOL.md) · [Extensions and verification](../../scripts/continual/finish_repeat.py) · [Video generator](../../scripts/continual/shaft_movie.py) · [Results](results.json)

Both [CL751](../cl751_shaft_repeat/README.md) trajectories still open at 12 seconds ended at the edge by 18 seconds. The first passive rebound earns zero. Every subsequent impact in both runs had upward surface speed over 50 mm/s and rise ≥45 mm. **The two longest runs used a rigid blade, and neither returned near Ready.** The camera streams are simulated. The displayed hits, heights and radial distances are evaluator measurements isolated from the controller.

| Release and control | Active impacts | Time of first and last active hit | Minimum speed | Rise range | Median rise | Within 140–180 mm |
|---|---:|---:|---:|---:|---:|---:|
| 75109 center | 2–49 | .548–17.068 s | 107.8 mm/s | 135–162 mm | 150.9 mm | 46/48 |
| 75121 drift | 2–45 | .527–14.565 s | 89.1 mm/s | 98–150 mm | 129.1 mm | 11/44 |

Both used the ordinary rolled cameras and one recorded settling disturbance after a shoulder hold or reversal. Center used normal actuator order with the original disturbance direction. Drift used swapped response with the opposite sign. At least one joint used the maximum eight-count step on 142/521 and 338/445 changed writes respectively. The measured joints continued another 1.41° and 2.26° in aggregate after command expiry. This single perturbation per trajectory cannot establish how a real arm will settle after repeated changes of direction.

## All 24 releases per comparison through loss or settling

| Motor | Median best run | Best | ≥4 / ≥8 | Zero active | Total active | Within 140–180 mm | Edge / settled | Near ready |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 1 | 7 | 6 / 0 | 6 | 50 | 11 | 11 / 13 | 6 |
| Corrected drift | 1 | 44 | 6 / 4 | 7 | 107 | 36 | 10 / 14 | 5 |
| Drift and position | 2 | 48 | 5 / 4 | 6 | 130 | 74 | 8 / 16 | 9 |

Center gained 23 total contacts over drift. Removing release 75109 leaves a deficit of 12. The gain over original is 80 and stays at 38 after removing 75109. The [12-second decision](../cl751_shaft_repeat/README.md) stands. Neither direct controller qualifies for promotion. No new fitting, transfer claim, table test or physical evidence.

## Verification

Preserve all 70 already terminal records. For the other two, start from the same initial conditions, extend through 60 seconds including the held reference after expiry and compare the full 12-second prefix. Check every earlier read, action, delivered mark and contact, allowing the last rise to finish. Hash the original archives and the two new tails. An independent check by first_strike_uncertainty reconstructed 1,005 camera packets from saved detections and reissued all 3,632 action vectors across the two runs. Measured angles, impacts, heights and terminal states matched.

The movie additionally regenerates both simulated MJPG streams on 75109 through the stop, checks extracted marks and replays commands through collision. The screens show the last delivered images, with the portrait view reduced for display. The detector also uses the existing fitted apparent-size correction. The bottom traces show three measured angles relative to Ready. Watch the growing off-center impact distance despite regular height.

Use the [CL751 environment](../cl751_shaft_repeat/README.md) and its original archives. Rendering also uses Pillow, DejaVu Sans and FFmpeg with libx264. Extensions and checks took about 57.04 Python CPU seconds excluding Node and video.

```sh
python -m scripts.continual.finish_repeat
python -m scripts.continual.shaft_movie
python -m pytest -q tests/test_finish_repeat.py
```
