# CL1302 · Paddle compliance looks like camera delay

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/lag_split.py) · [Results](results.json)

**Mean apparent delay error fell from 29.13 ms to .97 ms after removing only deflection from the optical projection.** The original simulator contacts and issued commands remain unchanged. Replay CL1293 online on the host, verify archived contacts, and average the projected paddle center over the same 11 exposure samples. Retain the same missing marks. Compare against the CL1301 estimate using the actual detector.

| Available coordinate | Mean signed error, ms | Mean absolute error, ms |
|---|---:|---:|
| Original detection | +29.17 | 29.17 |
| Geometric center with flex | +29.13 | 29.13 |
| Geometric center at the rigid mount | +.63 | .97 |

30 of 32 common measurements. No activation on 129304 and too little movement history on 129310. Mean signed rigid errors by room were +1.00, +.71, +1.13 and −.25 ms. The projection experiment uses simulator state solely for diagnosis. An actual visible gripper reference would need independent detection and camera geometry checks. The measured bias is specific to these dynamics. Do not subtract 29 ms on the real arm or apply the paddle delay directly to ball images.

Run `python -m scripts.continual.lag_split`. Worker CPU 11.69 s.
