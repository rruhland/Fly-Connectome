# CL1958 · Direct feedback through paired moving-camera exposures

On the first 12 quick releases, the strict sensor chain followed by the learned direct motor produced **11 pairs, six triples and three runs reaching four** on simulated JPEG images. With the slower Desk assumptions the same test with the separately practiced motor gave **seven openings and zero pairs**. The shift from a simplified training camera to observed marks matters, especially for recognition time. These are assisted by an unoccluded synthetic held ball. No hands, person, launcher or hardware. The monitors have no authority to enable a physical controller.

[Full simulated camera result](mjpg.json.gz) · [Fast camera result](proxy.json.gz) · [Scorer](../../scripts/continual/field_session_score.py)

## What crossed the boundary

Use the three acquired [CL1956](../cl1956_field_rates/README.md) motors with their corresponding release groups. No motor update, movement demonstration, simulator contact signal, synthetic pre-movement, countdown or teacher in the acting path. Start each attempt in a stationary hold with 400 ms camera warmup. The [CL1954](../cl1954_field_cameras/README.md) rig provides a tabletop and wrist view with distinct host clocks. The wrist moves with the paddle. Public observations include only completed exposures and the latest body readings. Each proposed rate is a five-joint increment in radians, zero for pan and roll. The simulated owner supplies a separate quantized receipt. Subsequent references and rates use that receipt.

The **strict** condition waits for [CL1955](../cl1955_field_vision/README.md) confirmation by both views. **Early** uses a less selective side-camera fall on accepted marks. A carried ball can trigger both, including false responses on all eight archived carries for the earlier single-view detector in CL1955. The early alternative diagnoses cost of lead. Never treat either cue as permission. Learned feedback receives delayed height and speed based on the registered blade radius, the newest accepted side mark at each feedback and the previous such mark. Short gaps retain those inputs. Expired evidence, interrupted timing, reference mismatch, hold or invalid acknowledgment permanently ends proposals. The simulator continues under an unchanged reference to measure settling.

## Every offer counted

For each row, 48 new development drops and 60 reads at 30 Hz. Passive contact alone scores zero. Runs start at physical contact two, requiring upward face velocity above 50 mm/s and 45 mm measured rise through the next impact, expiry or horizon. No powered first contacts. All registrations succeeded. Base uses the common simulated desk registration, shift varies placement, timing, focal lengths and missing frames together. Lead is median ms from activation until first contact on activated drops. Each condition uses the same initial states and camera randomization for both gates.

| Rig and arm | Strict cues | Lead | Strict at least 1 / 2 / 3 / 4 | Early cues | Lead | Early at least 1 / 2 / 3 / 4 |
|---|---:|---:|---:|---:|---:|---:|
| Base quick | 42 | 33 | 40 / 39 / 26 / 13 | 48 | 65 | 48 / 44 / 32 / 12 |
| Base Desk | 39 | 32 | 21 / 0 / 0 / 0 | 48 | 62 | 31 / 2 / 0 / 0 |
| Base mixed | 41 | 30 | 34 / 14 / 4 / 3 | 48 | 62 | 40 / 19 / 4 / 3 |
| Shift quick | 28 | 8 | 28 / 24 / 12 / 4 | 48 | 40 | 48 / 42 / 25 / 9 |
| Shift Desk | 25 | 12 | 15 / 0 / 0 / 0 | 48 | 41 | 27 / 1 / 0 / 0 |
| Shift mixed | 22 | 13 | 19 / 11 / 3 / 1 | 48 | 33 | 38 / 18 / 8 / 4 |

First 12 per base group also run with complete simulated MJPG images, detection and wrist rotation. Paired activations agreed on the exact read or both failed on 71 of 72. Consecutive return counts agreed on 64 of 72. The actual command tapes were equal on just 12 of 72. Replacing the proxy with detected images yielded strict pairs of 11 / 0 / 5 and early pairs of 12 / 2 / 4 for quick / Desk / mixed. The proxy can be used for training but later validation still needs responsive images. Real oversized ball marks, physical camera lag, human hand motion and inconsistent actuator responses remain open.

Base strict motion with 50 mm rise required gave 39 / 0 / 13 pairs. Five-axis measured rapid reversals per second were 12.05 / 1.77 / 6.40 and average measured RMS jerk per speed 471 / 381 / 500 s⁻². Include inactive intervals in both. Mean encoder distance over the first 15 retained exchanges after ending 9.31 / .06 / 7.84 counts. Compare at matched activity before endorsing smoothness. Median per-run p95 simulated proposal and receipt processing was .45 ms with the image pipeline. This excludes sensing, rendering, detection, real bus traffic, independent stop and logging. Fixed 15 ms write acknowledgments and 33 ms reads are simplifications. The observer cannot establish that a hand has let go. These files have no interface to command a device.

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/field_session.py) · [Tests](../../tests/test_field_session.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.field_session_score proxy
.venv/bin/python -m scripts.continual.field_session_score mjpg
.venv/bin/python -m pytest -q tests/test_field_session.py
```
