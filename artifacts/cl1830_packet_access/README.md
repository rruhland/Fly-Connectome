# CL1830 · What information survives the size check?

The simulated motor estimates flight from more detections than would satisfy a size check used on the physical arm. The two observers have different jobs. Restricting simulation to the same widths is a way to test reliance on those readings.

| First 150 ms by read | Active / offers | Frames | Centers | Large | Repeated widths | Velocity samples, regular → narrow |
|---|---:|---:|---:|---:|---:|---:|
| [Recorded Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) | 8 / 8 | 39 | 39 | 12 | 3 | unavailable |
| [CL1813](../cl1813_repeat_land/README.md) | 47 / 48 | 232 | 225 | 11 | 0 | 225 → 203 |
| [CL1824 landing](../cl1824_time_play/README.md) | 20 / 20 | 100 | 96 | 7 | 0 | 95 → 81 |

Reconstructed every simulated delivery, including blanks and the existing single-gap observer. The narrow calculation uses the same delivered history before letting movement change. At 18/67 active starts a large mark took out a velocity and its successor. These 36 losses clear the one-quarter screen for [responsive testing](../cl1831_flight_narrow/README.md). The maximum normalized widths were 1.615, 1.656 and 1.489 in row order. No early detected size was below the lower bound. Equal widths can come from a tracker retaining its scale. Their meaning is unresolved.

**The physical observer is separate.** [Reactive 8](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_rebound8.py#L32-L67) clears phase history outside (.65, 1.45) of held radius. The [attempt](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/attempt.py#L365-L387) also gives the measured position to a separate relay and capture path. All 12 large real marks had a reconstructed point and cleared phase retention in the public extract. The [simulated velocity reader](../../scripts/continual/flexible_desk.py) uses (.50, 1.85) with [gap recovery](../../scripts/continual/measured_gap.py). Never infer 36 lost physical observations or an actual arm expiry from this sensitivity.

Main run 1.68 CPU seconds. The pinned physical commit must be available locally. Use OpenCV via the indicated path or its installed equivalent.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/packet_access.py) · [Tests](../../tests/test_packet_access.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.packet_access
.venv/bin/python -m pytest -q tests/test_packet_access.py
```
