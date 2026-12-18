# CL489 · From registered images through the table-trained motor

[Plan](PROTOCOL.md) · [Offline program](../../scripts/continual/shadow.py) · [Grader](../../scripts/continual/shadow_score.py) · [Scores](results.json) · [Tests](../../tests/test_shadow_control.py)

Reprocess the two local [CL466](../cl466_staggered_preflight/README.md) RGB recordings on a simulated 60 Hz clock. Use only images, registrations and joint observations. Derive velocity using successive timestamps separated by 25–42 ms. Expired and missing detections interrupt differencing. The limited [CL460](../cl460_six_seconds/README.md) motor uses a 30 Hz read/write interface. The initial simulated reference has fractional counts. Check the supplied frames against the archived image hashes. The original ball observations, command tapes and hidden state are excluded from the policy.

| Source of timing | Center packets | Changed packets | Center differing writes | Changed differing writes |
|---|---:|---:|---:|---:|
| Zero detection cost | 114 | 94 | 0 | 0 |
| Measured cost and 0–10 ms jitter | 79 | 63 | 64 | 28 |
| Jitter, missing frames and stalls | 45 | 33 | 63 | 25 |
| Blackout after 200 ms | 5 | 5 | 61 | 24 |

**Exact nominal reissue, failed blackout test.** Every one of 429 motor calls matched under the ideal schedule. When images stopped, the changed configuration still moved a setpoint 100 ms after cutoff. The motor can continue a prior movement. One center motor call also took 24.7 ms during the ideal-vision run. Timings vary under concurrent simulations. Disk access, decoding and calibration are excluded. Altered commands are hypothetical because body and video feedback stay fixed. No new trajectory or safety result follows.

## Local rehearsal files

Use a private folder outside the checkout. Keep every raw file local. This format models a fixed 60 Hz clock and synchronized timestamps in nanoseconds. Independent unregistered consumer cameras need timing and calibration work first. Never substitute estimated arrival times for measured exposure times in a physical test.

- `frames.json` is an ordered array. Each entry gives `file` (local basename for uint8 NPY with shape [2,480,640,3], outside then wrist RGB), `outside_ns`, `wrist_ns`, `encoder_ns` for wrist registration, and `ready_ns` when registration and the frames are available. Include `outside` and `wrist` pinhole objects as in [CL484](../cl484_metric_face/README.md). The later scheduling test CL492 also needs the two individual image availability times.
- `control.json` holds integer `start_ns`, integer `ticks` and `encoders`. Include one entry for each even control tick from zero, with `sample_ns`, `ready_ns` and `q`, five joint angles in radians in model order and coordinates. Timestamps must share the exposure clock. No reading may be in the future or older than 17 ms. The cadence and coordinate conversion must already be known.

For a recorded file use [the expiry-aware version](../cl491_encoder_start/README.md). The original `python -m scripts.continual.shadow /path/recording` counts proposed movements through gaps for diagnosis. No CLI connects to devices or exports commands. For the two synthetic recordings use `python -m scripts.continual.shadow_score /path/center /path/changed` with CL466 data. The scorer reconstructs the encoder timeline from CL460. Primary, 7.49 CPU seconds.
