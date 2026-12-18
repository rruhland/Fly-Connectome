# CL441 · A faster dual-camera replay with stale result rejection

[Plan](PROTOCOL.md) · [Components](../../scripts/continual/fast_white.cpp) · [Detection](../../scripts/continual/fast_white.py) · [Score](../../scripts/continual/fast_white_score.py) · [Results](results.json) · [Offline preflight](../../scripts/continual/drop_preflight.py) · [Tests](../../tests/test_camera_replay.py)

The slow stages were finding neutral components and fitting bright silhouettes. Compile the mask and component pass with row runs, connect adjacent runs, and search radial gradients using integer squared distances. Retain original ball selection, perspective correction and stereo logic. Alternating processing order on the same 180 decoded pairs yielded identical positions and view choices. Verified all 177 delivered packets against CL434 within 1e−10. An earlier pixel flood fill prototype took 11.48 and 6.70 ms median with one overrun per case before the row implementation.

| Pair processing time, ms | Median | p99 | Maximum | Over 16.67 ms | Over 33.33 ms |
|---|---:|---:|---:|---:|---:|
| Center original | 20.78 | 26.27 | 32.13 | 55 | 0 |
| Center fast | 3.56 | 4.89 | 5.45 | 0 | 0 |
| Changed left original | 21.81 | 35.06 | 40.98 | 84 | 2 |
| Changed left fast | 3.88 | 17.56 | 93.47 | 1 | 1 |

**Missed the latency gate.** The long call remains unexplained. No hard deadline or hardware claim. The new detector is opt-in and does not affect pinned players. Replay with `python -m scripts.continual.fast_white_score /tmp/drop0 /tmp/drop1` after [CL440](../cl440_camera_replay/README.md). Primary, 4.94 scoring CPU seconds including compilation. Timings vary across runs.

## Recorded camera check with all motor output disabled

Run `python -m scripts.continual.drop_preflight /path/to/recording`. This reads files only. It has no device or command interface. Keep recordings and individual calibration data local. This is a component check, with no physical motion authorized. Use the [real trial checklist](../so101_first_drop/REAL_TRIAL.md) before considering any physical trial.

* Supply a folder with frames.json containing a list of objects, one per proposed pair in delivery order. Each object has integer outside_ns, wrist_ns, encoder_ns and ready_ns fields from a common monotonic clock. These denote exposure time for each camera, time of the joint reading used to register the wrist image, and availability of decoded pixels. Record true capture timestamps where possible. Arrival times alone cannot measure inter-camera skew.
* The file field is a local .npy basename holding two rectified RGB arrays in outside then wrist order, combined shape (2,480,640,3), uint8. Each of the outside and wrist fields is an object with eye (three world coordinates in metres), rotation (3 by 3, rows right, down, forward) and focal (square pixels, principal point 319.5,239.5). Compute the wrist pose at exposure from the calibrated mount and synchronized joint history. The current code expects registered inputs. Raw USB video requires decoding, rectification and registration first.
* Preliminary timing assumptions reject future or repeated image times, pairs more than 4 ms apart, encoder registration more than 17 ms away, and decoded inputs over 50 ms old. On a simulated serial worker, withhold positions older than 66.67 ms after processing, including backlog. Set the result threshold with `--deadline-ms`. These are engineering probes, not validated safety settings. A corrupt file fails the replay. A missing sighting produces no position. This measures availability and does not certify that a detected object is a ball.
* A 93 ms injected stall after 50 ms delivery produced one late result and two expired queued inputs. The next fresh pair was available. A separate run through both CL440 scenes returned 90 available per scene. Individual latency runs do not rule out stalls. The robot still needs a separately validated safe stop on sensing failures and independent limits.
