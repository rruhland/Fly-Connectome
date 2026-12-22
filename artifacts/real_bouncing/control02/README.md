# Control 02 · Sensing delay and rate

Run `python -m scripts.bouncing.time_score` under the
[Control 01 environment](../control01/README.md).
The [design](PROTOCOL.md) keeps motor rate and wrist fitting fixed.
[Full records](nominal.json) include optical projection counts and stops.

| Camera and delivery | Treatment | Per-seed flights | Total | First 1.5 s | Height MAE (mm) | At cap |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 30 Hz, 50 ms | Original | 16, 16, 17, 16 | 65 | 12 | 25.0 | 4 |
| 20 Hz, 50 ms | Hold | 8, 6, 9, 8 | 31 | 13 | 56.4 | 0 |
| 20 Hz, 50 ms | Arc | 14, 8, 16, 14 | 52 | 12 | 36.9 | 3 |
| 20 Hz, 83 ms | Hold | 3, 7, 6, 4 | 20 | 13 | 57.1 | 0 |
| 20 Hz, 83 ms | Arc | 5, 6, 10, 6 | 27 | 15 | 49.9 | 0 |

Arc beats holding at both delays with one lost flight on 7202 at 83 ms.
Only the 50 ms arc retains at least half the 30 Hz score among the reduced
cadence conditions. This is a stress test of the CL694 input clock. The
adapter projects recent detections to that clock and CL694 consumes those
packets as usual. Its optical memory therefore sees interpolated or held
inputs. The causal projector itself only fits on measurements. Real sensor
rates, USB delay, rolling shutter, joint timing, one-frame losses and the
cost of waiting for the other camera need separate measurements.
