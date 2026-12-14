# Frame-derived events on the moving wrist

On three archived table receives, the native RGB detector localized the ball on **48 of 63** frame pairs. A simple event-only polarity locator reached **23 of 63**, including four pairs missed by RGB. All 23 event-only hits came from the lower-rotation half of the pairs within each receive. The locator had zero hits on higher-rotation pairs, including 19 with visible ball pixels. [Registered protocol](protocol.json) · [Per-frame results](results.json)

| Input | Active pixels across pairs | Share of active pixels in ball transition | Event-localizer hits / proposals | RGB hits |
|---|---:|---:|---:|---:|
| Successive native frames | 7.38% | 0.103% | 23 / 62 | 48 |
| Current frame with +15% RGB gain | 88.63% | 0.0087% | 20 / 61 | 48 |
| Gain with median log-change removed | 7.04% | 0.108% | 22 / 62 | 48 |
| Repeated frame | 0% | — | 0 / 0 | — |
| Repeated frame with +15% RGB gain | 99.94% | — | 0 / 0 | — |
| Gained repeat with median log-change removed | 0% | — | 0 / 0 | — |

The ball produced evidence despite the clutter. There were 531 active pixels in the union of the old and new visible ball masks out of 514,396 total native proxy events. At least four such pixels were present on 34 pairs. The polarity locator chooses one 11×11 region with both positive and negative changes. A gain-only repeat generated one polarity, so the locator abstained while nearly the entire frame fired. Median subtraction removed that global nuisance in this controlled digital perturbation. [Benchmark implementation](../../scripts/continual/event_visibility.py)

The lower-rotation group had 23/33 event hits and 29/33 RGB hits. The higher-rotation group had 0/30 and 19/30. The groups were split at each launch's median rotation between exposure times. Ball visibility also differed between groups, which confounds the relationship to wrist rotation. The event-only locator found four frames that RGB missed. Fusion, 3D range, temporal tracking and controller outcomes were outside the screen. [Per-frame results](results.json)

Launches 4722, 7912 and 7694 contributed 21 pairs each between the first rival and learner contacts. All 1,509 archived commands were reissued in the unchanged TT2256 wrist scene, reproducing native events and placements. Sampled ball positions matched the archive. The locator and RGB detector used images alone. Ball masks and rotation graded their performance. The proxy thresholds signed changes in log luma between 30 Hz images. Asynchronous event timing, repeated events within an exposure interval, sensor noise, saturation response and intra-frame motion remain outside this proxy. The +15% gain was applied digitally to the existing RGB frames. [Replay sources and scoring definitions](protocol.json)

From the repository root, with logical CPU 1 available and MuJoCo EGL configured

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 1 .venv/bin/python -m scripts.continual.event_visibility --core 1
taskset -c 1 .venv/bin/python -m pytest -q tests/test_event_visibility.py
```
