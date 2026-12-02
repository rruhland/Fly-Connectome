# TT302 · Reconstructing the ordinary stereo evidence for missed contacts

**The original 30 Hz camera stream recovered the signed departure on all five genuinely contacted ordinary misses.** The two backward losses remained backward in the optical fit. On 22 truly untouched offers the same reader found 19 visible through-flights and left three uncertain, with no false deflections. Every chosen first paid control was recognized. This resolves the observed failure-sensing question on these games, not the shortage of independent motor contrasts.

TT299 found five genuinely contacted failures among all 27 misses in 29 ordinary TT273 practice points, but the stock game tape did not archive their camera centroids. TT302 reissues the recorded actions for all 29 points and the archived before/after tapes for two known exact incoming roots, 10756 and 11352. It adds no new releases, motor decisions, collision probes, candidate searches, or training. A fixed control is the first actual paid offer on each practice launch, selected before reading its reconstructed images. Launches with no paid control stay in the inventory. [Immutable replay docket and optics hashes](protocol.json)

## What counts as original observation parity

The replay restores the same TT273 opponent, measured initialization, camera pair, 384 × 288 raster, TT54 packed context and original frozen optics. It calls the original perception at every physical control from launch. Only even ticks make the original synchronized exposure. An identity tap records the actual returned orange-component sightings and passes them through unchanged. The tape includes the selected centers, sizes, clipping flags and a combined hash of the newly produced RGB. The contact observation below triangulates the original selected components, not a second injected camera or a true simulated point.

Every replay must match all original referee events, native score and placements through the whole point. We explicitly compare p=(x,y,z) and the engine bounce flag at every saved original search clock. Where already stored TT292 or TT295 public packets match the same actual root tape, we also compare the full six-component estimate and report any differences. The original whole-game archives did not store full pixel hashes or full per-tick state. Reconstructing the original sensor path and matching saved values does not authenticate every historical pixel.

All 33 replays passed exact native parity across 21,879 original controls and 10,948 synchronized stereo exposures. All 953 archived search positions and bounce flags matched. TT292's independent 10756 sensor packets match all 99 available six-vectors and all 14 absent estimates over 113 shared clocks. On the TT295 stock replay of the same paid 10756 branch, all 428 per-tick estimates, 43 abstentions and 471 encoder packets match. The packed Mesa renderer was active without fallback on every replay. No old pixel file exists for a pixelwise historical test. [All per-replay sensor and event receipts](results.json) · [Extra optical and encoder parity](sensor-support.json)

## How contact is read without a native contact label

A public inward observation starts an episode. A visibly outward or far-side trajectory rearms detection. The fixed new reader tests short pre- and post-event arcs using fresh two-camera centroids and the encoder-derived moving blade. It admits two persistent optical innovations only when the arcs meet near that blade. It keeps the range of outgoing vectors across plausible event clocks, including backward and sideways departures. An observed unbroken track is reported separately. Missing pixels are not filled by a stale track or called an unchanged departure. A prior, narrower TT277 reader is reported as a sensitivity check. Neither fit uses the true contact time, ball coordinate, payoff, opponent aim, or later motor action. Native observations attach grades only after purely optical fitting has ended. [Earlier sparse observer](../tt277_signed_echo/README.md)

The experiment tests observability and separates output error from sample sparsity. It cannot establish an action derivative from one paid-versus-failed pair per root, even if both outgoing effects can be recovered. It does not fit a motor inverse or use these known results to select a held point.

## Ordinary practice results

All 29 complete practice replays match the actual events, placements and score. All 828 recorded search-time position vectors and bounce flags match exactly. The 19 preassigned first paid controls all produced a correctly timed deflection label. Ten launches lacked a paid control and were not replaced.

| Five ordinary touched failures | Stereo outgoing vx / vy / vz (m/s) | Native check vx / vy / vz (m/s) | Vector error (m/s) |
| --- | --- | --- | ---: |
| 15348 | −.055 / −2.749 / −1.636 | −.064 / −2.696 / −1.660 | .059 |
| 5169 | +1.215 / −3.800 / −.525 | +1.229 / −3.812 / −.563 | .042 |
| 5442 | +3.097 / +3.638 / +.058 | +3.076 / +3.588 / +.006 | .075 |
| 5808 | −1.984 / +3.714 / −.822 | −2.009 / +3.826 / −.926 | .155 |
| 8815 | +1.170 / +.736 / −3.142 | +1.153 / +.717 / −3.223 | .084 |

The five misses have only `[2, 2, 12, 2, 4]` usable stereo clocks before the next physical event, compared with `[9, 9, 14, 3, 7]` scheduled clocks. The two backward efforts still have a signed measured negative longitudinal speed. Weak positive motion on 8815 is also recovered, even though the ordinary accepted state estimator does not admit a sub-.9 m/s longitudinal state as a playable track. Median vector error was .075 m/s for failed contacts and .072 m/s for the 19 paid controls. Median label availability was 90 and 115 ms after actual separation, respectively. This is delayed credit evidence for future play. The TT277 scout-specific reader is much less supported at these different actual optical onset and contact depths. It found no failed contact and only one paid control on the same exposure packets. [All fitted episodes, parity and failure counts](results.json) · [Actual postcontact sensor support and timing](sensor-support.json)

## Two real matched movements

On the same 11352 core opening, the optical reader measures **−.565 m/s** later-minus-earlier vertical departure, native **−.583 m/s**. Its vertical onset-sensitivity bands are separated. Lateral change is small and forward bands overlap. This is a real observation of why a stock return was lost, not identification of a single responsible command or a general correction.

On 10756 the paid arm is optically confirmed, but the failed arm's shallow backwards deflection stays censored despite five usable post-separation images. Visibility alone does not qualify a joint effect. No rules were relaxed after this known miss and no interval was filled with the native result. Thus only one of the two exact natural root contrasts qualifies for learning. The next useful addition is a timestamped tap of the existing actor-selected observations during a future ordinary course. This can test independent excitation and action-effect transfer while keeping the decoder, camera rate, motor bank and legal reward unchanged. Another direct inverse fit on the two known roots is not warranted. [Exact paired contrast receipts](results.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt302_original_stereo_replay capture
python -m scripts.experimental.tt302_original_stereo_replay report
python -m scripts.experimental.tt302_stereo_report
python -m pytest -q tests/test_tt302_original_stereo_replay.py
```
