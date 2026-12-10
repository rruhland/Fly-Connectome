# TT539: exact wide culling does not make full dense vision real time

The optional renderer reproduces every pixel, optical packet, command and
physical event, but saves only **0.85% full-loop CPU**. Mean full dense control
remains **22.50 ms**, above the 16.67 ms interval; 91.1% of measured controls
overrun it. The registered speed qualification fails. **Do not enable this
backend in future games on this evidence.** No active benchmark or pinned
original module was changed, and there is no new sensor or performance claim.

| Fixed complete dense point, two repeats per backend | Original | Culled |
|---|---:|---:|
| Mean CPU / control | 22.689 ms | 22.495 ms |
| Mean wall / control | 23.279 ms | 22.709 ms |
| 95th percentile CPU | 25.516 ms | 25.254 ms |
| 95th percentile wall | 26.162 ms | 25.327 ms |
| CPU overruns / 1,370 controls | 1,323 (96.57%) | 1,248 (91.09%) |
| Wall overruns / 1,370 controls | 1,325 (96.72%) | 1,254 (91.53%) |

The four complete points all reproduce **685 signed controls, six legal and
physically answered returns**, with 343 real even stereo captures and 342 real
odd captures. Each parity retains its original trained 30 Hz estimator; together
they supply real 60 Hz stereo. All four retain 286 accepted odd replacements and
56 original-estimate fallbacks. There is no cadence reduction, synthesized
image, hidden position, changed projection, model update or different action.

## Tested mechanism and exactness

TT54 already caches static RGB/depth and uses native Mesa BGRA/depth readback.
TT139's exact same-timestamp reuse cannot help when every full dense exposure
is a new physical timestamp; its separate staged/PBO readback was not cheaper.
TT91's conservative geometry culling saved time for narrow retinal views, so
TT539 applies that same existing native kernel to the **dynamic fixed-wide
PackedStereo scene**. It removes geometry only when outside both conservative
camera frusta. Camera viewports, raster flags, cached background, readback,
depth compositing and detector are unchanged. Normal renderer geometry is used
only inside the renderer; no coordinate or cull decision enters the player.

A preliminary 128-control actual signed dense prefix alternates which renderer
captures first at each identical physical state. Every channel matches directly:
**84,934,656 compared RGB bytes**, covering 128 complete stereo captures per
backend. It removes just **one of 29 dynamic scene geometries** each time.
Unlike the narrow crops, almost all fixed-wide geometry remains in view. The
initial capture-only probe measured 15.72→15.31 ms, insufficient evidence of a
whole-loop improvement.

The fixed full test is **original / culled / culled / original** on the already
published TT536 dense 9899 point. Every full even and odd RGB SHA matches the
original source; all optical inputs, parity use decisions, commands, captures,
events and placements also match across all four repeats. The 2,740 actual
stereo exposures hash **1,818,132,480 channel bytes** across the repeats. This is
an engineering timing/equality experiment on a known point, not four independent
held performance trials. Each point runs its actual camera-controlled actor.

All conditions use the same process, core 1, nice 8, single-thread BLAS/Mesa
configuration and instrumentation. Other research runs occupy other cores.
A temporary same-core TT541 witness overlap affected setup/probe scheduling
before it was paused; initialization used .46 CPU versus 17.83 wall seconds.
The per-point CPU/wall pairs are retained (15.56/16.27, 16.00/16.21,
14.83/14.91, 15.54/15.64 seconds). Wall differences include host scheduling and
are not an isolated renderer-speed claim. The failed CPU gate already rules
out promotion.

## Where the time remains

Original full-control attribution is **15.10 ms camera capture**, including
draw/readback/compositing; scene preparation inside it is only **.110 ms**.
Sensor processing plus existing frame hashes adds about 2.15 ms, motor readout
.90 ms and native exchange 4.53 ms. The extra cull itself costs .019 ms per
control. These timings identify the combined graphics/readback path, not a
separately isolated GL raster-versus-readback cost.

Parent separately suggested replacing each strided eye's `tobytes()` hash input
with `hash.update(np.ascontiguousarray(eye))`. An alternating 64-pair isolated
test on an **actual original stereo frame**, with the real negative/row-strided
views, preserves the SHA exactly. Both-eye hash cost is **.466 ms versus .449
ms**, a saving of only **.017 ms/control**. This is evaluation logging, not
the optical estimator or policy. No full secondary hash variant is justified;
even removing all that hashing would not approach the time budget.

At this measured load, unchanged non-capture work is about 7.59 ms, leaving
only **9.08 ms** for camera capture to meet the mean 16.67 ms interval. That
requires roughly **40% capture reduction**, not a one-object frustum cull.
A concrete next route would reduce rendered/readback area using only previous
public camera estimates, with real stereo ROI exposures at every scheduled
tick and full-frame reacquisition on uncertainty. That is a **new sensor field
of view**, not this exact speedup; it would first need the preassigned old-tape
optical coverage/error gate before any new games. It is not implemented or
claimed faster here. An exact cached-static-depth occlusion cull inside the
wide frustum is another renderer direction, but these measurements do not show
that it would remove enough work. No quality, cull-bound or resolution sweep ran.

## Cost, writer repair and reproduction

The successful worker uses **68.33 CPU / 99.01 wall seconds**, including camera
construction, native compilation, the isolated hash screen, 128-control paired
frame probe, and four full points. It executes **2,868 actual control steps**.

An earlier attempt completed the first 128-control frame probe and a complete
685-control reference point with exact archive checks, then failed serializing
a NumPy boolean in the new optical log. The writer now applies the existing
normalizer; it changes no observation, raster, actor, physics, order or gate.
The original protocol, failed log and first frame-probe timing are retained.
Those **813 additional actual controls** are paid engineering work; their
complete process CPU total was not retained and is **not included** in 68.33 s.
`worker-clock-segments.json` covers the corrected dispatch only. No commands
were issued after a native terminal.

```sh
python -m scripts.experimental.tt539_dense_benchmark seal
python -m scripts.experimental.tt539_dense_benchmark native
python -m scripts.experimental.tt539_dense_benchmark report
```

The new controller wrapper is a scoped prototype, default disabled. No shared
stock, optical, renderer, hardware, opponent or handoff source was edited.
