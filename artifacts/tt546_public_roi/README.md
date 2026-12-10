# TT546: faster real stereo, with the same tested pupil decisions

Public-history image regions materially reduce the cost of authentic stereo
without dropping scheduled exposures. On two actual 60 Hz stereo points,
full-control process CPU falls **22.31→13.57 ms**, and wall time **22.70→13.60
ms**. On the original 30 Hz camera / 60 Hz joint arm's archived 23-return point,
CPU falls **13.22→8.71 ms**, wall **13.53→8.74 ms**. Every signed command,
public optical packet, referee event and placement matches within each pair.
The pupil's returns remain **6/6 on each dense start and 23/23 on stock**.

This is an opt-in **partial-image sensor**, not a byte-identical full-frame
backend. Current pixels inside each accepted region retain their original
projection and exact values. Outside pixels are masked as unobserved. Ball
readouts and subsequent controls are bit-exact on the tested trajectories;
new playing skill or general fresh-game reliability is not claimed.

| Actual known physical points | Original full | Public ROI |
|---|---:|---:|
| Dense 60 Hz stereo, CPU/control | 22.314 ms | **13.575 ms** |
| Dense wall/control | 22.698 ms | **13.603 ms** |
| Dense CPU p50 / p90 / p95 | 18.63 / 24.73 / 25.84 ms | 8.71 / 18.52 / 22.82 ms |
| Dense CPU / wall clocks over 16.67 ms | 94.61% / 94.61% | **19.14% / 19.35%** |
| Stock 30 Hz stereo, CPU/control | 13.216 ms | **8.708 ms** |
| Stock wall/control | 13.532 ms | **8.744 ms** |
| Stock CPU p50 / p90 / p95 | 16.21 / 19.68 / 21.79 ms | 5.68 / 16.42 / 18.04 ms |
| Stock CPU / wall clocks over 16.67 ms | 46.14% / 46.36% | **9.22% / 9.26%** |

The measured throughput factors are **1.64× dense and 1.52× stock by CPU**,
**1.67× and 1.55× by wall**. Means are below the simulated 16.67 ms interval,
but this is not a hard real-time guarantee: deadline spikes remain. Dense CPU
p99 is 60.95 ms with ROI, and stock p99 is about 216.51 ms, including unchanged
native physics/reactive-opponent work. Dense control-ready CPU improves from
18.20 to 9.65 ms mean; 9.57% of those ready times still exceed the interval.
Per-clock arrays and all CPU/wall/ready quantiles are retained.

![Actual paired control latency distributions](latency-cdf.png)

## What supplies the image region

At public control `k`, the camera uses only the **previous accepted public
six-axis optical packet**, its estimate time and the originating fit's public
image time/RMS/depth uncertainty. Position advances linearly over the one-control
gap and projects through the existing fixed camera calibration. The requested
rectangle is 160×128 original pixels in each eye. It does not use simulator
ball/body positions, desired opponent targets, release IDs, assigned widths,
native contact/bounce events, reward timing, future RGB or a near-side solver.

Cold, stale (>75 ms), poor-quality (RMS >2.10 or depth sigma >.141 m) or
offscreen predictions go directly to original full real stereo. A missing,
clipped or region-edge orange component triggers **another full actual stereo
capture at that same physical clock**. Neither rejected crop pixels nor a
second fictitious timestamp update the optical tracker. All captures and costs
are charged. These quality bounds predate this experiment; there is no size,
confidence or calibration sweep on the held data.

For dense input, the original even and odd estimators still have separate
30 Hz learned checkpoints and exposure times. There is one real stereo slot
at every 60 Hz control, with extra same-clock full reacquisitions where needed.
For stock, only the original even-clock 30 Hz photos are scheduled; no odd
photos are added. The original tracker continues its normal odd-control
propagation. A new observer/camera wrapper starts cold for each new point.

## Why it preserves original pixel coordinates and becomes faster

The native raster retains the **original full packed viewport and projection**.
An OpenGL stencil restricts fragments to the two requested rectangles, and the
readback copies only those rectangles using the original BGRA/depth32F composite
over cached static RGB/depth. There is no resized viewport, magnification,
resampling, moved eye or changed optical coordinate. This avoids the TT75/91
crop-projection recalibration and shifted-raster problem.

Stencil-only rendering was pixel-correct but ineffective: **99.26% of full
camera CPU** on the initial 128-state screen. Submitting all robot geometry still
costs time outside the requested image. That failed implementation and its
registered source hashes, exact source text, receipt and clock are retained.

The only implementation change before the held test conservatively rejects
finite opaque geometry outside **both public ROI cones** before native drawing.
It uses normal renderer geometry, never object coordinates to aim the sensor or
to control the pupil. Four original-pixel, 11% radius and 12 mm guards retain
boundary geometry; unbounded, transparent, labelled and reflective geometry
stay. Shadow/reflection settings remain the original disabled preview settings.
The camera projection, ROI size, public prior, fallback and gates do not change.
On the paired screen, removing 67.4% of dynamic geometry visits reduces total
camera CPU to **52.20% of full**, while the same 13,393,920 ROI channel bytes and
218/218 recovered eye moments remain exact. This is a submission/culling
optimization within the new partial-image sensor, not a sensory-parameter fit.

## Held old physical trajectories

All eight preassigned old TT536 optical traces are distinct from the 9899
renderer preflight: four compact and four lateral ordinary draws, with both
previously paid and failed openings. The source's signed controls hold the
physical path while full reference and ROI independently capture the actual
scene at each clock. **The ROI's own earlier estimates drive its next gaze**;
the concurrent full image and native evaluation truth never enter that prior.
Native truth is sampled only after both public readers return.

All full reference even/odd RGB hashes, actions, events and placements match
their original physical receipts. All **1,862 public used packets** match
exactly, including 329 supported near-ball packets and 26 immediate-postbounce
packets across all eight sources. Near position mean/p90 remains **1.357/2.569
mm**, velocity mean **.07547 m/s**. Immediate-postbounce position remains
**1.321 mm**, velocity **.31281 m/s**. There is no support loss in either region.

Inside accepted regions **201,277,440 RGB channel bytes** and **3,276/3,276 eye
detector moments** are exact. The 1,862 scheduled stereo slots use 1,638 accepted
ROIs, 197 direct full photos and 27 same-clock full reacquisitions. Effective
camera CPU, **including all reacquisitions and crop prechecks**, is **49.54% of
the paired full camera**. The original optical/cost gate passes without a new
model fit. These are old provenance-controlled sensor tests, not fresh matches.

## Actual closed-loop points and 30 Hz commissioning

The preassigned dense starts are known 9899 (lateral) and 7754 (compact). Both
roles freely control actual current RGB under unchanged TT503 and TT478; no
action tape drives these comparisons. All 1,411 signed controls, public packets,
events and placements are identical, and both points retain six legal answered
returns. The last full reference runs after ROI, also checking that normal
renderer state is restored. Full references reproduce the old dense tapes.

ROI uses 1,208 accepted crops, 171 direct full photos and **32 additional actual
full reacquisitions** across 1,411 scheduled stereo slots. Camera cost averages
**7.293 CPU / 7.303 wall ms per scheduled slot**, including every additional
capture. Full sensor processing, tracker updates and hashes average **8.898 CPU
/ 8.915 wall ms per control**. Pixel hashes outside the ROI intentionally differ;
the derived optical/motor stream matches.

The original stock commissioning uses the complete archived **3379** point:
**2,278 controls, 1,139 scheduled 30 Hz stereo slots, 23 legal answered returns**
in each role. The full role first reproduces the entire original signed/event/
placement tape; ROI then matches every public packet and all those fields.
The disabled installer preserves the original constructor identity.

Stock camera cost falls **14.832→6.869 CPU ms per scheduled exposure**, or
7.416→3.435 ms per control. It accepts 1,004 ROIs, directly takes 115 full photos,
and makes 20 extra full reacquisitions. The first three photos are full, with
the first supported crop at 0.10 simulated seconds; those initial captures cost
.0439 CPU seconds. Across the whole point, cold/uncertain/reacquisition slots
cost **2.098 CPU seconds**, accepted crops **5.725 seconds**. Thus the reported
speed includes warm-up and later visibility/quality failures, not crops alone.
Worker/kernel initialization is .365 process CPU / 1.876 wall seconds, separate
from per-control steady throughput. A larger near planning teacher can still
be dominated by its unchanged search; this commissions camera/direct-arm cost.

## Reusable scoped API

After ordinary worker creation, existing TT536/537-style callers can opt in:

```python
from scripts.experimental.tt546_install import installed

with installed(enabled=True) as readers:
    point = court.point("dense", card, shot, 0, 0)  # or "stock": original 30 Hz
# readers[i].camera.count and .rows report cold/ROI/full/reacquisition cost.
```

`enabled=False` leaves the original constructor and camera untouched. The
context affects only the caller's process and restores the constructor on exit;
it does not modify a running other job. Fixed original PackedStereo preview
configuration is checked. This is intended for the tested ball-pixel pupil,
not an unqualified substitute for full RGB in a general visual learner.

Direct caller-owned `MP.Vision` loops can use `tt546_public_roi.Camera(wide,rig)`
without replacing their tracker/checkpoint. Before each scheduled capture set
`camera.now=t*dt`; after the ordinary public readout call
`camera.set_public(x,t*dt,vision.eye.latest)`. Construct the wrapper anew when
the public eye resets for a new point. Record the effective region: when
`last_cropped` is true, `last_regions` gives the observed rectangles; otherwise
the returned frame is full. The black-padded outside region is unobserved,
not a current full image or reused dynamic background.

## Scope, receipts and cost

All source, protocol and parameter hashes, failed stencil-only screen, current
native source, old-tape reference/ROI observations, gaze/quality history,
actual actions and per-clock timings are included. Original modules, motor
banks, hardware, opponent and handoff files are unchanged. No new measured
release was allocated, and there is no hidden supervision or backpropagation.

Recorded stages use **173.88 process CPU / 186.36 wall seconds**, including the
initial failed-speed stencil screen, culling preflight, eight held traces, four
actual dense points and two actual stock points. They execute **9,496 actual
control steps**. Compiler subprocess CPU and import/offline plotting time are
outside process CPU; stage wall includes startup/compilation. No command is
issued after a native terminal. All same-clock reacquisition render work is
included in sensor/camera/control timings. The loop takes 9,423 actual stereo
captures across these stages, apart from initial static-background setup.

```sh
python -m scripts.experimental.tt546_roi_course seal
python -m scripts.experimental.tt546_roi_course preflight
python -m scripts.experimental.tt546_roi_course held
python -m scripts.experimental.tt546_actual_points seal
python -m scripts.experimental.tt546_actual_points native
python -m scripts.experimental.tt546_stock_commission seal
python -m scripts.experimental.tt546_stock_commission native
python -m scripts.experimental.tt546_latency_figure
```

The measured result supports using this opt-in sensor for the tested pupil's
future data acquisition. It establishes faster acquisition with retained tested
decisions; it does not establish a new playing-performance milestone.
