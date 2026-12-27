# CL1844 · Spending upward travel later

**Keep the landing player.** A brief reduction in requested pitch rate
increased the maximum physical clearance between the ball and blade on
26 of 28 changed offers. It earned no additional powers and lost one
second lift. All 28 kept the same total commanded travel, extrema and
endpoint on every joint. The strongest evidence for further work is that
the side camera could distinguish small changes in clearance on earlier
matched simulations when the exposures were aligned.

[Rate protocol](PROTOCOL.md) · [Results](results.json.gz) ·
[Impact audit](AUDIT.md) · [Accounting](audit.json.gz) ·
[Image comparison](VISIBILITY.md) · [Measurements](visibility.json.gz)

![Effect on second lift and sensitivity of paired images](clearance.svg)

## Behavior on fixed camera records

The [intervention](../../scripts/continual/bounce_effect.py) acts on the
[practiced landing player](../cl1813_repeat_land/README.md) after an optical
revision estimates a short return. It reduces the permitted upward request
on the three pitch axes near predicted arrival, then lets the existing
joint feedback continue. The center moves earlier when the public body
estimate is slower. Fixed, reversed and late timing keep the same optical
gate. There is no new fitting or motor search. The existing pitch learner
updates independently on each tape. Frozen runs hold its state at Ready.

The [screen](../../scripts/continual/bounce_effect_screen.py) reuses all 72
[CL1840](../cl1840_kernel_recall/README.md) simulated offers in 14 histories,
including three without activation. Each branch has its own measured pitch,
encoder feedback, body estimates and collisions. The images, remaining two
joints and stop times follow the ordinary film. Independent checks cover
the rate formula, command limits and ordinary reissue. All motors include
prior bouncing practice and reset between offers.

| Timing | Original / varied powers | 50 mm | Floors 45 / 50 | Reached 1 / 2 / 3 | Measured / issued rapid turns |
|---|---:|---:|---:|---:|---:|
| Ordinary | 77 / 34 | 107 | 103 / 100 | 67 / 33 / 11 | 60 / 75 |
| Response | 77 / 33 | 107 | 103 / 98 | 67 / 32 / 11 | 60 / 75 |
| Fixed | 77 / 34 | 107 | 103 / 98 | 67 / 33 / 11 | 60 / 75 |
| Reversed | 77 / 34 | 107 | 104 / 99 | 67 / 33 / 11 | 61 / 76 |
| Late | 75 / 33 | 105 | 100 / 98 | 67 / 30 / 11 | 61 / 75 |
| Ordinary frozen | 67 / 34 | 95 | 91 / 85 | 64 / 31 / 6 | 58 / 70 |
| Response frozen | 68 / 34 | 95 | 90 / 85 | 64 / 32 / 6 | 59 / 75 |

Powers are consecutive rises of at least 45 mm at upward surface speed
above 50 mm/s before expiry, excluding the initial collision. All medians
were one. No run reached four or eight. All updating arms scored 23 powers
on 14 first offers, both frozen arms 19. Without a speed gate ordinary
scored 115 rises and response 114. The ordinary learner's apparent
advantage over frozen came entirely on the original panel. The new cap
lost one with updating and gained one frozen on 181323, the entire frozen
gain on one history.

The response change preserved every opening. The sole loss on 182007
reduced the second rise from 45.62 to 44.66 mm. At the 13 fixed-command
timing offsets spanning ±10 ms, this pair survived 11 times originally and
twice with the cap. Fixed retained the ordinary score and reversed retained
all 13. At 50 mm the response cap reduced the minimum score by one each
on 181322 and 181347. Floors sum the individual offer minima. Dropping
the best history leaves the same net loss of one. The [stopping rule](PROTOCOL.md)
excluded a new responsive camera test, including the fallback diagnostic.

Five-axis motion uses CL1801 windows at 30 Hz from the read before
activation through the stop read where recorded. Mean RMS speed and jerk
per speed are weighted by window length. Measured speed fell from 19.46
to 19.32°/s, jerk per speed rose from 479.7 to 484.8 s⁻². Issued values
went from 24.19 to 24.30°/s and 542.3 to 544.7 s⁻². Reversal counts were
unchanged at 860 measured and 893 issued. Peak measured travel over up
to 500 ms after stop was 2.69° under both. Only 59 of 69 active offers
had a full tail. No physical settling claim follows.

## Why a larger gap did little for the next lift

The [post-screen audit](../../scripts/continual/bounce_effect_audit.py)
reissued only the saved commands. It measured physical clearance normal
to the moving blade between the two eligible impacts. Contact and material
data enter this accounting only. In panel A of the chart, all 28 affected
offers had both impacts. Their mean first rise fell from 72.18 to 71.84 mm.
The second impact was on average 39.64 mm above the first, down from
41.84 mm. That difference decreased on every affected offer at every
offset. Peak clearance increased on 26, including 23 at every offset.

Under the constant material law, outgoing normal speed equals incoming
normal speed times restitution plus blade speed times one plus restitution.
The incoming term increased on 27 offers, by 15.91 mm/s on average across
all 28. The blade term fell by 6.83 mm/s on average. Only 13 had a faster
blade on the second hit. Second rise increased on 18, including ten at
every offset. Median change was +0.94 mm. Comparison with fixed timing
at exact travel favored response by a median 0.69 mm on 22 changed pairs.
Against late timing it gained 4.37 mm on 25 exact pairs. The ordinary
player already avoided that late braking penalty.

For both movements we measured physical gap over the *ordinary* side
exposure intervals with ball and face marked. Peak gap over common
complete exposures increased by a median 0.56 mm. Of 28 offers, only
20 had such a frame delivered at least two reads before the earlier
second impact, and ten at least three reads before it. Ordinary apparent
vertical gap had median absolute discrepancy 8.61 mm against the physical
normal gap across 88 frames. This discrepancy includes systematic geometry.
We have no images of the new movement.

## What paired images can measure

The [separate historical comparison](../../scripts/continual/bounce_effect_visibility.py)
uses two actual responsive image records per simulated release. Each
pair shared the same preparation, release and exposure times. Use only
complete side exposures after both first and before both second active
impacts, marked in both films and delivered before the earlier second
impact. These boundaries require evaluator information. We estimate
apparent clearance using vertical separation of the marked centers,
scaled by the held ball radius, less 26 mm. Compare changes in peak
apparent gap with changes in peak exposure-averaged normal clearance.

| Earlier movements | Eligible / offered | Correct sign | Median absolute error | Predict no change | Correct sign at ≤1 mm |
|---|---:|---:|---:|---:|---:|
| [CL1813](../cl1813_repeat_land/README.md) prior → landing | 42 / 48 | 40 / 42 | 0.271 mm | 2.901 mm | 11 / 13 |
| [CL1828](../cl1828_wrist_reversal/README.md) landing → timed | 11 / 12 | 11 / 11 | 0.136 mm | 0.918 mm | 7 / 7 |

Panel B shows the small-change subset. Pairing largely cancels shared
offsets. Using the second movement's **next** marked exposure against the
same physical target raised median absolute error per frame from 0.251 to
13.833 mm on 142 CL1813 frames and 0.134 to 10.997 mm on 32 CL1828 frames.
The shifted comparison still got 28 of 32 signs right on CL1828, versus
27 aligned. Sign alone can hide a large error.

Test whether public observations can align different releases closely
enough to recover the *change* in separation before changing movement.
A useful action also needs to protect blade speed at the second impact.
All evidence here is development simulation. No standard player, hardware,
launcher, qualification, reserved starts or deployment change.

## Reproduce

Use the [CL1725 environment](../cl1725_preparation_effect/README.md),
Node and a C++17 compiler from the repository root. The C++ adapters
use temporary copies. The original studies remain unchanged. Check the
[hashes](files.sha256) and [tests](../../tests/test_bounce_effect.py)
against the supplied artifacts first.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum --quiet --check artifacts/cl1844_bounce_effect/files.sha256
.venv/bin/python -m pytest -q tests/test_bounce_effect.py
```

Regenerate in a separate copy keeping earlier studies and the CL1844
Markdown files. Generated files use exclusive creation. CPU times and
hashes of downstream receipts vary between runs.

```sh
.venv/bin/python -m scripts.continual.bounce_effect_screen
.venv/bin/python -m scripts.continual.bounce_effect_audit
.venv/bin/python -m scripts.continual.bounce_effect_visibility
.venv/bin/python -m scripts.continual.bounce_effect_plot
.venv/bin/python -m pytest -q tests/test_bounce_effect.py
```

The three final receipts sum to **29.78 CPU seconds**. An earlier complete
pass used 31.98 CPU seconds. The repeat removed an unused timing field
from the ordinary control and reproduced all outcomes exactly. Combined
reported cost 61.76 CPU seconds, excluding preparation, tests, plotting
and earlier studies.
