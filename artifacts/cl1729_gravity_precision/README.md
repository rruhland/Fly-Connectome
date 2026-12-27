# CL1729 · Can Desk 65 resolve the direction of gravity?

**The public arm extract cannot validate the passive grip estimate.** The best-supported real-camera signal is an apparent inclination during descent. Its magnitude varies by several degrees, and the missing paddle motion matters most during the rebound. A matched simulation isolates why preserving independent ball centers is useful.

[Protocol](PROTOCOL.md) · [Measurement](../../scripts/continual/gravity_precision.py) · [Scoring](../../scripts/continual/gravity_precision_score.py) · [Records](results.json.gz) · [Segment check](SEGMENTS.md) · [Code](../../scripts/continual/gravity_precision_segments.py) · [Check records](segments.json) · [Tests](../../tests/test_gravity_precision.py)

## What is measurable on the physical setup?

Use the public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) optical and encoder extracts for activations 51–58. There are 225 side-camera samples starting at most 100 ms before activation. The saved displacement is ball minus paddle in held radii, with vertical sign reversed for image y. The cropped beginning cannot establish five held observations. No raw centers, resting ellipse, applied image rotation, exposure timestamps or measured roll labels. The full [CL1724](../cl1724_resting_pitch/README.md) observer cannot be replayed.

Take all readable marks preceding the first apparent low and separately the interior of the following rebound. Exclude both low frames. A later mark must confirm an apparent low below 3.8 held radii. Retained means the public point, face and retained flags and a radius ratio strictly between .65 and 1.45. Redetect lows within each mask. These are retrospective measurements and may include held frames or interrupted flights. Fit only the CL1724 component, treating the relative center as though the paddle were fixed.

| Desk | Readable descent marks | Apparent angle ° | RMS mm | Shift for 1° mm | Largest change deleting one mark ° | Retained rebound marks | Supported rebound angle ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| 51 | 6 | 1.19 | 1.03 | .37 | 2.12 | 5 | — |
| 52 | 7 | 3.77 | 1.43 | .39 | 2.71 | 0 | — |
| 53 | 7 | 6.75 | .91 | .32 | 2.04 | 6 | — |
| 54 | 7 | 4.61 | .57 | .50 | 1.24 | 8 | 4.15 |
| 55 | 5 | 9.90 | .07 | .25 | — | 3 | — |
| 56 | 6 | 5.79 | .76 | .27 | 3.95 | 4 | — |
| 57 | 5 | 6.08 | .75 | .22 | — | 4 | — |
| 58 | 7 | 8.60 | .83 | .34 | 2.34 | 6 | 5.94 |

The raw descent median was 5.93°. Deleting one mark shifted the direction by more than a degree in 11 of 40 supported removals. All ten removals on 55 and 57 broke the five-mark minimum. No retained descent had even four marks. Only 54 and 58 had supported retained rebound slopes. With equal cadence those angles became 3.05° and 5.96°. The omitted values were unsupported, never zeros.

Under the nominal 20 mm/radius conversion, adding vertical lift and either sign of the [CL1470](../cl1470_desk_impulse/README.md) horizontal encoder approximation at assumed ages 10, 40 and 70 ms gave descent medians 5.90–5.99°. The arm moved little then. On retained rebounds the six alternatives gave 2–3 supported estimates each and medians 2.80–5.93°, partly from changing support. Interpolate only brackets received by that read, and assume a stationary face before activation. These corrections omit camera projection, horizontal pan, compliance and unknown exposure age. [CL1669](../cl1669_gap_curvature/README.md) documents uncertainty in the age itself.

## Resolution after eliminating unknown horizontal velocity

Let u and v be the residuals after subtracting a fitted affine function of frame stamp separately from horizontal and downward displacements. For slope k the best possible horizontal RMS error squared is

```text
k̂ = (u · v)/(v · v)
RMS(k)² = RMS(k̂)² + RMS(v)² (k − k̂)²
apparent angle = −atan(k)
```

The one-degree column gives the smaller horizontal RMS separation of the two adjacent one-degree alternatives from the fitted line. Its median is .334 mm for readable descents and .134 mm for retained rebounds with three or more marks. Three marks can interpolate exactly, giving no estimate of noise. Assuming an illustrative 2 mm horizontal RMS allowance per flight, exact vertical measurements and exact clocks, **every angle from 3.28° to 5.75° fits all eight readable descents**. This common interval exceeds the one-degree screen. There is no common interval on the retained rebounds, even among the six individually compatible ones. The allowance is a sensitivity check. It gives neither a measured noise level nor a statistical confidence interval.

## Which part of the view matters?

On the same three simulated panels as CL1724, keep full-sensor visibility, windows and times. Compare the stationary face angle minus gravity against the true stationary residual in that same movie. Retain only segments supported by both inputs. This retrospective comparison isolates the coordinate change and does not test a control decision.

| Shared windows | Count | Absolute ball center error ° | Relative center error ° |
|---|---:|---:|---:|
| Descent alone | 64 | .393 | .395 |
| Rebound alone | 67 | .296 | 4.564 |
| Combined per offer | 68 | .307 | 3.402 |

Within .5° on the combined estimate fell from 52/68 to zero. Errors in relative coordinates exceeded 3° on average in each campaign. Affine paddle drift cancels, but acceleration during the stroke can imitate image roll exactly. In a synthetic test, horizontal face motion proportional to the ball's quadratic displacement yields a spurious 5° tilt and zero residual. This does not invalidate [CL1129](../cl1129_image_shear/README.md)'s use of apparent shear for predicting *relative* positions.

For a future numeric diagnostic, preserve independent ball and face centers in the same stationary image coordinates, a held reference spanning at least five visible samples, the resting ellipse angle and applied rotation, and separate frame and consuming-read times. Keep encoder readings and exposure timing where available. Relative timestamps and offsets in a fixed held reference suffice without publishing identifiable video or absolute installation coordinates. A separate level reference would be needed to assess physical accuracy. There was no hardware access, private data access or change to recording behavior here.

## Reproduce

Run from the repository root with the public Git object available and one numerical thread. Default verification compares decompressed results and hashes. Use `--record` only for first creation. Single-thread CPU was .69 s for the main record, .81 for the segment check, 1.16 to verify both and .87 for four passing tests, plus preliminary inspections.

```sh
.venv/bin/python -m scripts.continual.gravity_precision_score
.venv/bin/python -m scripts.continual.gravity_precision_segments
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gravity_precision.py
```
