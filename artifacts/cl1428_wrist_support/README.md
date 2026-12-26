# CL1428 · Wrist images reveal a disappearing hand but cannot establish clearance

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/wrist_support.py) · [Images](../../scripts/continual/wrist_support_images.py) · [Score](../../scripts/continual/wrist_support_score.py) · [Records](results.json) · [Follow-up](PARTIAL.md) · [Partial visibility](partial.json)

**Reject for play.** The additional wrist check blocked all six previously
accepted hidden holds in the primary comparison. It also blocked two genuine
drops and left all 23 substitution errors. When the wrist still saw part of
the hand in a follow-up, all four hidden holds passed again.

## Evidence at the first decision

At the first stationary lock, remember the median of five paired wrist
pictures. Compare it to an extra stationary empty wrist picture and find
foreground above the held ball. At the existing decision read only, ask if
a majority of those pixels still resemble the support after allowing for
hand withdrawal. No extra decision, queued observations, interpolation,
late image or change to the guard. This tests visual memory within each
offer. No actuator, fit across offers or real image validation.

| Development offers | Existing decision | With wrist check |
|---|---:|---:|
| CL1423 true drops | 18/32 | 18/32 |
| Before nominal arrival | 14/32 | 14/32 |
| Hidden or visibly supported waits | 2/40 | 0/40 |
| Nearby or displaced replacements | 17/40 | 17/40 |
| New true drops | 18/32 | 16/32 |
| Before nominal arrival | 11/32 | 10/32 |
| Hidden or visibly supported waits | 4/24 | 0/24 |
| 30 mm replacements | 6/8 | 6/8 |

The CL1423 latest-pair guard matched all 120 archived decisions. Every
accepted wrist video matched its complete archived SHA-256 digest. The
eight duplicate trajectories matched their ordinary drops exactly, with
six acceptances excluded from the table. The new 64 offers vary timing,
texture and appearance across eight more scenes. Half have a textured
wrist background. These deliberately difficult paired scenes share noise
and geometry within a seed. Counts do not estimate real event rates.

All 34 accepted ordinary, retreating and nudged drops survived. The
two losses were genuine drops with fingers disappearing at release.
At 142803 and 142804, both cameras produced identical images for those
drops and [CL824](../cl824_support_witness/README.md)'s hidden hold that
stops after 100 mm. This equality lasted through the original decisions
at 167 and 200 ms respectively. In all eight pairs the first different
image reached a control read at 200 or 233 ms, after nominal arrival
at 188–197 ms. A deterministic rule with the same history must decide
identically on both before arrival.

The fixed patch, last stationary lock and horizontally shifted empty image
each yielded exactly the same decisions as the registered first-lock rule.
Even without registration, 95–99% of foreground pixels on accepted retreats
resembled their held appearance. No advantage of retaining the first lock
or searching translations was demonstrated. The wrong reference can still
look similar on a flat wall.

## False clearance with partial visibility

In a [separately registered](PARTIAL.md) [stress test](../../scripts/continual/wrist_support_partial.py),
keep the accepted hidden holds at 142304, 142305, 142803 and 142804. Preserve
their side videos exactly. In the wrist view alone, show an upper portion
of the hand 30 mm higher while leaving the supporting contact hidden.
The score rose from zero matching foreground pixels on each original to
98–100% after registration, 92–94% even at the original location. All four
decisions survived at their original times. This synthetic intervention
tests visibility across cameras. It lacks anatomically modeled occlusion.

A useful next measurement would track the actual contact area as fingers
open, with partial visibility, hidden contact and a second object in the
same challenge. Where contact stays invisible through the decision, retain
uncertainty and require independent confirmation. No physical permission
or powered benefit follows from this optical replay.

## Reproduce

Use Python 3.12.14, NumPy 2.5.4 and OpenCV headless 4.12.0.88, one thread.
Run from the repository root in the CL1423 environment. Generation needs
the pinned public Desk 65 optical CSV at aa3cc1bef6b0 in the local Git
object store. The cache path must be new and requires about 800 MB. Only
the small summaries and hashes are retained in this study.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cache=$(mktemp -d)/images
python -m scripts.continual.wrist_support_images "$cache"
python -m scripts.continual.wrist_support_score "$cache"
python -m scripts.continual.wrist_support_partial
python -m pytest -q tests/test_wrist_support.py
```

Measured Python CPU 145.87 s rendering, 6.23 s scoring and 5.57 s on the
partial-visibility follow-up. Total 157.67 s, excluding imports and tests.
