# CL1853 · Can one release guide the next?

**Keep the [landing player](../cl1813_repeat_land/README.md).** On the
earlier simulated releases the camera identified the direction of 43 of
44 measurable changes in clearance. Choosing a practiced cyclic motor
after a high rebound earned two extra powered lifts on 48 releases. One
history accounted for the whole advantage. Rapid turns increased, and
the choice earned no net gain on 24 varied releases. Both behavior tests
failed their criteria.

[Protocol](PROTOCOL.md) · [Measurement](screen.json.gz) ·
[Original comparison](play.json.gz) · [Challenge](CHALLENGE.md) ·
[Changed preparation](transfer.json.gz) · [Checksums](files.sha256)

![Measured changes and powered lifts gained or lost by history](changes.svg)

## After a completed release

[CL1844](../cl1844_bounce_effect/README.md) compared movements on the
same initial release, using synchronized exposures and evaluator windows.
Here each pair comprises different adjacent releases in one history.
They can differ in preparation, launch, arm response and material.
Adjacent pairs share observations.

The [reader](../../scripts/continual/visible_clearance.py) takes side
detections delivered from activation, measures vertical ball to blade
separation in held radii and locates two lows below 3.8 radii separated
by at least two intervening observations. It reads the next local high
after a confirming decline. Three frames in sequence give a quadratic
estimate of the maximum. Convert to millimeters with a 20 mm radius and
subtract 26 mm. Missing landmarks leave no estimate. This rule needs
neither contact labels nor elapsed flight time.

The [screen](../../scripts/continual/visible_clearance_screen.py) grades
changes against simulated peak normal clearance between the first two
active encounters before expiry, excluding the initial collision.
Of 72 landing releases, 63 had this physical target. All 63 had an
estimate and five more yielded estimates without a target. These
optical readings remain available to the player. Four unlaunched holds
yielded none. Of 58 within-history pairs, 44 allowed grading.

| Landing observations | Right sign | Right above 5 mm | Mean absolute error in change |
|---|---:|---:|---:|
| Peak after second low | 43/44 | 36/37 | 5.02 mm |
| Single central frame at that high | 43/44 | 36/37 | 4.97 mm |
| Blade one frame late | 43/44 | 36/37 | 4.93 mm |
| Passive arc before second low | 43/44 | 37/37 | 13.37 mm |
| Closest to 433 ms after activation | 27/44 | 21/37 | 35.60 mm |
| Always zero | — | — | 30.19 mm |

The original histories supplied 29/30 correct signs and the varied
histories 14/14. All seven changes at or below 5 mm had correct sign
but predicting zero gave smaller average error, 3.03 vs 4.95 mm.
The passive arc already predicts most of the direction. Neither the
quadratic nor exact pairing of the blade shows an advantage.

Masking each fourth frame in four offsets preserved 34–36 correct
large changes out of 37. Reassigning timestamps at 21–49 ms intervals
with batched delivery every 65 ms left every ordered estimate unchanged.
These are diagnostics on fixed detections with unchanged activation.
Actual changes in camera cadence, exposure and live delivery remain
untested. On the public Desk 65 gap series for activations 51–58 all
eight apparent peaks lay between 14.48 and 39.47 mm. Only passive peaks
53 and 54 cleared the threshold below. There is no physical grade here.

## What changed on the next release

At Ready, choose the latest earlier readable peak with pitch response
and position each within the [CL1820](../cl1820_context_reuse/README.md)
root mean square tolerances of 0.10 and five counts. A peak of 87.2 mm
or more selects the [CL1818 phase bound alone](../cl1818_cycle_reserve/README.md).
This threshold approximates eight reads of ballistic flight at 30 Hz.
Otherwise select landing. Both laws use prior bounce practice, direct
joint feedback and within-release updates. Only the selected film
supplies the next memory. A history starts empty and the body resets
on each release. No new weights, backpropagation or trial search.

The original landing-only screen would select the cyclic player 15
times, meeting the last gate. The [generation plan](generation.json.gz)
reissued the cyclic player against the CL1813 prior. In 26 of 48 cases
the same commands permitted exact reuse. The 22 divergent trajectories
and four holds received new responsive simulations. The [comparison](../../scripts/continual/visible_clearance_score.py)
checks preparation, observations through the first changed write,
encoders, the motor, authority, contact grades and holds. The varied
challenge generated all 24 cyclic alternatives anew. A history's
decisions can be reproduced from Ready and its chosen detections alone.

A power requires consecutive rises ≥45 mm with upward surface speed
above 50 mm/s before expiry, starting after the initial collision.
Floors sum each release's minimum over 13 fixed-command timing offsets
spanning ±10 ms. Pairs in the table show original / varied.

| Choice | Powers | Final A powers | Floors at 45 mm |
|---|---:|---:|---:|
| Landing | 77 / 34 | 12 / 7 | 71 / 32 |
| Cyclic | 76 / 36 | 14 / 8 | 69 / 32 |
| Earlier matching peak | 79 / 34 | 15 / 8 | 71 / 32 |
| Any readable match | 76 / 34 | 14 / 8 | 69 / 32 |
| Reverse threshold | 74 / 34 | 11 / 7 | 69 / 32 |
| Latest regardless of Ready | 75 / 34 | 11 / 8 | 68 / 32 |
| Passive peak | 76 / 34 | 14 / 8 | 69 / 32 |
| Fixed time | 77 / 34 | 12 / 7 | 71 / 32 |

Using the raw peak frame or shifted blade tied the earlier peak in
both panels. Masked readers earned 79 on the original and 33–34 on
the varied. Thus no unique advantage over observation controls.

**Original.** In eight A,A,A,B,B,A histories, 32 matches yielded 15
cyclic choices and 14 actual command changes. The first attempts stayed
at 14 powers. Stage totals changed from 14/14/14/13/10/12 to
14/13/15/13/9/15. On restoration 181324 recalled 181321 and rose
from three to four. 181348 recalled 181345 and rose from three to
five. Both lessons came from earlier cyclic movement. The third gain
was on 181345. Release 181335 lost its second power despite 76 mm rise
because the surface speed was 46 mm/s. Release 181344 lost its third
contact. Net changes by history were 0, 0, 0, +1, 0, −1, 0, +2.
Removing the best leaves zero.

**Varied.** The [follow-up](../../scripts/continual/visible_clearance_transfer.py)
used six A,A,B,A histories with changed Ready angles. Fifteen matches
yielded seven cyclic choices and six changed commands. Stage totals
went from 9/8/10/7 to 9/7/10/8. Two gains on 182006 and 182016 were
offset by two losses on 182022. The only restoration gain at 182016
used the immediately preceding B release 182015. The recent control
tied it and omitting that history eliminated it. The varied landing
films had already been screened. Neither panel tests new families.

On the actual selected varied films 12/13 measurable changes had the
correct sign, with 5.92 mm error against 23.37 mm for zero. Only two
of these pairs changed motors. One had the correct sign. On the other,
182005 to 182006, a physical decrease of 5.73 mm appeared as an
increase of 4.57 mm. The data leave little evidence that the reader
can isolate what a changed movement contributed.

## Reliability and movement

| Roster and choice | Through 1 / 2 / 3 / 4 / 8 | Rises ignoring speed | 50 mm powers / floor |
|---|---:|---:|---:|
| Original landing | 46 / 23 / 8 / 0 / 0 | 78 | 74 / 68 |
| Original memory | 46 / 22 / 7 / 3 / 0 | 81 | 76 / 68 |
| Varied landing | 21 / 10 / 3 / 0 / 0 | 37 | 33 / 32 |
| Varied memory | 21 / 9 / 4 / 0 / 0 | 38 | 33 / 31 |

Memory kept every powered opening but reduced second-lift coverage on
both panels. All four medians were one. Compare five-axis movement from
the read before activation through the earlier stop read. Values are
duration-weighted RMS speed in °/s, jerk per speed in s⁻² and total rapid
turns. Matched windows cover 50.20 s original and 24.03 s varied.

| Roster and choice | Issued | Measured |
|---|---:|---:|
| Original landing | 24.26 / 532 / 55 | 19.75 / 478 / 48 |
| Original memory | 24.95 / 555 / 60 | 20.06 / 493 / 54 |
| Varied landing | 24.60 / 567 / 17 | 19.50 / 487 / 9 |
| Varied memory | 24.56 / 594 / 22 | 19.32 / 506 / 11 |

Through each movement's own stop, measured rapid turns changed from
48 to 55 original and stayed at 12 varied. Maximum measured travel
in up to 500 ms after stop changed from 2.51° to 3.11° original and
2.69° to 1.81° varied. Full tails covered 39/47 under either original
rule and 20/22 vs 19/22 varied. No physical settling or hardware claim.

## Reproduction

Verify the archive first. Regenerate in a separate checkout retaining
only the Markdown files in this artifact directory. Run the checksum
command in the populated checkout before regeneration. Keep earlier
artifacts and the pinned Desk 65 Git object. CPU timings vary.
Recorded cost was 426.31 CPU seconds including 158.26 for the 24
varied camera records, excluding prior archives, tests, plotting and
the varied generator's setup work. Use the module entry points below.
When importing the transfer evaluator into an interactive process,
import `scripts.continual.table_observer` first as in the tests.
A cold direct import of the evaluator hit Python's recursion limit
in the historical SciPy import chain. The public reader needs only
NumPy and the standard library.

```sh
sha256sum --quiet --check artifacts/cl1853_visible_clearance/files.sha256
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1
for stage in screen play score challenge transfer plot
do
    .venv/bin/python -m scripts.continual.visible_clearance_"$stage" || exit 1
done
.venv/bin/python -m pytest -q tests/test_visible_clearance.py
```
