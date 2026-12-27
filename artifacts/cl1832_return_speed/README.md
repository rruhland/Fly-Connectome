# CL1832 · Learning changed velocity and left every movement the same

Eight six-offer histories from [CL1813](../cl1813_repeat_land/README.md), with [narrow flight sensing](../cl1831_flight_narrow/README.md). Restoring a measurement at the first good image gained three powers. **All four estimates led to the same actions.** Relative to learning from scratch on each drop, carrying experience changed 11/14 estimates on 10/13 affected offers, up to 124 mm/s. Over 975 paired control reads there was no difference in effect, choice, drive change, issued command or measured joint trajectory. [Comparison](influence.json) · [Retrospective audit](../../scripts/continual/return_speed_influence.py)

| Correction to measured speed | All 14 errors, mm/s | 12 descending, mm/s | Powers | Timing floors 45 / 50 | First / repeat / change / restore |
|---|---:|---:|---:|---:|---:|
| Ordinary wider camera | — | — | 77 | 71 / 68 | 14 / 38 / 13 / 12 |
| Narrow | — | — | 73 | 69 / 65 | 13 / 37 / 13 / 10 |
| Average slope | 316 | 142 | 76 | 70 / 67 | 13 / 38 / 13 / 12 |
| Fixed gravity | 236 | 22 | 76 | 70 / 67 | 13 / 38 / 13 / 12 |
| Learn this drop | 234 | 52 | 76 | 70 / 67 | 13 / 38 / 13 / 12 |
| Learn across the history | 221 | 32 | 76 | 70 / 67 | 13 / 38 / 13 / 12 |

Errors are mean absolute differences against the wider observer on the same delivered frames. It can err too. On 181343 and 181344 it reported upward motion while every method reported descent. [Exposure audit](../cl1835_descent_span/README.md) found those camera intervals entirely after first contact. No reliable current direction follows from a long average across a turn.

The [underlying forecast](../../scripts/continual/exposure_motor.cjs#L23-L39) fits positions against timestamps. Vertical velocity can break a history on a jump, and its sign selects a [landing feature](../../scripts/continual/landing_play.cjs#L10-L19). A more precise negative number has no dedicated input into that fit. Give new learning a demonstrated path to the joint command before paying for full simulations.

**Did the right memory matter?** A [retrospective swap](../../scripts/continual/return_speed_swap.py) kept the current observation prefix fixed and substituted earlier statistics from every other history at the same position. On eleven readings with prior evidence in four histories the matching history averaged 164.38 mm/s error versus 180.62 reset and 144.31 from other histories scaled to equal update mass. Among ten descending references alone it scored 27.73 versus 51.65 reset, 24.79 equal mass, 22.56 unscaled other and 24.49 gravity. The other-history comparison averages individual errors. There was no eligible event on the first B offer. The [four restored A readings](swap.json) also favored gravity. The evidence is too sparse to justify context-specific recall.

The camera correction uses four consecutive clear descending points. Compare the last two-point slope to one spanning the last three points, using elapsed time and change since the first interval as features. Update ridge statistics after observation. Mask the rejected center on application, require a fresh accepted side observation and recent wrist mark, and compare a fixed −gΔt/4 correction. Only the carried camera model keeps experience across drops. Each branch owns its evolving history. No backpropagation or simulator state for the learner.

[Play](../../scripts/continual/return_speed_play.py) and [verification](../../scripts/continual/return_speed_score.py) cover 13 responsive trajectories per comparison and 35 reuses per method after checking applicability. Against narrow each method changed issued movement in 12 offers. Gains occurred in two histories with +1 after removing the best. No lost powers. Measured rapid turns increased 42 → 44, issued 54 → 55. The promotion and learning screens both failed. Still experimental.

Main work 506.54 CPU seconds. Regenerated all trajectories after finalizing the CL1831 filename. All 12 already produced at interruption were byte-identical. Setup, incomplete run and retrospective checks excluded.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/return_speed.py) · [Tests](../../tests/test_return_speed.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.return_speed_play 0 32 1
for group in 0 1 2 3 4 5 6 7
do
  .venv/bin/python -m scripts.continual.return_speed_score "$group"
done
.venv/bin/python -m scripts.continual.return_speed_score results
.venv/bin/python -m scripts.continual.return_speed_influence
.venv/bin/python -m scripts.continual.return_speed_swap
.venv/bin/python -m pytest -q tests/test_return_speed.py
```
