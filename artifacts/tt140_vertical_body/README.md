# The centered base cannot be lowered through the original tabletop

The original SO-101 footprint makes a useful shallow vertical-only mount incompatible with the unchanged table. The stock flange is seated at z = 764 mm, just 4 mm above the playing surface, and its inboard-most CAD point is 90.64 mm over the table. No moving link, wrist camera, paddle, inertial parameter, ball, opponent or table was altered for this finding. The nonviable positions below are CAD counterfactuals only, not legal installations or physical trials.

## Exact tabletop and support limits

| Whole-base drop at original x and y | Base-to-table signed clearance | Minimum outward retreat to clear the tabletop by 1 mm |
| --- | ---: | ---: |
| 0 mm | +4 mm | None |
| 3 mm | +1 mm | None |
| 5 mm | −1 mm | 91.47 mm |
| 26 mm | −22 mm | 91.64 mm |
| 48 mm | −44 mm | 91.64 mm |
| 66 mm | −60 mm | 91.64 mm |

Without the original plate, the base begins intersecting the tabletop at 4.000 mm of aligned drop, or 4.150 mm under a 0.15 mm CAD tolerance. Even achieving the 3 mm safe-table value would require replacing the original 4 mm bearing plate with a thinner supported assembly. The original plate cannot simply remain where it is. The aligned base does not clear *below* the slab until about 126 mm of drop. This is a disconnected placement below the table, not a path through the shallow offsets. Even at 180 mm its untouched stock posture has upper-arm and shoulder intersections with the tabletop. That posture check is not a proof that every articulated under-table route is impossible. No under-table assembly or playing posture was commissioned. [Exact signed distances](geometry.json) · [Survey protocol](protocol.json)

TT63 did build model geometry for supported drop shelves at 26, 48 and 66 mm while preserving the original moving arm. The support and the footprint forced the base 98 mm outward. That is only 6.36 mm farther than the necessary tabletop clearance above, before designing the shelf itself. None had a commissioned posture near the surveyed original ready. The separate alternate-pose check recovered at most nine of the stock 25 regular sites. TT79 tested pure vertical **rises**, not drops. Those supported rises and the different axial grip changes supplied no paid hard donor. No prior result demonstrates a lowered, centered donor with normal routes, and the present CAD does not justify re-running the near-duplicate retreat shelf. [Prior real support checks](../tt63_fixtures/README.md) · [Separate whole-base riser and grip experiment](../tt79_impulse_fixture/README.md)

## What actually reaches the blade on the original body

The untouched 192-game corpus reproduces the center cliff. With the usual fixed receive projection and a ±100 mm center lane, the arm touched 10 of 56 below-1 m center offers and returned none. At higher center heights it touched 384 of 397 and returned 355. On below-1 m wings it touched 76 of 113 and returned 43. The selection uses only actual delivered trajectories, not hypothetical test rays or adjusted far aims.

An independent actuator-only replay measured **all ten** archived central-low touches and the first touch in each of two natural contrast strata. All exact event receipts reproduced and all 30,537 CAD samples were nonpenetrating.

| Natural example | Projected height | Blade contact radius | Native result |
| --- | ---: | ---: | --- |
| 9532, low center | 0.9986 m | 75.58 mm | Missed, ball separated back toward the arm |
| 15665, low wing | 0.9864 m | 69.72 mm | Legal and answered |
| 7494, routine center | 1.1363 m | 21.22 mm | Legal and answered, broad interior |

The ten low-center touches were all outside the 58 mm interior band, at 71.46–75.96 mm. Eight still separated toward the learner. This is a deficit in access to a broad face and in the outgoing motion, not simply a height coordinate transform. It does not rule out a different stock policy reaching an interior. TT72 already demonstrated clean but unscored stock interiors under isolated motor coaching, and TT127 later verified legal stock rim returns that were too early and too narrow to deploy from stereo. This audit adds no new stock scores and supplies no deployable donor. [Frozen natural offers and full-corpus counts](stock-replay.protocol.json) · [Actual measured radii and independent CAD](stock-contact.json) · [Earlier attained stock contacts](../tt72_retarget_trajectory/README.md) · [Earlier stock rim witnesses](../tt127_clamp_continuation/README.md)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt140_vertical_body geometry
python -m scripts.experimental.tt140_vertical_body stock-replay
python -m pytest -q tests/test_tt140_vertical_body.py
```
