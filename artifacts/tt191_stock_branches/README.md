# TT191 unchanged-stock elbow families and earned patch continuation

The stock arm has a meaningful unlocked-elbow option, but the measured low-center sample did not support a general replacement for its normal preparation. A different native technique earned a closer **69.06 mm rim** answer on the exact original 9254 delivery. It did not meet the 58 mm interior criterion. No fixture or normal actor changed.

## Actual natural arrivals, conditional loaded motion

TT57 showed why merely rolling the handle is mostly a compensated wrist rotation, with at most about 14.6 mm center displacement in the tested wrap. TT63 and TT79 already qualified smaller clamp/riser/seat changes, and TT84/90 cover the distinctly canted installation and learning on it. TT140 found insufficient tabletop clearance for a centered lowering. TT72's alternative disc phases started around three donor targets. TT191 leaves the seat, blade, supporting structure and controller limits intact and screens both physical disc signs across the actual elbow hinge range on release-distinct natural receives. The normal ready elbow is −1.69 rad. The family break at −1.10 rad distinguishes a less flexed approach, not a new mechanical joint or proof that regular play never uses that position.

The fixed original-corpus set contains 12 low-center misses, 10 low-wing offers and 14 routinely paid offers. Center versus wing uses projected x at y = −1.53 m, not the upstream x coordinate. At three reception depths and two pace targets, an atlas provides independent signed-face starts. Separate constrained IK fits check face/gap/radius. Actual stock articulated CAD tests sampled straight routes from original ready, not every possible routed path. A local conditional interval then jointly asks for normal and upward-tangent speed at the offset patch under full loaded inertia, gravity, damping, original directional torque derating and attainable position-servo references. The 140 ms constant-acceleration premise is a restrictive local surrogate. The no-load comparison still uses the same route, geometric and pose-history screens. Neither estimate is an exact causal contact prediction.

| Original natural stratum | Offers | Geometric folded / unlocked | Routed folded / unlocked | Routed and loaded folded / unlocked |
| --- | ---: | ---: | ---: | ---: |
| Low center misses | 12 | 0 / 5 | 0 / 1 | 0 / 1 |
| Low wings | 10 | 7 / 10 | 4 / 2 | 1 / 1 |
| Routine paid | 14 | 14 / 14 | 14 / 4 | 2 / 2 |

The one newly supported low-center case is 12968. The candidate's nominal patch radius was 46.17 mm and its minimum coupled velocity margin was +0.230 m/s under the conditional model. It was not issued or scored. The routine family counts are disjoint, so neither retains the other's modeled coverage. The strong filter also misses ten of 14 actually paid routine rows across both families. That limits a negative inference. The experiment can rank tested alternatives, but cannot prove that an alternative preparation, moving start, different contact depth or nonlinear route is unattainable. This is also why the single candidate does not open new practice or a changed mount. The predeclared threshold was three qualified new low-center offers with maintained routine support. [Exact stock branch screen](screen.json.gz)

## Preserve an actually paid local impact

The separate fallback starts from two already paid and answered exact original-stock 9254 rim trajectories from TT127, not TT186's failed interior approach. It fits a small tangential shift of blade center toward the same actual contact while preserving the signed normal and the angular and linear velocity of the same world patch. Each earlier signed command is differentiated through the exact loaded native chain. A bounded deterministic least-squares solve proposes the change, then the actual nonlinear trajectory must predict inward progress with small axial, face and patch-speed drift. A physically issued path must still earn the legal bounce, actual ordinary reply, CAD clearance and inward actual progress before a second step.

On the direct root, the first real change reduced radius from **73.40 to 69.06 mm** while retaining a legal return and the ordinary physical answer. The model predicted 4.15 mm of inward movement, 1.16 mm of axial drift, 1.01° face shift and 0.019 m/s patch-speed change. The actual outgoing changed from (0.256, 2.996, 2.121) to (0.331, 3.011, 2.107) m/s. On the new paid root the next bounded step found only 0.61 mm of projected inward progress. The walked root reached 0.50 mm. Both failed the predeclared 2 mm model issue gate and were never physically tried. This is a new exact-ball answered rim tape, not an interior or general practice donor. [Native roots and actual continuation](transport.json.gz)

Independent native replay matched the two root tapes and new continued stroke. Across 3,664 solver states it found no CAD penetration, no actual instantaneous torque-cap excess, and zero error against the original substep reference ramp. The new stroke actually changed the issued motor action and was not a replay of either root. No fitting result or near-rim score is used to train or promote an ordinary optical actor. [Independent native replay](independent-native.json)

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 5 python -m scripts.experimental.tt191_report
python -m pytest -q tests/test_tt191_stock_branches.py
```
