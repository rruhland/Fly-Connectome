# CL331 · Free joints can cover much of the local motion loss

[Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/free_joints.py) · [Results](results.json)

Use the CL312 historical motion and evaluate a one-step change at each tick before contact. Estimate blade motion from the optical arm model. Measure travel along the face normal and change of direction at 76 mm radius. If the independently bounded increments fall short, use the remaining joints to compensate. Damped least squares with the largest new violation pinned on each pass. This uses the idea of removing saturated joints in [Rethink Robotics SNS IK](https://github.com/RethinkRobotics-opensource/sns_ik/blob/master/sns_ik_lib/src/sns_vel_ik_base.cpp#L109-L180). We used a different task, direct limits and no iterative task scaling or trajectory search.

| Missed launch and leg from zero | Reduction in local loss | Sum of tangential changes |
|---|---:|---:|
| 15639, 2 | 93% | 191 mm |
| 14491, 1 | 61% | 32 mm |
| 14917, 1 | 72% | 161 mm |
| 12658, 2 | 77% | 358 mm |

All four passed. These sums count each independent one-step error under the old trajectory, often several times for the same outstanding displacement. They cannot be interpreted as distance recovered or actual blade drift. Proceed to the [native test](../cl332_contact_limits/README.md). Run `python -m scripts.continual.free_joints` with CL161 settings. Worker CPU 0.27 seconds. Astra 6.3 high contact_design proposed the comparison and source. Primary verified the source, designed the criteria, implemented and checked both tests.
