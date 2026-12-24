# CL757 · Blade deflection accounts for most of the lost third-hit speed

[Fixed-write replay](../../scripts/continual/flex_intervention.py) · [Results by release](results.json) · [Source comparison](../cl753_repeat_settling/README.md)

**Changing only the simulated blade response removed all 12 third-hit speed passes with either set of saved commands.** This retrospective check covers exactly the 12 releases on which CL753 lost a second-third pair when switching from rigid to flexible. It uses the original single-event condition, including five zero-disturbance cases. Selection by outcome prevents estimating the overall effect from this subset.

## Replaying each command stream on both blades

| Saved commands | Collision model | Median local third speed, mm/s | Third above 50 mm/s | Active third | Active second and third |
|---|---|---:|---:|---:|---:|
| Rigid | Rigid | 147.3 | 12 | 12 | 12 |
| Rigid | Flexible | −34.9 | 0 | 0 | 0 |
| Flexible | Rigid | 145.6 | 12 | 11 | 10 |
| Flexible | Flexible | −45.9 | 0 | 0 | 0 |

The first letter in each result key identifies the command source and the second the collision model. Each world has its own flight, impact time, contact location and rebound. An active contact requires local normal speed above 50 mm/s and at least 45 mm rise. Each replay preserves the seed, actuator order and recorded perturbation rule. The two original combinations reproduce the first three contacts exactly, including rises. Crossed commands stay fixed after the first divergence. There is no camera feedback, new authorization or learning in these replays.

## What changed at the third hit

Take the two original third-contact times per release. Flex arrived a median 13.3 ms earlier. Project face-center displacement over the simulator substep onto its final normal and divide by elapsed time. At the earlier time under the flexible run's commands, the rigid frame exceeded 50 mm/s on 10 of 12 releases, with median 129.8 mm/s. Adding blade displacement gave zero, with median −55.4 mm/s. Even at the later rigid time, the flexible face exceeded 50 mm/s only once, with median 2.2 mm/s. Sampling velocity at a different instant does not move a real collision to that time.

| Successive change, rigid to flexible | Mean change, mm/s | Median change, mm/s |
|---|---:|---:|
| Substitute the commands at the rigid time | −2.7 | −0.6 |
| Sample the rigid frame at the earlier time | −37.5 | −0.1 |
| Include blade deflection at that time | −187.3 | −189.8 |
| Include the difference in local speed from face rotation | −3.3 | −1.2 |
| Total local speed difference | −230.6 | −214.2 |

Only the original actual impacts supply the local rotation terms. These depend on contact location and the changing face normal. The intermediate samples measure translation alone. The components sum for each release and for means. Medians need not sum. Timing interacts with bending. Including bending first at the later time changes the median contributions to −141.5 mm/s for bending and −43.8 mm/s for earlier arrival.

[CL739](../../scripts/continual/joint_moments.cjs) estimates pitch and lift from the same joint response. [CL749](../../scripts/continual/shaft_control.cjs) updates the angle request but retains this speed assumption. The replay motivates testing a separate face-speed response across plausible contact times against encoder-only and timing-only controls on new starts. It cannot establish that advancing a command would fail, since that changes motion before contact. The flexible response is assumed. No physical attribution, motor improvement or safety conclusion follows.

## Reproduction

Use the CL753 environment with Node and public Desk 65 at aa3cc1be. Verify hashes of eight source parts and replay the issued commands through the close of each third rise. About 7.08 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.flex_intervention
python -m pytest -q tests/test_flex_intervention.py
```
