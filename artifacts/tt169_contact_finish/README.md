# A newly reached rim contact still needs enough face to return the ball

TT162 introduced a real held blade touch on native release 8999, where the ordinary arm did not touch the same ball. The acquired contact was at 74.68 mm from the center of the 76 mm blade. This test preserves that exact training tape and the continuous reactive opponent, then adds only a small bounded joint perturbation at the first new causal optical window. It does not alter the stock actuator, paddle, or collision law. [Literal new touch](../tt162_causal_gap/first-touch-tapes.json.gz) · [Frozen anchors and transfer gate](protocol.json)

Two pairs of perturbations test local press toward the blade face and an approximately position-preserving face-axis change. The actuator response is fit separately for positive and negative reference changes from TT162's real paired and zero trials. This avoids assuming that the negative of a measured motion is available at a joint stop. Real legacy good-flight targets are post-contact outgoing effects measured optically on actual earlier paid strokes. They supply no command tapes to the learner. To read the weak 8999 rim deflection, the estimator fits a continuous bend from raw stereo points and checks that it occurs close to the encoder-derived moving blade. Actual contact time, true position, true velocity, and final referee outcomes are absent from that fit and from the candidate selector. [Actual earlier paid RGB labels](../tt40-contact-effect/paired-camera.json.gz) · [Press/face calculation and optical effect readout](../../scripts/experimental/tt169_contact_finish.py)

| Actual same-ball option | Blade patch radius | Public outgoing vy / vz | Legal return and opponent answer |
| --- | ---: | ---: | --- |
| Literal acquired touch | 74.68 mm | −2.84 / −1.47 m/s | No |
| Press minus | No touch | Unavailable | No |
| Press plus | 74.37 mm | −2.68 / −1.80 m/s | No |
| Face minus | 74.35 mm | −2.16 / −2.17 m/s | No |
| Face plus | No touch | Unavailable | No |

The two remaining touches genuinely altered the outgoing ball, but each still moved toward the learner and farther downward. Neither moved the ball more than 0.33 mm inward from its existing rim patch. Both opposite signs whiffed. Consequently there was no two-sided optical impulse estimate from which to choose a final correction, no paid practice result, and no eligible paired transfer run. The two separate prospective transfer cases remained unplayed under the frozen gate. This closes these particular local perturbations, not all possible legal motions at this incoming ball. [Actual native trials](contact-practice.json.gz)

An independent command-only replay reproduced every physical and requested-target event across the literal motion and all four probes. All 3,888 original native CAD samples were clear. On the three real contacts, the RGB-fitted departure was within .073–.088 m/s of separately audited native separation. Neither that audit nor the final legal outcomes selected any trial's command. [Exact native receipts](native-replay.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt169_contact_finish practice
python -m scripts.experimental.tt169_contact_replay
python -m pytest -q tests/test_tt169_contact_finish.py
```
