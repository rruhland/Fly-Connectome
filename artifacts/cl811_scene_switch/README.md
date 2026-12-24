# CL811 · Earlier views helped pairs but failed to extend the sequence

[Protocol](PROTOCOL.md) · [Simulator](../../scripts/continual/scene_switch.cjs) · [Histories](../../scripts/continual/scene_switch.py) · [Verifier](../../scripts/continual/scene_switch_score.py) · [Results](results.json) · [Tests](../../tests/test_scene_switch.py)

**Stop expanding the strongest-match archive.** On 24 repeat encounters, the learner doubled the number of active second and third contacts together. It gained two sequences through fourth and displaced two. Retaining the earliest usable match to the current view tied the pair count and held one more sequence through fourth. More observations per room have yet to earn their cost in extended play.

The simulated arm alternates between two rooms on eight releases in each of four new histories. Two viewpoints per room with camera rolls drawn from +5°, −8°, −2°, +9°. Grip varies over ±2° and level, restitution over .69, .78 and .84. The external camera and gripper view change together. Each history includes a held descent. Use [CL807](../cl807_scene_ready/README.md) preparation from rest, two-second play and public memory, retaining [CL753](../cl753_repeat_settling/README.md) of either polarity or zero. Add [CL810](../cl810_phase_motion/README.md) joint timing of alternating signs, or remove or invert just that component. Use a fresh mechanical start per offer. This is a texture-rich scene with a reliably visible static tool. No setup or actuator identifiers enter the control calculation.

| 24 familiar offers | Mean error ° | Active 2 / pairs / through fourth | Active / in band | No active | Ended near Ready |
|---|---:|---:|---:|---:|---:|
| Reset | 1.33 | 14 / 5 / 5 | 34 / 14 | 10 | 5 |
| Last informative, registered | 1.39 | 14 / 5 / 3 | 28 / 10 | 10 | 5 |
| First informative, registered | .93 | 16 / 8 / 7 | 44 / 16 | 7 | 5 |
| Oldest supported match | .77 | 16 / 10 / 6 | 41 / 15 | 7 | 6 |
| Strongest supported match | .80 | 16 / 10 / 5 | 37 / 11 | 8 | 7 |
| Strongest without timing change | .79 | 16 / 10 / 5 | 37 / 11 | 8 | 7 |
| Strongest with reversed timing | .85 | 16 / 10 / 3 | 35 / 11 | 8 | 7 |

The strongest method gained six pairs vs reset and displaced one. Net by history +1, +1, +1 and +2. By tilt +2, −1, +4. The stronger test requiring more sequences through fourth failed, as did the separate multiple-experience test. On all 32 offers reset scored eight pairs and seven through fourth, strongest 13 and seven. No new-room match. Each condition missed the same seven releases, three at first visits. The strongest got 21 matches and 25 informative flights. No held activation or relative write, no early grants. Best sequence five. Three of 24 later strongest flights were open at the limit.

On familiar visits, median play jerk per speed rose from 690 to 759 s⁻² with strongest vs reset, just below the 10% flag. Reversals per active second fell from 15.93 to 15.50. Median travel after permission expired fell from 1.99° to 1.62°. The stronger mechanical check is the same bank with no timing perturbation. Jerk per speed was 589 s⁻², and 683 s⁻² with inverted timing. Inverting the phase displaced two sequences through fourth. The same count of pairs can conceal materially different motion. These are synthetic perturbations. No physical inference.

All 252 role-offers (including 28 waits) used 143 distinct simulations. Reuse is confined to the same offer at the same timing and exactly identical preparation commands, reference and response. The same direct policy then receives the same inputs. Memory is updated independently using each role's own path. Reissue all actions and verify the actuator and contact path from saved observations for each role. Generation and replay used 588.76 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.scene_switch
python -m scripts.continual.scene_switch_score
python -m pytest -q tests/test_scene_switch.py
```
