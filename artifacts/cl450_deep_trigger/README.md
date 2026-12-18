# CL450 · A late choice worked from the common posture but rarely after folding

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/deep_trigger.py) · [Audit](../../scripts/continual/deep_trigger_score.py) · [Results](results.json) · [Tests](../../tests/test_deep_trigger.py)

**Stop this trigger.** Waiting in the CL377 common stance until an outgoing camera packet crossed 1.10 m toward the opponent allowed a teacher to restore five of six selected low shots. It lost all six ordinary wins. Beginning in a folded stance retained four ordinary wins but left only one stable low rescue with the same teacher. In that one case the trigger fired immediately at legal credit. The simple public preparation recovered none.

[CL443](../cl443_branch_posture/README.md) supplied the signs of pan and elbow plus a roll choice at the previous award. [CL447](../cl447_public_posture/README.md) struggled to infer those bits. This test deferred the decision to extend until the ball reached the last 27 cm of the opponent's half or beyond while still moving outward above .85 m/s. The threshold was chosen after inspecting the twelve selected cases. All six low rescues triggered and none of the six selected ordinary wins did. The broader archive exposed the selection bias. **44 of 70 previous wins on 15 of 17 launch IDs also triggered**, exceeding the limit of seven. All 70 had folded teacher labels. Exposure means the gate would have changed their preparation. Those 44 physical outcomes remain unknown.

| Preparation up to first inward packet | Low contacts | Low legal / stable | Ordinary legal / stable |
|---|---:|---:|---:|
| Original games | 3 | 0 / 0 | 6 / 6 |
| Common throughout | 6 | 0 / 0 | 0 / 0 |
| CL443 teacher at legal credit | 6 | 6 / 6 | 6 / 6 |
| Folded from credit | 0 | 0 / 0 | 4 / 4 |
| Folded, then late teacher | 2 | 1 / 1 | 4 / 4 |
| Folded, then public extension | 1 | 0 / 0 | 4 / 4 |
| Common, then late teacher | 6 | 5 / 5 | 0 / 0 |

The first three rows are pinned earlier results. Each condition has six selected low failures from CL375 and six demanding prior wins from CL377. Stability requires nominal legality and both ±1 mm vertical shifts six controls before rounded arrival. All interventions use common preparation before credit. The initial folded choice takes CL447's frozen pan and roll vote trained without any record of the same launch. The public extension sets pan opposite the outgoing ball's lateral position and selects the lower roll code. Both late teacher conditions use the actual successful bits at the first deep packet. All four conditions still get the privileged successful joint path at the recorded first inward time. These observations cannot be interpreted as unassisted play.

| Low case, player / launch / leg | Trigger ticks after credit | Ticks before rival contact | Public / teacher bits | Stable from common | Stable from folded with teacher |
|---|---:|---:|---|---|---|
| Frozen 3092 / 7 | 20 | 12.38 | 110 / 110 | Yes | No |
| Center 5777 / 3 | 23 | 8.50 | 010 / 010 | Yes | No |
| Frozen 15374 / 2 | 19 | 11.50 | 010 / 011 | No | No |
| Center 8648 / 2 | 15 | 17.63 | 010 / 010 | Yes | No |
| Center 10328 / 2 | 18 | 11.63 | 010 / 110 | Yes | No |
| Center 15710 / 1 | 0 | 4.00 | 010 / 111 | Yes | Yes |

The public preparation got the bits right on 3092, 5777 and 8648. The earlier folded posture still cost all three even with the late teacher. Both folded conditions lost the ordinary center cases 12247 leg 3 and 3092 leg 2. The pan or roll vote was incorrect on both. Deterring a false early commitment and maintaining the ability to return ordinary shots remain separate problems. The public choices were informed by these examples. The camera was held to historical timings during changed preparation. No continuing learner or live score.

Reissue each serve through recovery. Checkpoint there, preserve the native rival and check its contact, preceding credit and delivered legal return against the original events. No delivery changes or sampled clearance flags across 56 new physical branches. When the deep packet never arrived, the two folded switch conditions shared the identical folded action and outcomes. Reconstructed all commands through resolution including offsets, checked common prefixes, prior CL443 pins, and every cross-launch receipt vote. Native batch CPU 106.30 seconds on two workers, 67.15 elapsed. Audit CPU 1.09 seconds excluding imports.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.native_batch deep_trigger 0 1
.venv/bin/python -m scripts.continual.deep_trigger_score
.venv/bin/python -m pytest -q tests/test_deep_trigger.py
```
