# CL722 · Remembering both responses traded two gains for two losses

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/desk_memory.cjs) · [Panel](../../scripts/continual/desk_memory.py) · [Re-issuance](../../scripts/continual/desk_memory_score.py) · [Results](results.json)

**Stop carrying pooled statistics by default.** Four independent sequences A → B → B → A. All five policies got zero consecutive active seconds and thirds on their initial offers. Counts below are for the 12 subsequent offers, including one missed release per policy on the same offer. The second and third columns require actual upward speed above 50 mm/s and at least 45 mm rise. Every first contact was passive by this definition.

| State across process restarts | Active second | Active third | Consecutive second and third on B, B, A | Total active hits | Near ready |
|---|---:|---:|---|---:|---:|
| Joint timing and tool/ball response | 10 | 3 | 1, 1, 1 | 13 | 8 |
| Joint timing only | 10 | 4 | 1, 2, 1 | 14 | 10 |
| Tool/ball response only | 11 | 3 | 2, 1, 0 | 14 | 8 |
| Learn both from scratch per offer | 11 | 3 | 2, 1, 0 | 15 | 8 |
| Fixed joint advance and table coefficient | 11 | 3 | 2, 1, 0 | 14 | 7 |

Carrying both changed commands on all 11 activated later offers vs reset. In ten, the changed motion preceded the third contact. Two gains and two displaced wins gave no consecutive-hit gain. One extra return-to-A success came from one history. Timing alone had one extra success overall. These results do not justify merging updates into the table player or claiming an advantage of continual learning.

## What failed after a useful strike

Seven of the ten active second hits with both memories lacked an active third. One missed the disk, four met a descending face, two had insufficient upward speed (9.01 and 49.98 mm/s). Median second and third rises among contacts were 90 and 61 mm, well short of 160 mm. Ten tracks expired by 1.5 seconds. Median arm reversals were six vs ten with reset. Jerk per speed was 550 vs 589 s⁻² at 9.6 vs 11.5°/s. Late joint travel while a target stayed flat was 4.38° vs 3.44° in total. No general improvement in smoothness and no verified reset.

## What transfers

Start every offer from a fresh Node process, a stationary ready pose and the same CL694 table prior. Body memory is the [CL700](../cl700_execution_memory/README.md) issued-command error regression per joint. Response memory holds just two scalar sums from the [CL719](../cl719_observed_effect/README.md) estimator. The latter can affect commands after a first new optical outcome, since the current flight count starts at zero. Transient visual, execution and command histories reset. All nonfixed arms continue to update both estimates within a drop. There is no context selector. Camera placement, the permutation of shoulder and elbow response curves and the frequency of simulated compliance change together, hidden from policy. Release geometry and rebound vary as well. This cannot distinguish individual changes or demonstrate skill retrieval.

The [CL721](../cl721_identity_gap/README.md) visual check authorized no early writes. This is not an independent negative safety test. Every arm missed 72210. The simulator is the reduced rendered desk, with the same limited depth, assumed ball size and nominal kinematics as CL718. No physical, native or table-retention claim. Independent review by motor_review. The verifier checks all restored statistics, initial matched observations and actions, every subsequent write and every collision. Earlier CL718–720 scoring reproduced exact saved result hashes.

## Next discriminating experiment

Use matched simulated forks to learn how a small coordinated change in **issued** motion changes the later measured face velocity while it is returning. A previous stroke and a short flight both predict poor outcomes even without the new action. [Krishnamurthy, Wu and Syrgkanis, section 3.2](https://raw.githubusercontent.com/mlresearch/v80/gh-pages/krishnamurthy18a/krishnamurthy18a.pdf) center action features by their conditional expectation to distinguish action effects from context. [CL383](../cl383_earned_vote/README.md) previously tested this idea for assigning credit among table examples. In simulation, evaluate matched bounded alternatives at the same available prefix and compare their public outcomes. Test whether differences generalize to unseen releases before selecting a correction. Do not apply the paper's bandit guarantees to delayed trajectories, assume logged deterministic actions identify alternatives, or perturb the physical arm. Keep passive flight and reset controls.

## Reproduce

CL711 environment with Node 24 and public real-bouncing object. The panel used about 261.39 Python CPU seconds excluding fresh Node processes. The verifier alone runs with the saved cases and table prior.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.desk_memory "$k"
done
python -m scripts.continual.desk_memory_score
python -m pytest -q tests/test_desk_memory.py
```
