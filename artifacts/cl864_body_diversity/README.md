# CL864 · Varied training improved prediction and missed the movement target

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/body_diversity.py) · [Action](../../scripts/continual/body_diversity.cjs) · [Rooms](../../scripts/continual/diverse_rooms.py) · [Verification](../../scripts/continual/body_diversity_score.py) · [Results](results.json) · [Tests](../../tests/test_body_diversity.py)

**Stop this update rule.** The varied learner predicted the next joint movement better than the narrow learner on identical commands. It gained one fourth strike, lost on total strikes and missed the movement and settling criteria. The wrong joint association matched both early scores. No evidence here that learning what varies among these synthetic bodies enables general adaptation.

## Eight fresh development drops and four waits in each arm

| Pitch prior | Updating | Second / pair / fourth | Active / near 16 cm | Median / longest | Open at 8 s | Error ° first five / all |
|---|---|---|---|---|---:|---|
| Broad | Yes | 7 / 5 / 4 | 44 / 15 | 2.5 / 24 | 1 | .0234 / .0585 |
| Broad | Frozen | 6 / 5 / 3 | 46 / 29 | 2 / 19 | 0 | .0276 / .1394 |
| Narrow | Yes | 6 / 5 / 3 | 54 / 29 | 2 / 23 | 2 | .0271 / .0872 |
| Narrow | Frozen | 6 / 5 / 3 | 50 / 32 | 2 / 21 | 1 | .0274 / .1391 |
| Generic | Yes | 6 / 5 / 5 | 38 / 9 | 3 / 23 | 1 | .0290 / .0526 |
| Permuted broad | Yes | 7 / 5 / 4 | 38 / 9 | 2.5 / 23 | 1 | .0234 / .0586 |

The prediction column is separate replay on the broad learner's public history. Each entry averages mean absolute error per accepted release during authorization, including any still intervals. Reconstruct each observation by a dense posterior solve before updating. Every role missed 86407. All waits remained at their prepared references. Frozen applies only to the pitch response. Table tracking, vision and other computations remain active. The extra fourth on 86409 supplied the entire positive learning interaction. Excluding its best gain in total active hits, broad trailed frozen by 19 and narrow by 11. Six records were still open. See CL865 for the separate extension.

| Model | Measured jerk/speed | Reversals per moving second | Median excursion after expiry ° | Turns after expiry |
|---|---:|---:|---:|---:|
| Broad online | 695 | 17.65 | .080 | 4 |
| Broad frozen | 634 | 15.29 | .019 | 3 |
| Narrow online | 608 | 17.14 | .080 | 4 |
| Narrow frozen | 646 | 17.65 | .057 | 3 |
| Generic | 652 | 14.55 | .085 | 4 |
| Permuted | 691 | 16.80 | .180 | 5 |

Use the matched first two seconds after release for movement, and the 500 ms after expiry on five common stops. The worst excursion was .115° for broad online and .158° for broad frozen. Median excursion and whole-play reversal rate worsened over frozen.

## What was learned

For each of 24 CL651 carry games, rescale and round issued pitch reference increments in pairs to the desk clock. Replay the same 4,187 intervals per treatment under a single synthetic impulse response or eight combinations of gain, delay and recoil, each used three times. Recover eight coefficients per joint by regularized least squares from issued increments and rounded encoder changes. Save the mean and full covariance across games, with a shared variance floor. Apply rank-one updates to this 24-dimensional model from each newly delivered encoder measurement, including preparation and unrewarded movement. This can update predictions about a different joint before that joint moves. Cyclically permuting the entire prior is a weak control when responses are similar. Every offer starts at the assigned prior. No across-drop skill retention claim.

This isolates one learned component in an assisted simulator. Both donor arms get the same previous table player, existing bounce controller, synthetic tilt adjustment, wrist cue, ball radius and estimated exposure timing. Setup parameters stay in the evaluator. The actuator model family at test differs from the training filters. Its outer joints still have simplified lag. Four rooms combine new drops, grip tilts, two body responses, blade types, sensor conditions, changed wrist bearing and clustered missing wrist detections. The masks use stamp time, independent of permission. For the seven broad activations wrist marks were missing on 15/54 readings at 200–450 ms and 35/63 at 450–750 ms. [CL862](../cl862_wrist_evidence/README.md) recorded 9/63 and 30/67 on the real setup. This is a stress case. The absence patterns are synthetic and the rooms are development data.

The experiment separates the learned body estimate from the joint readout. A related [locomotion implementation](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym_learn/ppo/actor_critic.py#L158-L168) conditions action on a latent estimate from observation history. Here the estimator uses public joint receipts and matrix updates. There is no privileged teacher or gradient training of the response estimator.

Use the CL861 environment with EGL for calibration. Recorded Python CPU time was 18.83 s for calibration, 332.95 s for generation and 39.77 s for final verification, excluding Node, tests and diagnostic reruns.

```sh
python -m scripts.continual.diverse_rooms
python -m scripts.continual.body_diversity
python -m scripts.continual.body_diversity_score
python -m pytest -q tests/test_body_diversity.py
```
