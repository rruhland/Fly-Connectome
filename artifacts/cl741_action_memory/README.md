# CL741 · Transferring command persistence smoothed motion and lost strikes

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/action_memory.cjs) · [Simulation](../../scripts/continual/action_memory.py) · [Verification](../../scripts/continual/action_memory_score.py) · [Results](results.json)

**Reject this controller.** Actual reversals fell from 16.5 to 12 and jerk per speed fell 20% versus [CL739](../cl739_joint_moments/README.md). Active sequences from second through fourth fell from seven to three. The prior displaced four such runs and gained zero. The ablation with zero correlation kept four. Smoothness by itself does not meet the objective.

| Controller | Second | Pairs | Through fourth | All active | Near ready | Reversals | Jerk / speed, s⁻² | Maximum steps within 32 ms of next actual impact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL736 early | 14 | 10 | 5 | 29 | 6 | 13 | 703 | — |
| CL739 online | 10 | 8 | 7 | 29 | 2 | 16.5 | 686 | 50/51 |
| Table correlation | 11 | 8 | 3 | 25 | 3 | 12 | 549 | 12/49 |
| Zero correlation | 8 | 7 | 4 | 24 | 3 | 15.5 | 694 | 10/56 |
| Table correlation, frozen response | 10 | 5 | 1 | 17 | 2 | 14.5 | 610 | 12/58 |

Eight reused CL739 releases on two blade models. Same two missed offers and no premature starts. Among the 60 readouts predicting an impact within 32 ms, the new model made zero maximum steps and zero adjacent reversals over the two-count threshold. Twelve maximum steps and ten such reversals remained among 49 readouts actually inside that window. Qualifying counts differ because flights change. Frozen refers to encoder response only. Median actual speed was 13.8°/s vs 15.0 in CL739. Some improvement in smoothness could come from moving more slowly. Actual reversals and jerk alone met the screen against early. End readiness missed by one beyond the allowed two losses.

## Intervention

The [CL636](../cl636_action_sense/README.md) native table corpus includes faults, demonstrations and correlated branches. Apply the original reference limits before estimating the uncentered lag-two regression of all joint reference changes within each valid 60 Hz branch. Pool 23,366 vector pairs. The estimated persistence over 1/30 s was .870882. Applying it to successive 30 Hz commands assumes that the temporal correlation of table command increments transfers across actuator clocks and body poses. No desk fitting or replay of a table sequence. It is an assisted training corpus.

[Paraschos et al., Probabilistic Movement Primitives](https://papers.nips.cc/paper/2013/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html) inspired the covariance conditioning. I inspected [DFKI's implementation of position conditioning and velocity covariance](https://github.com/dfki-ric/movement_primitives/blob/main/movement_primitives/promp.py). CL741 uses a scalar autoregressive prior for each command change. Sum discounted response coefficients to form the two-output covariance and condition the current increment on desired pitch and velocity. Each decision returns a single direct joint change. No phase template or planned sequence. The original CL739 regression is recovered with zero correlation and an attainable request beyond one exchange.

The intervention also caps requested speed by an optimistic upper bound from learned response magnitudes and the allowed increments, and decays the previous increment during the last forecast exchange. The timing and decay are explicit assumptions. The zero-correlation arm has both changes. The smaller late steps are largely reproducible without table memory. Avoid attributing them to learning. The estimated blade speed still derives from the nominal arm model and cannot account for unknown compliance on its own.

## Reproduce

Run under the CL711 environment, Node 24 and the pinned public real-bouncing Git object. About 158.23 Python CPU seconds excluding Node for new images. Reference verification replays all of CL739 and checks all paired command prefixes.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.action_memory "$k"
done
python -m scripts.continual.action_memory_score
python -m pytest -q tests/test_action_memory.py
```
