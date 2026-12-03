# Direct control with memory of recent camera and joint motion

A fixed recurrent sensory memory and a ridge readout learned from 8,199 signed joint-action examples from 80 earlier practice games. During play the arm emits one feedback command per tick. Inputs are the available stereo ball estimate, joint angles, reference and encoder changes. The estimator learns corrections to the existing direct movement field, with 55% authority in the incoming phase. Training examples are taken before contact from actually returned, powered-answered deliveries. Real teacher and pupil examples both contribute. The comparison uses a trained, frozen policy with no near planner or backpropagation.

| Opponent and starts | Original legal returns / deliveries | History controller | Median, before → after | Games reaching five, before → after |
|---|---:|---:|---:|---:|
| Wider, 16 reused development starts | 12/27 | 27/43 | 1 → 1 | 0 → 1 |
| Wider, 32 prospectively assigned fresh starts | 41/71 | 44/74 | 1 → 1 | 1 → 2 |
| Harder mixed opponent, 24 published starts | 9/32 | 8/31 | 0 → 0 | 0 → 0 |

The fresh wider comparison includes eight requested opening targets per lateral quartile. All 32 actual opening deliveries matched exactly. Three previously missed openings became legal and three previously legal openings were lost. Both policies had 14 zero-return points. Performance differences on the development set overstate the benefit on fresh games. The experiment tests the combined learning procedure; it does not isolate the contribution of recurrence from the training data. [Fresh results](fresh/comparison.json) · [Broader opponent](mixed/comparison.json) · [Practice sources](protocol.json)
