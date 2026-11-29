# Prospective local motor experiment with occlusion-tolerant credit

This experiment tests whether an observed post-contact ball movement can teach which small, encoder-controlled action to use on a later weak offer. The original centered arm and ordinary continuously randomized, physically reactive opponent stay unchanged. The test does not copy an archived stroke, add a privileged contact sensor, rewind a receive, or alter scoring.

## Motivation and preflight

TT215 observed many more actual action effects using separate ball trajectories before and after short camera occlusions. But only two of those 23 well-observed pairs changed real payment, and both spoiled stock successes. Wider observational data cannot supply controlled weak-offer gradients by itself. TT208 also produced only one material optical difference among six differentiated matched actions. This study replaces a globally accumulating residual with independent local treatment means from deliberately balanced practice. [TT215](../tt215_local_effect_support/README.md) · [TT208](../tt208_single_stream/README.md)

The two signed motor directions come from the stock model's instantaneous own-encoder Jacobian. One steers paddle face yaw with supporting lateral movement. The other lifts face pitch and supports the forward/upward swing. A small ridge keeps both from using singular encoder directions, and a common smooth rate envelope adds each as a direct joint command. Normal position, root slew limits, gripper and actuator torques do not change. In 280 archived actual decision ticks the two bounded directions had scaled median action projections of 1.136 in yaw and .270 in lift, with median absolute cosine .262. Historical alternatives demonstrably achieved variation along both geometric channels during those same receives. These are actuator authority checks, not prediction of a score.

Both 60 Hz half-phases of the saved 120 Hz actual TT75 stereo traces passed the preflight. A slightly longer arc-fit window recovered 46 of 47 real contacts with no false detections on nine no-touch arms, including both arms of all 23 signed comparisons. Median paired vector error was .034–.038 m/s and every paired optical vector pointed in the same half-space as independently archived native changes. The practice tap can render one extra stereo measurement on an odd command clock after the actor admits an attempt. Its post-contact measurements do not feed the controller's original observation stream. The ordinary held actor needs no extra images. [Read-only preflight](inventory.json)

## Chronological equal-dose trial

Both conditions start with the same frozen trained ordinary body controller and an empty local table. There are 44 new complete practice points per condition with fresh ordinary opponent seeds and no restart. The roster is intentionally rich in formerly weak and paid low launches, with routine controls. Historical labels choose this practice mix only. Observable inbound lateral movement chooses one of two cells. An established robust stock plan protects that flight. If no robust plan exists at the eligible early decision, each actor may perturb at most one approach in each actual point. Any newly reliable stock plan shuts the perturbation off. Each four-opportunity randomized block explores both signs of both directions. The fifth admitted opportunity may use the best previous supported local action. These exploitation outcomes are not slipped into the randomized estimate.

Each actor updates only after the actual point ends. Both receive the measured actual legal-return reward and an actual answered-return increment. The comparison arm has no access to optical credit in choosing a treatment. The signed arm also uses the observed movement relative to prior release-disjoint paid departures. Unknown optical response does not count as a physical loss or as zero movement. A candidate licensed for held play must have physically executed and earned an actual legal and answered stroke in prior practice. All paired common-root or matched-reward comparisons are computed by the reporter, never given to the learner.

The sealed first stage is 18 full points per arm. The physical authority, observation and routine controls must pass before the remaining 26. Only adequate signed physical evidence in both cells, actual prior legal-and-answered acquisitions, visible misses and preserved routine qualify a fixed actor. The three-arm held comparison is eight entirely unfiltered release-disjoint complete points, fixed before training. A real answered improvement on an exactly common incoming, whole-point advantage and an independent native CAD replay are all needed before making a retained-gain claim. [Sealed protocol and all release hashes](protocol.json)

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m pytest -q tests/test_tt215_local_effect_support.py tests/test_tt221_local_boundary.py
python -m scripts.experimental.tt221_local_boundary run
```

The checked-in protocol is immutable. A pending actual point cannot be silently repeated after an interruption. Assessment and independent mechanical verification are admitted by measured results.
