# SO-101 next research session

On `real-bouncing`, use the [shared learner plan](REAL_BOUNCING_TRANSFER.md#a-research-program-for-one-learner)
with [CL694](../../artifacts/cl694_encounter_repeat/README.md) and
[the latest physical evidence](../../artifacts/real_bouncing/desk65/README.md).
The [cloud message](REAL_BOUNCING_TRANSFER.md#message-for-the-cloud-thread) is for a future session.
The original plan below remains useful for attribution and retention tests.

Prepared 13 December 2026. The user resumed research on December 14. See [current objectives](2026-12-14-continual.md). This document is preparation for a future session. It does not start a run, allocate new releases or change the goal.

## Primary question

**Can a direct joint learner improve from one ordinary experience, apply that improvement to a different arrival and retain prior skills?** Treat rapid table tennis as the main test and changed-physics bouncing as the transfer test. Preserve the standard controller. Allocate most effort to the shared learning mechanism and evidence about what it learns. A longer rally by itself is insufficient evidence of learning.

Start from the [short decision record](continual-decisions.csv), [scoring tool](../../scripts/continual/score.py) and [replays](../../artifacts/so101_replays/README.md). The [handoff](HANDOFF.md) is a reference for specific results. The full research checkpoint is `43c808cd`. The [standard controller](../../scripts/experimental/so101_online.py) and [shared camera player](../../scripts/experimental/so101_shared_camera.py) remain available unchanged. The archive consists of separate controllers, assemblies and tests. Keep each result attached to its actual configuration.

## First experiment to consider on resumption

**Test a shared predictor of the effect of a movement before making another policy change.** The predicted effect of a strike was more useful than incoming similarity in TT885–888. In TT2372 the new archive recalled every stored movement and still erased 21 earlier wins. In TT2383 the end-of-drop estimate worsened all four first rises. These motivate learning *when* prior experience applies.

1. **Measure prediction before updating.** From the current camera track, joint readings, references, recent changes and executed movement, predict a short-horizon change in measured paddle motion and, when visible, ball motion. Use a small recursive linear model with regularization and an explicit uncertainty estimate. The same interface should work on both tasks. Compare to a simple constant response and a fixed model. Keep the established motor unchanged in this screen. Distinguish initiating contact with a falling ball from meeting a rising or previously struck one using observed history.
2. **Learn from failures without inventing rewards.** Update body prediction even after an unobserved departure. Mask missing optical targets and report coverage by outcome. A camera dropout cannot be labeled a stationary ball. Update the success estimate from the actual award or arm fault. Preserve the sign of prediction errors. Only two of twelve failed rapid contacts had an outgoing packet in TT2320. Reject any proposal that implicitly relies on that packet always being available.
3. **Check transfer on one pass.** Use saved public records first. Keep each launch group together, preserve within-group order, withhold later launches and prevent repeated teacher attempts on one arrival from counting as independent experience. Train on table observations only before the first bounce test. Compare carried parameters with a frozen table model, an updating cold model, reset and the simple constant. Remove one feedback sign at a time. Use teacher or simulator information solely for training diagnostics and independent grading. Predeclare the observation windows, exposure budget and splits. Fit scaling on training data only.
4. **Proposed stop rule.** Before any fitting, choose a measured target and preregister the comparison. As a screening default, seek at least 10% less mean absolute error over the first five eligible predictions per held launch group versus both frozen and cold, with the gain still positive after dropping the most favorable group. Report first exposure separately and keep missing targets visible. If the inputs have too little information, change what is observed. If prediction improves but commands cannot change, investigate control authority. Avoid a series of near-identical gain sweeps.
5. **Test behavior only after a useful prediction.** Issue one bounded joint correction with no rollout. Hold the motor, camera, compute and experience budget constant across controls. Compare the first differing command at identical physical prefixes, then whole fresh games. Measure actual wins gained, wins displaced, immediate losses, contact types, partner misses, placements, angles, speed, height, timing, consecutive switches and fallback. Test whether earlier recovery from the previous stroke makes a difference on deep replies. Treat independent fresh replication as stronger evidence than a new record.
6. **Test retention away from practiced inputs.** Use A → B → A with identical prior evaluation probes plus independent fresh starts. On the same corrected assembly, assess the first drop under unseen dynamics, followed by a table revisit and a second drop. Include both repeated and changed conditions. Keep a separate first-descent estimate as a control against using the last swing of a long rally. Compare with 0.8 rebound and 50 ms lead. Separate learned priors, within-drop adaptation and memory across drops. Report uninterrupted flights, first-rise error, early flight errors, failures and time limits. A task switch with isolated memories checks preservation. To claim shared learning, ablate the shared state.

These are proposed research decisions, open to revision before seeing new outcomes. No threshold above changes the user's qualification criteria. Do not optimize the model on the few examples selected for the videos.

## Claims to keep separate

| Question | Comparison | Failure signal |
|---|---|---|
| Did the motor improve? | Same memory, old vs new motor | Gains vanish on new starts |
| Did deployment updates help? | Same trained motor and prior, online vs frozen | Identical decisions or gain confined to one trajectory |
| Did earlier experience help? | Same update rule, warm vs cold and reset | Same early performance or a single lucky run |
| Did each sign of feedback help? | Full vs success-only and failure-only | Better prediction without better play |
| Was another skill retained? | Previous wins vs reissued wins, split by practice overlap | Exact recall hides displaced earlier wins |
| Did knowledge transfer? | Table prior vs simple and cold controls at matched exposure | Dedicated task design or changed hardware explains the result |

A score delta after the first divergence can include many easier or harder subsequent shots. Report those separately from direct saves. A missed opponent reply preserves the streak, the next serve is worth zero, and only an arm failure ends a complete start. Preserve native physics, public observation boundaries, no backpropagation and no deployment planner. [Original qualification criteria](2026-12-11-so101-review.md#qualification-agreed-with-the-user) still apply to the broader task. TT478 already passed on the original assembly. The wide partner remains unqualified.

## Run the comparison without the simulator

From the repository root, use `.venv/bin/python -m scripts.continual.score` to reconstruct historical contrasts. This reads saved summaries and the earlier retention panel without generating new samples. Use `.venv/bin/python -m pytest -q tests/test_so101_continual_score.py` to verify them.

For new panels, pass a JSON path to the same command. The following miniature example illustrates the input. Each row represents one completed matched start. Within the start, record each prediction before updating from its outcome. Rows stay in actual exposure order. Use unique assignment fingerprints. Add roles such as `wins_only` and `faults_only` in every row when available.

```json
{
  "early": 1,
  "target": 30,
  "starts": [
    {"id": "first", "scores": {"carry": 4, "frozen": 3, "cold": 4, "reset": 4}},
    {"id": "second", "scores": {"carry": 31, "frozen": 30, "cold": 20, "reset": 28}}
  ],
  "acquired_ids": ["movement-a"],
  "probes": [
    {"id": "movement-a", "before": true, "after": true},
    {"id": "other-prior-win", "before": true, "after": false}
  ]
}
```

The tool reports the first score, early and full windows, pairwise differences, threshold crossings and the total delta after omitting the best pair. This last quantity is a sensitivity check. The optional probe records separate rehearsed and other prior inputs. The historical adapter also reads the first matched decisions from independently verified reports. Live verification, stopped games and missing controls remain the responsibility of the experiment runner.

## Research direction and cost

- Keep one primary director responsible for choosing the next important question, checking the code and reconciling evidence. Normal cost-conscious usage is in effect. Use Sol for a bounded implementation or independent check when that saves work. Reserve a fresh Astra perspective for a distinct mechanism, a consequential interpretation or a genuine stall. Ask for its hypothesis and falsifier before sharing the director's preferred explanation. Reuse an experienced agent for continuity where valuable. Avoid parallel agents testing neighboring parameter values.
- Start with one main mechanism and one decisive control. Budget shared CPU workers independently of agent count. Prefer cached public observations and exact matched prefixes before full simulation. Reuse a branch only after checking all active commands, state and outcomes. Keep fresh rosters sealed until a change warrants them.
- Record a decision per hypothesis family in [the ledger](continual-decisions.csv). Record the originator, reviewer, model, CPU seconds, usage if actually observable, result and promotion decision. Use unknown for unavailable accounting. The two legacy CPU figures cover the primary run including verification, not the cost of all controls or agents. Once a family fails, reopen it only with a concrete change in the information, action space or causal hypothesis. Review the evidence before launching more variants.
- Put new reusable logic in `scripts/continual/` or a small task adapter. Keep expensive simulator imports out of scoring. Avoid modifying hash-pinned studies or extending deep import chains. Keep one report and protocol per question, preserve negative results and isolate reusable components before proceeding. Update the short decision record and handoff at each checkpoint.
