# CL1674 · When does the previous movement justify another opening?

Use previously opened development records. No sealed release, live player, hardware,
calibration, motor setting, deployment or qualification change. Work before and
after a public activation on fixed films only. The original activation, observation,
expiry and write limits apply. A movement can invalidate its borrowed images.
A score on these films needs an independent test with active cameras.

## Proposal

CL1667 pooled the practiced value of each movement across paired arm responses.
CL1636 attempted to recover response-specific phase choices using a linear
interaction. Here estimate which response better explains the actual previous
movement, then change the **value of each opening with a later choice still
available**, inside CL1667's existing continuous rate learner. This also changes
the continuation value. Keep ordinary body learning intact.

Use only CL1667's earlier CL1502/1508/1519 practice and existing reward tables.
For each matched pair, retain both incremental response models after the ordinary
carrier movement. Determine the donor's continuation for each opening with the
same held-launch-out pooled values as CL1667. For the opening residual use the
paired difference in practiced powered streak under that continuation. For the
later choice use the paired difference for that specific action. Center within
pair and use CL1667's 3.8 value units per hit. Stored scores are practice
supervision only. No new reward is learned during testing.

For each donor pair independently, predict the learner's observed encoder changes
from its issued increments. Compare the first nine intervals of an activation,
in counts, clipping absolute errors to three and dividing squared errors by
twice 1.5 squared. Keep the sum over joints and intervals with half retention
between active movements. Softmax over the pair weights their two centered
values. Also test memory restricted to the most recent completed activation.
No retrieval on the very first movement. No setup index, hidden response, timing
offset, ball parameters, outcome label, search or gradients in the decision.
No transfer claim from a held-out skill. The motor has practiced bouncing.

## Comparison

Use the six chronological offers on each of four CL1652 carry and four CL1668
flexible films. Replicate CL1667 flexible scores before interpretation.
On both sets reissue the actor under the original response, exchanged shoulder
and elbow shapes, a switch to the exchanged response on offers 3–4 followed
by restoration, and CL1614's earlier Desk fit, delayed fit and rotation. Preserve
resting gains. Variations of the same release stay paired and dependent.

Compare the updating learner with the extra evidence erased (CL1667), with
the new evidence reversed within pairs, most recent only, and CL1667 reset and
fixed. Also separate changes to opening versus continuation. Give each player
its own history. Record activated offers, powered hits before expiry starting at
impact two (>50 mm/s and ≥45 mm), scores at 40 and 50 mm, pairs, longer runs,
first offer and subsequent scores, prior wins displaced, per-installation
omissions, and movement including reversal counts and post-expiry travel.
Test effects of ±10 ms ballistic shifts with commands fixed. Request active
replication only for a gain on both nominal rosters versus erased, reversed,
reset and fixed that survives any single installation omission without
displacing a prior score. Check novel response shapes and movement before any
recommendation.

On the public Desk 65 records fit no new response. Check whether the same
matching rule explains future observed movement at all, carrying 41–50
experience through 51–58. Compare predicted count change on the first nine
intervals under paired weighting, erased and reversed. Use the actual logged
commands and encoders with nominal read spacing. The Desk check is a diagnostic
of applicability. No counterfactual actual impact can be scored.

## Independent action opportunity

For grading only, evaluate the 21 × 101 CL1667 openings and continuations from
the CL1667 incoming observer on both nominal and exchanged responses. Advance
each history only with CL1667's actual choice on that response. Keep all other
camera, arm and scoring constraints unchanged. Compare sums of best scores per
offer with the same two choices for both arms, the same opening followed by a
separate continuation on each, and entirely separate choices. Compare at
nominal timing and using the worst of nominal and ±10 ms for each movement.
This hindsight comparison uses simulator outcomes. Never feed it to the
learner. It asks how often two bodies actually require distinct choices given
the exact arrival, even for someone who knows all the outcomes. Keep this
separate from the value of experience for a learner uncertain about arrival.
