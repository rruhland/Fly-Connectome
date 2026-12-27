# CL1657 · Do the other two pitch encoders warn of a turn?

Exploratory development diagnostic on table-tennis at cc5711165b3440096fa1ca5a7a1c26402d126f41. The [CL849 histories](../cl849_shoulder_exposure/README.md) and Desk 65 trajectories were inspected before this plan. Six abrupt shoulder turns, three with unchanged pitch requests, all lacked a simultaneous material approach in that direction by either peer. Earlier studies include coupled command filters, local error memory and stopping distance. Test the **phase of measured coordination** as extra evidence about a reversal. No tuning on these events.

Use the read-only Desk 65 readings at aa3cc1bef6b0 in order. Start CL1406 with its table prior, learn on 41–50, grade 51–58. Independently repeat in each CL1652 carry installation from table, using the first offer for experience and grading all later offers. Count inactive offers. Use started, non-stopped exchanges. This is a different player and a different distribution of commands. No simulator history trains a real forecast. No changes to actions.

At a read treat an incoming step of at least two counts as material. For that moving axis classify both peers by priority

1. Either currently moving materially the same way.
2. Otherwise either moving materially the opposite way.
3. Otherwise both quiet for the first interval after at least one moved materially.
4. Otherwise already quiet, including no earlier movement.

Forecast an immediate opposite change of at least two counts. On completed approaches pool counts by peer phase for turns and nonturns across joints. Multiply CL1406 local odds by the class conditional phase likelihood ratio using one pseudocount per bin in each class. Treat this as a candidate reweighting, since CL1406 already has indirect information on peers. Preserve exact zero and one. Compare unchanged CL1406, phase delayed one read, phase from issued steps, frozen phase counts, counts started at scoring and cleared each activation. Keep the base updating identically to isolate the additional memory. All predictions precede the next observation. Clear unfinished intervals between activations.

Report all and held Brier loss, average precision with ties, true and false calls at .5 and displaced prior calls. Include first scored activation, first five intervals, by joint, peer phase and omission of single activations. A useful result requires 10% lower held Brier vs unchanged and delayed, a gain after any one activation omitted, no higher overall Brier and at least one new true held call without additional false calls or lost true calls. Separately assess added value of carrying vs resetting and freezing. No change to control on this evidence.

Check coordination under fixed commands independently. Reissue each Desk request to the [CL1271](../cl1271_response_shape/README.md) original and changed-elbow step responses at nominal 30 Hz, also with recorded read and completion times. Quantize positions to counts. For each recorded approach measure same-axis, same-sign and peer-phase agreement, immediate reversal matches, extra reversals, and error in next vertical displacement projected at the Ready tangent. Compare isolated moving joints with shared motion and inspect all six known turns. Timing and phase comparisons cannot identify a mechanical cause, true blade motion, stop safety or actual bounce success.
