# CL1653 · Learning to rank returning ball detections

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/candidate_match.py) · [Evaluation](../../scripts/continual/candidate_match_score.py) · [Predictions](results.json.gz) · [Tests](../../tests/test_candidate_match.py)

**The learned comparison preferred the original center more often than the scaled wrist prediction on both panels. It also accepted more false marks.** Earlier drops gave no consistent advantage. Keep the classifier out of the player.

## Self-supervised correspondence

Practice on three [CL1530](../cl1530_stopping_play/README.md) rooms, withholding the corresponding room from each evaluation. The visible ball supplies one positive example. Add eight independent displacements at random angles with distance uniform between half and two and a half paused radii. Assign equal total weight to the real point and the eight negatives. Accumulate regularized least-squares moments to predict +1 or −1. Use the midpoint as the cutoff. No backpropagation, external labels or test shifts in practice. Ordinary visible centers can be wrong, so this form of supervision can inherit tracking errors.

Measure disagreement with horizontal continuation and three vertical projections. Continue the earlier slope, add gravity or allow a bounce at the measured face with a nominal .7 ratio. Include the fraction of the interval after the estimated collision. The two-camera classifier also reads skew-corrected vertical displacement from the wrist. Compare Gaussian similarities at widths .25, .6 and 1.5 paused radii. Inputs use the earlier external center, preceding visible motion, wrist measurements and face measurements. The external position between the anchor and the candidate is omitted. No training label from that read or later can inform the current choice. Only fully visible adjacent examples teach the next comparison. The current and preceding missing-side opportunities provide no lesson. Each challenge uses the original trajectory.

## Results

Each comparison shifts the same received mark in one cardinal direction by one or two radii. Each scenario has a genuine center and eight independent substitutes. Order gives the number of comparisons where the genuine center scored higher with half credit for a tie. Best gives the number beating **all four** nearest substitutes. True and false count admissions at each model's own registered cutoff. The scaled wrist test uses the [CL1651](../cl1651_gap_identity/README.md) one-radius disk. One of the 24 newer returns lacked an aligned earlier wrist feature and this comparator abstained, tying the ordering.

| Model | CL1649 order / 96 | Best / 12 | True / false | CL1652 order / 192 | Best / 24 | True / false |
|---|---:|---:|---:|---:|---:|---:|
| Scaled wrist | 84 | 4 | 8 / 20 | 154 | 4 | 12 / 29 |
| Side classifier, updating | 87 | 6 | 11 / 35 | 170 | 12 | 16 / 56 |
| Both frozen | 88 | 7 | 11 / 32 | 168 | 12 | 15 / 49 |
| Both reset between offers | 88 | 7 | 11 / 31 | 168 | 12 | 15 / 49 |
| Both cumulative | 88 | 7 | 11 / 31 | 167 | 12 | 16 / 53 |

On [CL1649](../cl1649_measured_gap/README.md), cumulative beat the wrist ordering in three of four setups. It retained two of three reversals but never ranked the genuine reversal ahead of all nearby substitutes. On [CL1652](../cl1652_gap_transfer/README.md) it retained five of eleven reversals and ranked two best. Earlier offers added one retained point and four false admissions overall there compared with reset. Among 36 separate oblique shifts, cumulative accepted five and wrist accepted one. A different cutoff would trade off errors and would need a new test. The experiments include repeated measurements within a release and correlated displacements. Counts describe these particular challenges.

If a detector supplied multiple genuine candidate locations, ranking might inform a future comparison. The current detector supplies a single observation. These scores cannot justify treating that observation as the right ball, particularly near reversal. No commands changed and no real device was involved.

Reproduce with `python -m scripts.continual.candidate_match_score` in a copy without the result and `python -m pytest -q tests/test_candidate_match.py`. Recorded CPU 1.61 seconds.
