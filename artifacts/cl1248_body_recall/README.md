# CL1248 · Remembering a response and assuming it still applies are different decisions

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/body_recall.py) · [Replay](../../scripts/continual/body_recall_score.py) · [Results](results.json) · [Tests](../../tests/test_setup_match.py)

Repeat [CL1247](../cl1247_first_motion/README.md) chronologically. Six simulated histories use the same eight recorded commands under two starting orders and three disturbance conditions. Exchange actuators for movements four through six and restore them for seven and eight. The actual recorded history has no imposed change. After five intervals predict the next three-read displacements through the rest of that activation on given commands. Each movement has equal weight. No motor action or future encoder feedback during scoring.

Maintain seven candidate response fits. The initial kernels remain available for identification. Score absolute errors across all overlapping three-interval windows and scale their mean by the number of disjoint windows in encoder-count units. Retain 80% of prior probability and distribute 20% equally at each new attempt. Combine responses continuously. At the end distribute the full activation to the fits by posterior probability, using weighted least squares. Compare remembering these fits to remembering only which one worked last. The lock control commits to the most likely candidate after the first complete activation.

| Memory | Real later ° | Simulated later ° | First switch ° | Restoration ° | Next after restoration ° |
|---|---:|---:|---:|---:|---:|
| Fits and probabilities | .1564 | .0927 | .1473 | .1054 | .0676 |
| Fits only | .1547 | .0919 | .1134 | .0954 | .0810 |
| Probabilities only | .1542 | .0993 | .1342 | .1089 | .0783 |
| Reset both | .1566 | .0991 | .1142 | .1036 | .0879 |
| One personal fit | .1575 | .1243 | .1741 | .1326 | .1069 |
| Lock after first | .1575 | .1259 | .1921 | .1241 | .0976 |
| Update every fit equally, retain probabilities | .1574 | .1175 | .1814 | .1277 | .0979 |

**Separate fits helped after a change.** Compared to resetting, full recall reduced error by .0064° over simulated attempts two to eight, and .0056° after excluding the best sequence. Compared to one carried fit the corresponding reductions were .0316° and .0299°. Updating all candidates equally lost much of this benefit. The highest weight matched the expected assignment in 42/48 simulated activations. All six misses occurred on the first change. Resetting probabilities and keeping fits recognized all 48. It also had worse lift error overall on later offers, 1.10 vs 1.07 mm.

On Desk 65, retaining probabilities recovered the expected assignment on all eight movements vs five after reset. Full recall barely improved joint error over reset and increased lift error from 1.47 to 1.53 mm. This is weak support for the extra complexity on one unchanged arm. Test retained fits with a fresh decision during play on a changing body. Earlier simulated results used only one actuator order per session.

Run `python -m scripts.continual.body_recall_score`. Python CPU 1.88 s excluding Node. The numerical outputs matched an earlier run before the CL1247 module rename.
