# CL231 · How much of a requested motion reaches the paddle?

[Protocol](PROTOCOL.md) · [Trials](../../scripts/continual/path_response_trials.py) · [Response](../../scripts/continual/path_response.py) · [Scoring](../../scripts/continual/path_response_score.py) · [Data](results.json)

Borrow a successful joint path, retime it and shift it for the new arrival. The question is how well the arm realizes that shift. Learn the difference between requested and achieved joint displacement at the scheduled encounter. Compare the source and newly commanded reference over 17 samples aligned on their respective strike times, including clipped motion, speed, reversal, phase, pose and timing. Fit five regularized linear models by accumulating outer products from public encoder measurements. No action search. No current shot outcome enters the prediction.

Use the CL225 practiced bank and camera model. Four distinct paths on each of 103 earlier practice cues exclude the destination launch in retrieval. The bank and observer themselves have access to the practice set. Test on [CL227](../cl227_successors/README.md), 62 cues from disjoint launches. All 103 practice controls and all 248 test actions reproduced their native approaches and nominal labels. Reconstructing commands from the replay cut instead of the stored public reference agrees within 1e−10. The scoring map takes both sets of encoder readings into paddle coordinates with the same learned kinematics. This does not measure calibration error or impact velocity.

| Predicted displacement | A center mm / normal error | B center mm / normal error |
|---|---:|---:|
| Zero | 49.48 / .0922 | 55.42 / .1081 |
| Requested in full | 26.23 / .0669 | 37.08 / .0909 |
| Commanded reference at encounter | 26.59 / .0686 | 37.13 / .0921 |
| Mean of six latest references | 25.41 / .0650 | 36.21 / .0902 |
| Eight cues, 28 usable strokes | 22.46 / .0562 | 30.06 / .0727 |
| One per cue, 98 | 21.77 / .0533 | 32.04 / .0744 |
| Successes, 255 | 20.83 / .0525 | 29.00 / .0667 |
| Mistakes, 140 | 22.27 / .0556 | 31.56 / .0701 |
| Both, 395 | **20.34 / .0511** | **28.91 / .0630** |

Means across available strokes. Normal error is Euclidean distance between unit vectors. Median / 90th percentile center errors for the full model are 17.3 / 42.1 and 22.1 / 57.7 mm. The full rule met the 20% threshold on both panels. Practice counts differ. Among first choices the pooled mean only moved from 27.0 to 24.6 mm. For later balls across all proposals it moved from 32.7 to 23.7 mm.

17/412 practice and 9/152 and 6/96 test strokes lacked the scheduled reading. All were faults, including one scheduled beyond the command window. Interpolation may span a contact. These limitations favor easier examples. [CL232](../cl232_path_correction/PROTOCOL.md) counts all proposals for behavior. The response test alone cannot establish improved play.

Run python -m scripts.continual.path_response_trials for missing shards in the CL161 environment and python -m scripts.continual.path_response_score for verification. 763 native branches and about 65 worker CPU seconds with scoring.
