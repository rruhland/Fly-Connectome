# CL850 · Learning predicts ongoing movement better than it predicts the first correction

[Protocol](PROTOCOL.md) · [Archived pitch replay](../../scripts/continual/pitch_receipts.cjs) · [Analysis](../../scripts/continual/pitch_receipts.py) · [Every interval](results.json) · [Tests](../../tests/test_pitch_receipts.py)

**The fit reduced three-joint prediction error on all 11 permitted releases, including the one that lost two hits.** At the first changed command, simply repeating the latest encoder change gave lower average error. After five intervals the learned fit had lower average error than either baseline. An exploratory check found that the fit often got the direction of the small immediate effect of the new command wrong.

## Where the paths parted

Use the carried camera estimate on both [CL845](../cl845_clock_replication/README.md) arms. Frozen disables only the pitch fit. Include the complete [CL847](../cl847_clock_ends/README.md) histories. Release 84501 was missed on both arms. Waits 84504, 84508, 84512 and 84516 also remained unchanged. All other pairs agreed on preparation, previous commands, measurements and observations through the decision, including the requested pitch, speed and time remaining. Each first changed reference came **after the passive contact and before the second**.

The table gives the number of earlier nonzero pitch increments, the first changed reference time in ms after release, the difference in delivered counts (updating minus frozen in shoulder, elbow and wrist pitch order), and the delay to the next contact on the updating path. A count is 0.08789°. The last two columns give the first contact index with different active status and each longest consecutive active run. A missing impact counts as inactive.

| Release | Prior writes | First ms | Δ counts | Next ms | First activity difference | Updating / frozen |
|---|---:|---:|---|---:|---:|---:|
| 84502 | 3 | 267 | 0, +1, 0 | 182 | 3 | 2 / 1 |
| 84503 | 6 | 333 | −1, +1, −1 | 223 | 9 | 7 / 9 |
| 84505 | 3 | 333 | +1, +1, 0 | 170 | 4 | 6 / 2 |
| 84506 | 2 | 300 | 0, +1, 0 | 213 | 5 | 16 / 3 |
| 84507 | 3 | 333 | −1, +1, 0 | 160 | — | 0 / 0 |
| 84509 | 3 | 333 | 0, +2, 0 | 185 | 3 | 2 / 1 |
| 84510 | 3 | 267 | −1, +2, +1 | 332 | 9 | 15 / 7 |
| 84511 | 2 | 233 | −1, 0, 0 | 225 | — | 3 / 3 |
| 84513 | 3 | 333 | 0, +2, 0 | 210 | 8 | 7 / 6 |
| 84514 | 3 | 333 | 0, +1, −1 | 150 | — | 1 / 1 |
| 84515 | 2 | 267 | 0, +1, 0 | 225 | 5 | 4 / 3 |

The [coupled readout](../../scripts/continual/common_lift.cjs) uses the response weights twice. They estimate motion still underway and map desired pitch and surface speed to one joint increment. The same target produced a higher elbow reference on ten releases. The physical reading first differed one interval later in every case. Quantized encoders first differed two to four intervals after the command.

- **Extra pairs.** On 84502 the proposed elbow increments were .14425° and .13117°. They straddled the rounding boundary at .13184°, delivering two counts and one. At hit three, local upward speed and rise were 182 mm/s and 49.3 mm versus 34 mm/s and 27.1 mm. On 84509 the elbow proposals .22729° and .12632° delivered three counts and one. Both hit-three speeds exceeded 50 mm/s, but only the updating arm cleared 45 mm of rise (53.2 vs 37.9).
- **Longer runs.** On 84505 frozen left the edge before hit four. On 84506 the first reference difference was the same as 84502, yet activity first diverged at hit five. Local speed there was +335 vs −12 mm/s. On 84510 frozen lost the ball before hit nine. Neither early change alone identifies which later correction mattered.
- **Counterexamples.** On 84503 the updating arm lost the ball before hit nine while frozen kept it for two additional active contacts. The learned three-axis error over the first five intervals still improved by .0398° and .0193° on the respective recorded paths. On 84507 the first five improved by .0538° and .0586°, yet neither arm made an active hit.

## Same references, two fits

Rebuild [Motion](../../scripts/continual/motion_credit.cjs) independently on each recorded path. The input is eight delivered increments per axis. Frozen weights are 0, .25, .5, .25, then zeros. Each enabled 30 Hz read updates the online fit using the change since the previous quantized encoder read and **previously delivered** increments. Then shift in the recorded increment and forecast the next change on that path with both fits. The repeat baseline uses the most recent public encoder change. After expiry the weights stay fixed and the command history advances with zeros. The scorer checks the logged weights, pending terms, unconstrained proposals and delivered pitch references including both limits.

Mean absolute change error per joint in degrees, averaging intervals within each release then releases equally. Within each cell the order is **fit / frozen / repeat**. The two paths have different intervals and commands. Compare fits within a row.

| Recorded path | Window | Releases / intervals | Continuous measurement | Public encoder |
|---|---|---:|---|---|
| Updating | First change | 11 / 11 | .092 / .113 / .064 | .090 / .110 / .069 |
| Frozen | First change | 11 / 11 | .092 / .113 / .064 | .090 / .110 / .069 |
| Updating | First five from change | 11 / 55 | .093 / .142 / .111 | .100 / .147 / .111 |
| Frozen | First five from change | 11 / 55 | .091 / .135 / .104 | .095 / .137 / .105 |
| Updating | All enabled | 11 / 847 | .055 / .160 / .145 | .065 / .162 / .148 |
| Frozen | All enabled | 11 / 567 | .056 / .182 / .127 | .065 / .184 / .130 |
| Updating | Enabled, pitch held | 10 / 18 | .011 / .029 / .026 | .014 / .031 / .026 |
| Frozen | Enabled, pitch held | 11 / 47 | .046 / .164 / .083 | .052 / .166 / .083 |
| Updating | Five from expiry | 10 / 50 | .043 / .119 / .098 | .059 / .120 / .110 |
| Frozen | Five from expiry | 11 / 55 | .048 / .096 / .076 | .055 / .094 / .084 |

At first change on the updating path, shoulder, elbow and wrist errors were .137°, .077° and .064° vs .170°, .077° and .093° frozen. The elbow improved on only five releases. On the two new pairs 84502 and 84509 the immediate elbow error increased by .0261° and .0019°. The fit beat repeat on only three updating and four frozen first intervals. Over five intervals those counts rose to seven and six. At expiry the shoulder was still hardest (.061° fit on updating). Updating 84515 had no observed expiry. No hold was padded here.

## Exploratory check of the first command effect

After seeing the forecast scores, subtract the two paths' **next** physical changes at the common decision. Compare with the two online predictions subtracted in the same order. The frozen model predicts zero difference due to its zero first coefficient. Repeating the last change also predicts zero difference. This isolates one exchange before later choices can intervene.

The absolute error of the difference was .00121° for the learned fit versus .00068° for zero. Among axes with changed references, the fit got the sign right on 8/10 elbow changes, 0/5 shoulder and 0/3 wrist. On 84509 it predicted −.00257° at the elbow while the simulated difference was +.00296°. Every paired next encoder difference was zero. These effects are far below one encoder count. Improved forecasts of ongoing movement give limited evidence about the benefit of a single new command, and the later run differences reflect entire feedback histories.

This is a retrospective check on two previously scored simulated paths. No new control, physical or transfer test. From the repository root use Python and Node with the [public Desk 65 Git object](../cl827_desk_play_fit/README.md) required by the archived imports. The analysis used .88 Python and 1.60 Node CPU seconds, about 2.48 s total excluding tests.

```sh
python -m scripts.continual.pitch_receipts
python -m pytest -q tests/test_pitch_receipts.py
```
