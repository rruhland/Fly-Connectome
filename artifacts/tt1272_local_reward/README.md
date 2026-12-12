# Choosing a two-phase movement from nearby practice outcomes

**Keep the incumbent.** The rule saved one miss per panel, below the planned two. It left all earlier wins untouched. This exploratory follow-up used the [TT1270 practice labels](../tt1270_two_phase/README.md) after seeing earlier outcomes and inspecting the identities of neighboring approaches.

| Historical responses | Prior | Learned | Sign reversed | Changed |
|---|---:|---:|---:|---:|
| TT1189 early | 7/19 | 8/19 | 7/19 | 6 |
| TT1251 mixed | 24/36 | 25/36 | 24/36 | 6 |

At ordinary onset, the rapid cue allows a change only when the two nearest practice approaches both failed originally. They vote using binary rewards for coordinated shoulder, elbow and wrist movements. Success at each of three amplitudes earns extra weight. Prior practice comes only from TT1189. Each evaluation excludes the target launch and all its other returns from this new learning. The readout uses camera estimates of crossing, pace, bounce depth, lateral velocity and time from bounce to crossing. The player applies the learned 14-command change to the current drive with ongoing camera and joint feedback.

Both saves occurred on leg 3. Launch 7709 on TT1189 and 6801 on TT1251 originally made contact about 169 ms and 100 ms after the bounce. In each case the edited return still contacted on the same control, as did the unsuccessful sign reversal. Edited contact times within that control were not recorded. Another TT1189 shot on launch 13884 lost contact under the change.

All 36 native branches on changed approaches passed command reissue. The [tests](../../tests/test_tt1270_two_phase.py) reconstruct each command from public packets, the original memory at onset and the selected pulse. Inactive shots retain their archived outcomes. The two panels share starting assignments. These isolated responses offer no evidence about follow-up play or online improvement.

[Plan](protocol.json) · [Results](summary.json) · [Runner](../../scripts/experimental/tt1272_local_reward.py) · [Native checks](../../scripts/experimental/tt1271_pulse_replay.py)
