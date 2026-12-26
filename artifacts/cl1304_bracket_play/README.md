# CL1304 · Small movements during Ready rarely gave a useful timing correction

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/bracket_play.py) · [Verification](../../scripts/continual/bracket_play_score.py) · [Data](results.json)

**All 21 powered second contacts and all three consecutive pairs were on exactly the same drops as [CL1296 online](../cl1296_sliding_switch/README.md).** Keep CL1296. The extra measurements changed commands in all four simulated rooms, with first differences on 129608, 129611, 129619 and 129630 on matched histories. Over 23.1 matched seconds rapid arm reversals increased from 2.08 to 2.34/s, with median jerk per speed unchanged at 580/s². One missed start and no sustained warnings for either method. All four held controls stayed inactive.

We rendered side images with the hypothetical [CL1303](../cl1303_bracket_clock/README.md) camera housing during the existing two seconds of movement back to Ready. This isolated timing correction while keeping the usual images of play unchanged. Each of the two seconds could supply a fit. The best correlation above .985 replaced startup delay for this drop only. The optical rebound learner kept its own history.

| Delay before the attempt | Measurements used | Startup error, ms | Updated error, ms | Fixed 40 ms error |
|---|---:|---:|---:|---:|
| First | 1/4 | 3.50 | 3.00 | 5.75 |
| After a camera change | 3/8 | 8.63 | 7.38 | 6.63 |
| Other later attempts | 9/20 | 9.65 | 7.40 | 6.80 |
| All | 13/32 | 8.63 | 6.84 | 6.63 |

The motion was often too small for reliable alignment. The standalone [feedback reader](../cl1300_ready_feedback/README.md) reproduced 157/157 full-weight pitch receipts on recorded histories when supplied the selected camera delay. This verifies the replay, with no hardware evidence.

Run `python -m scripts.continual.native_batch bracket_play 0 1 2 3` and `python -m scripts.continual.bracket_play_score`. Generation 209.18 CPU s, verification 109.98.
