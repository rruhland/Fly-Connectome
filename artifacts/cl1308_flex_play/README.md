# CL1308 · Better surface predictions did not earn more returns

[Protocol](PROTOCOL.md) · [Setup](../../scripts/continual/flex_play.py) · [Motor](../../scripts/continual/flex_play.cjs) · [Verification](../../scripts/continual/flex_play_score.py) · [Data](results.json)

**Retain CL1296.** All three policies made 21 powered second contacts and three pairs over the same 32 development releases. All missed one start and produced no held activation. The largest run stayed at two powered returns. Both local fits added a sustained motion warning on 129625.

The setup-only comparison uses the CL1275 estimate of the paddle's vibration. The updating player also learns from every subsequent usable movement using [CL1307](../cl1307_relative_flex/README.md) without a lens detector. Its fitted camera alignment is used only for learning that movement. The original player uses four earlier table filters. Retain their spread but replace their mean for the two local conditions, as in CL1276. The same short-flight policy, optical memory, arm updates and motion limits operate throughout. Each drop starts at the end of the previous movement with the normal return to Ready. Verify every model using the saved optical centers and encoder measurements and reissue the joint commands.

Updating changed actual receipts in all four rooms. First divergences occurred on 129602, 129611, 129620 and 129630. Over 23.47 matched seconds rapid reversals fell to 1.92/s from 2.17 with the setup fit, and median jerk per speed to 550 from 554/s². Against the original over 23.20 seconds, rapid turns fell to 1.94 from 2.03/s and median jerk per speed to 550 from 574/s². The new warning matters even with improved averages. These are simulated motion measurements. No change to hardware or release checks.

Run `python -m scripts.continual.native_batch flex_play 0 1 2 3` and `python -m scripts.continual.flex_play_score`. Generation 312.88 CPU s, verification 126.66.
