# Does the player know when to change pitch?

[Protocol](protocol.json) · [Practice outcomes](summary.json) · [Source](../../scripts/experimental/tt966_pitch_transfer.py) · [Cue adapter](../../scripts/experimental/tt966_run.py)

On all TT957 swings with an ordinary or left ten-command drive and a valid TT890 cue, restore the player's exact command history through tick ten. Try both pitch signs and slower closing on the untruncated joint drive. The training environment restored all 109 eligible baseline grades including 89 wins. The three changes could rescue eleven of the twenty failures in hindsight.

The public rule to reduce pitch when the estimated vertical speed exceeded the forward speed earned 91. It lost three existing wins including an opening. Learning an action in four regions of estimated offset and slope earned 89 with two existing losses. Stop both rules. The stored predictions and matched outcomes can be used for training. The other 15 approaches did not meet the movement and timing criteria.

The first runner omitted the onset from TT890's public side calculation and stopped before scores. Use `python -m scripts.experimental.tt966_run 0` and `1` for the two workers, then `python -m scripts.experimental.tt966_pitch_transfer report`. The adapter supplies the original public observations from onset through +10.
