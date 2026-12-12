# Should departure feedback arrive earlier?

Run `python -m scripts.experimental.tt869_departure_target run`. [Design](protocol.json) · [Scores](summary.json)

An early camera reading predicted the two TT850 opening net clips well after contact. Test using that signal to train a predictor before impact. Compare the same recursive learner with the last pre-plane camera packet used in TT836. The new target projects the first optical sight between 1.25 and 0.60 m from the net with gravity and horizontal drag.

On the last three TT830 rosters, the earlier target detected 14 clips versus 18 for the later one at 82 false alerts. Transferring to TT850 with 37 false alerts it detected four versus six. This ranking comparison uses the same false alarm allowance for both and does not choose a new threshold. Keep the original feedback.
