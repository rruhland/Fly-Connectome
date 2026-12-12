# Reuse two earlier successful movements on fast right shots

[Design](protocol.json) · [Results](summary.json) · [Source](../../scripts/experimental/tt980_fast_donors.py)

Use the two earlier successes at the same TT954 right cue with at most 17 controls of projected travel. Both launch IDs are separate from all nine targets. Take the body feedback drive and the absolute joint reference sequence from each earlier success. For each, try the original timing and shifting it continuously by the difference between the two public projections.

Of the five previous failures only one had any successful movement among all eight alternatives. Neither TT979 training approach did. Selecting the closer projected time, the aligned feedback drive saved one and lost three. Neither absolute reference method saved a single failure. Stop. This was a training court evaluation. Use `python -m scripts.experimental.tt980_fast_donors run` with the recorded protocol. Trial cost 23.4 CPU seconds.
