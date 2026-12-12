# Reusable matched practice on TT994

[Protocol](protocol.json) · [Audit](summary.json) · [Implementation](../../scripts/experimental/tt1021_unusual_referee.py)

Recover the 77 incoming shots outside TT988 support on the TT994 prior games. Store the public history in approaches.npz separately from the private replay state in referee.npz. For training and diagnosis use the referee context manager with one batch of drive sequences per approach. It returns awards only.

Restoring the state reproduced 231 of 231 candidate scores, costs and commands. The practice referee agreed with 76 of 77 full-game awards. Row 13 in game 4 was legal in the actual game and lost in rehearsal. Total direct time was 116.86 CPU seconds to reach the cues plus 1.85 for scoring. Reusing the states required 1.66 seconds for the same proposals. This comparison depends on the number of proposals per arrival.
