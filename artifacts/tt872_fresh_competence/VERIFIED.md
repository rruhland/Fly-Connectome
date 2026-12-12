# Fresh assignment 6944 sustained 147 uninterrupted returns

[Native replay and source hashes](witness-10.json.gz) · [Player record](carry-10.json.gz) · [Method](METHOD.md)

The first 100-plus primary streak on this preassigned roster was start 11, compact. The online learner reached it after ten full starts, beginning this game with 158 faults, 4,848 legal outcomes and 171 left movement records. Its one point ended on arm failure after 147 legal returns and 147 powered opponent replies. At the end the counts were 159, 4,995 and 171.

The [independent verifier](../../scripts/experimental/tt872_witness.py) checked the memory chain and issued decisions from the common TT861 starting state through this game. Under native physics it then replayed all 14,213 commands for this game from launch. Events and placements matched exactly. Across 113,704 solver and terminal samples, no penetrations occurred. Minimum signed clearance was 14.924 mm. Reissue cost 201 CPU seconds.

This verifies the single-streak target on the original TT478 opponent. The result alone says little about the median or the value of earlier experience. The cold and locked controls also reproduced these decisions.

Run `python -m scripts.experimental.tt872_witness 10` with the handoff environment. The replay stores locally measured CPU time.

## Fresh assignment 9356 sustained 194 uninterrupted returns

[Native replay and source hashes](witness-16.json.gz) · [Player record](carry-16.json.gz)

The same verifier checked the chain through compact start 17. From 164 faults and 5,142 wins the learner reached 165 faults and 5,336 wins. It had 177 left movement records throughout the game. All 194 returns drew physical answers before the arm failed. The 18,659 controls, events and placements reproduced and there were no penetrations across 149,270 solver and terminal samples. Minimum signed clearance was 14.978 mm. Replay took 270 CPU seconds. Run `python -m scripts.experimental.tt872_witness 16`. The frozen and cold controls also reproduced these movements.
