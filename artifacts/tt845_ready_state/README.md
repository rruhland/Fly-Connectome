# Reaching a successful posture before the stroke cue

In TT830 historical lateral games, examine the first 30 attempts of each point with projected crossing outside 28 cm and an ordinary visible decision. For each attempt take the median cue posture, velocity and lag of five successful approaches from other games matched on later optical geometry. Use TT653 differential dynamics to move toward that state over the preceding twelve commands. Grant future observations and the recorded terminal state only for diagnosis. Keep the TT806 rolling movement after the cue and rehearse with an empty clock.

| Movement | Rehearsal returns / 150 | Gains | Losses | Median weighted error |
|---|---:|---:|---:|---:|
| Original | 126 | 0 | 0 | .252 |
| Toward goal | 127 | 4 | 3 | .212 |
| Away from goal | 121 | 5 | 10 | .359 |

The baseline agreed with 140 native labels. All four rescues had been real misses. Goal error fell only 16% and net benefit was one. Stop this transfer method. These results leave open whether more precise control or a different preparatory goal could help.

[Protocol](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt845_ready_state.py). Run `python -m scripts.experimental.tt845_ready_state run`. The first run failed on an absent camera packet during initialization. The corrected version supplies a recorded packet only for the initial body sync. Scoring uses the actual later packet. Same criteria throughout.
