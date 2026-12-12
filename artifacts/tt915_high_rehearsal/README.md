# Twenty-control high-shot rehearsal on public observations

[Plan](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt915_high_rehearsal.py)

Extend the compiled TT656 feedback loop from ten to twenty controls. Populate the nominal arm and ball from public sight and encoder history through +10. Use the recorded actions and subsequent public encoder history to reconstruct the original feedback drive for offline training. This anchor depends on future execution and cannot be used in deployment. All 380 feedback reference checks agreed within 1e−9. Nominal legality matched 11/12 paid and 7/7 failed attempts on the high cue.

On the seven misses search for smooth drive changes in three rounds of 32, using three low frequency coefficients per joint. Check finalists with the two TT666 sensor offsets. Zero new movements were legal at the nominal observation, and none passed all three settings. Stop this search. [TT916](../tt916_contact_objective/README.md) isolates the incentive to make contact.

Run `python -m scripts.experimental.tt915_high_rehearsal run`. 7.9 CPU seconds excluding setup.
