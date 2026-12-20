# Forecast exception during the first pass

The original unrevised CL641 comparator stopped after 14 complete starts. Its inherited arrival_clock.flight raised ValueError('no arrival') from features on the next incoming cue. The other three passes had not finished. Preserve this failure in the report. Do not substitute a launch, count an opponent miss as an arm error, change scores or tune a policy.

For this replication, treat only that exact failed initial forecast as unavailable and reconsider at the next tick. Retain camera history. Do not change any successful forecast or apply a replacement motor action. Re-run the interrupted comparator in full and check all previously printed scores and body label counts. Use the same guard at reissue for every variant including those already completed, verifying all commands. Count deferrals. Qualify conclusions on this amended interface. No safety or hardware use.
