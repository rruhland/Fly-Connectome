# Vision 06 · Choose a camera clock from prior optical errors

Use the same two public Track instances as Vision 05. Select a forecast
before observing each new pixel. Update the preference only after observing
a detection with predictions from both models. Bound the influence of
impact errors. Compare the selected estimate with both raw and fitted
clocks on their common predictions. No reference heights, event times
or indicator of clock type enter selection.

Use 40 fresh seeds per period for periods .22, .27, .31 and .38 seconds,
200 frames per view. Test both fixed jitter regimes and a switch at frame
100 in each direction. Measure height and next-position errors, selection
frequency at the start and end of each half and losses after the switch.
Require lower next-position error than always using the wrong clock by
at least 20% in each fixed regime, and a gain over both fixed clocks
across switched runs. Do not change the live clock on simulation alone.
