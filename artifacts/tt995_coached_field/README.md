# Reuse demonstrations throughout an incoming flight

[Protocol](protocol.json) · [Results](summary.json) · [Source](../../scripts/experimental/tt995_coached_field.py)

The nine TT990 rescues supplied 67 complete ten-command sequences with incoming camera cues. Convert each to drive before joint feedback and append it to the TT934 high movement model. Starting at control six, refresh the movement from each available camera update until release. Use the archived TT969 camera and body readings to extract the drive. Evaluate the result with actual joint feedback in the [fast practice referee](../tt1020_referee_cache/summary.json).

Of 53 unfamiliar TT969 approaches, 30 originally earned a return. Rehearsing their original commands gave 29, with 52 agreements. Invoking the unmodified high movement on all 53 earned 28. The extra demonstrations earned **33**, with five saved faults and two lost wins against historical outcomes. Rotating labels earned 23. The three extra returns fell one short of live advancement. No fresh game claims. Reproduce with `python -m scripts.experimental.tt995_coached_field run`.
