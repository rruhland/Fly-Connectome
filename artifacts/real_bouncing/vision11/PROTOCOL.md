# Vision 11 · Recovery when both rooms and objects are dark

The existing wrist tracker dropped from 150/200 detections to 10/200
in changing light. Temporal alignment then gave only one stereo pair
in a ten-second window. A fresh preview shows the same stationary ball
by the blade and a small green light. The lit side of the ball fell
below the bright mask threshold.

Use a saturated foreground layer with a value floor estimated on the
current frame. Only try it on misses or tiny candidates in dim images.
Exclude tiny candidates in this layer. Compare Vision 08 and revised
Auto on the same live previews. Check proximity to the visually
identified stationary ball near (302,291) wrist, (478,435) fixed,
within 7 px. Report consecutive usable pairs, timing and displaced
detections. Retain raw monitor results separately. No saved images.

Use matched simulated renders and empty views for an independent test
including new seeds 13741–13748, original brightness and 30% brightness.
Keep the reference detector on the original orange view. Report misses
and false or distant detections. Preserve the old benchmark options.
