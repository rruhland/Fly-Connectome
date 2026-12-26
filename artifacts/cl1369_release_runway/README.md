# CL1369 · Little time and too little height on the third contact

[Protocol](PROTOCOL.md) · [Observation and capture](../../scripts/continual/release_runway.py) · [Search](../../scripts/continual/release_runway_score.py) · [Starts](starts.json) · [Results](results.json)

On [CL1368 online](../cl1368_surface_feedback/README.md) a powered second impact produced a third contact 16 times in 19 opportunities. The paddle was moving up faster than 50 mm/s at 13 of those contacts. **None reached 45 mm rise.** Only once did the camera phase counter reach two with at least two control intervals remaining. The controller uses a single earlier revision of timing. Observing a second rebound this late leaves little room to affect that contact.

| Player and rebound | Powered second / 16 | Third contact after success | At least two intervals left | Median third rise on those contacts | Pairs |
|---|---:|---:|---:|---:|---:|
| CL1368 .54 | 5 | 4 | 0 | 11.6 mm | 0 |
| CL1368 .61 | 14 | 12 | 1 | 19.1 mm | 0 |
| CL1335 fixed .555 | 12 | 7 | 0 | 21.0 mm | 0 |
| CL1335 fixed .715 | 14 | 5 | 5 | 70.6 mm | 5 |

The higher-rebound comparison reached the paddle less often and converted all five contacts. Player, spin, installation and flight times also differ between studies.

### Earlier movement as a diagnostic

Reconstruct the 31 activated CL1368 trajectories from 33 ms after release. The independent physics model reproduced 350 contacts across the originals and two command edits each within 2.3e−13. Keep the missed start as a failure. Compare the [CL1324 pitch search](../cl1324_lift_window/README.md) starting at actual activation or at the reconstruction boundary, preserving the other two axes and command bounds. Normally the median interval from authorization to first contact was about 44 ms. No player is permitted to use the earlier boundary.

On .54, median smaller rise of contacts two and three rose from 8.7 mm to 18.7 mm with search at activation and 23.9 mm with earlier search. Missing contacts score zero. No pairs. On .61 the same values were 15.0, 36.2 and 37.7 mm. The search at activation found one pair on 133031. Earlier search found three including 133001 and 133006, with two surviving changes of ±60 mm/s to second outgoing speed. Optimizing balanced pairs can sacrifice successful singles. The finite searches use different draws, true physics and outcomes. They set no physical ceiling. Stop pursuing early starts alone.

Run `python -m scripts.continual.release_runway` and `python -m scripts.continual.release_runway_score`. Reported CPU 42.56 and 20.21 s.
