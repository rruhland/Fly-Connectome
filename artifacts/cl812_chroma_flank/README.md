# CL812 · Removing brightness recovered seven releases but lost five on the new panel

[Protocol](PROTOCOL.md) · [Paired image generation](../../scripts/continual/chroma_flank.py) · [Receipts](receipts.json.gz) · [Scoring](../../scripts/continual/chroma_flank_score.py) · [Results](results.json) · [Tests](../../tests/test_chroma_flank.py)

**Stop the color-only replacement. Preserve the new false start as a regression case for the existing guard.** All seven missed [CL805](../cl805_scene_vertical/README.md) releases gained permission when the two fingertip strips used color differences alone. One original success lacked permission at its old read. On fresh simulated scenes the change gained two releases and displaced five. The original [CL721](../cl721_identity_gap/README.md) guard granted permission for a different descending orange object in one of 48 waits. Both guards need more work before drawing safety conclusions.

## The missed releases

All five [CL807](../cl807_scene_ready/README.md) arms missed 80503, 80508, 80509, 80510, 80511, 80518 and 80535. CL812 replayed only the stationary reset prefixes. In all seven, the original detector locked onto the held ball and received three or four candidate descents with wrist support. Six never located both finger edges together on a candidate. On 80508 neither finger initially moved, but the central clearance check did not pass. At the next candidate the apparent left support motion jumped to 2.87 ball radii during a 2.28-radius descent and tripped the attachment veto.

The [support detector](../../scripts/continual/separation.py) averages a narrow strip at each side of the held ball, measuring the change in appearance across the finger edge. A bright or dark patch of wall can alter this measurement. Subtracting the mean of the three channels from each strip row removes a brightness change common to all channels. It can also remove useful contrast. Only these two measurements changed, at both lock and localization. The required contrast, two visible edges, attachment veto, orange patch, positive separation, wrist evidence and continuity checks stayed intact. Each arm received the same image and marks.

Rebuilding the stationary camera streams reproduced all 1,443 archived detections and gate notes through original verification inclusive, or through the last saved read on missing and held trials. Among 40 releases the original verified 33, including 26 before first collision. Color alone verified 39, including 32 before first collision. The seven rescued grants left 13–70 ms. Thirty-one original grant times matched. On 80537 the new grant arrived one read earlier. On 80502 the measured clearance changed from +.104 to −.052 held radii at the original grant. The prefix ends there, so a later grant is unknown. Neither guard fired on four held descents.

These are development results. We had already examined the seven misses and started a broader prefix comparison before registration. An earlier exploratory change moving an invalid strip inward .12 radii failed to rescue any of the seven.

## Fresh challenge

Use two release seeds, each paired across two wall treatments, two support colors and eight scenarios. At every combination, offer a stationary-hand release and a release with withdrawing fingers, then six negatives. The latter include a carried object, a carry accelerating like a drop, hidden fingers and three orange object substitutions. Observe the full window from −500 to +467 ms by control read. Score on receipt. A timely permission precedes the nominal arrival at the original level face. The same 1,792 table receipts served both guards.

| Textured wall and fingers | Accepted of 4, original → color | Timely of 4 | False starts of 12 |
|---|---:|---:|---:|
| Grayscale wall, ordinary fingers | 2 → 4 | 2 → 4 | 0 → 0 |
| Grayscale wall, gray fingers | 2 → 0 | 2 → 0 | 0 → 0 |
| Colored wall, ordinary fingers | 2 → 1 | 2 → 1 | 0 → 0 |
| Colored wall, gray fingers | 2 → 0 | 1 → 0 | 1 → 0 |
| **Total** | **8 → 5** | **7 → 5** | **1 → 0** |

Both guards established a stationary lock on every trial. Both gains occurred on 81202 with the original warm fingers and grayscale wall. All five displaced releases occurred on 81201. Color alone missed all eight gray-finger releases and never had both edges on a candidate in any of the 24 gray-finger negatives. This loss of evidence makes its zero false starts hard to interpret. No accepted release preceded release time.

**Counterexample.** On 81202 with the colored wall and gray fingers, the `near` substitution hid the held ball and introduced a second orange image nearby. At the 100 ms read the original guard saw motion of 3.195 radii, stationary supports and 1.527 radii of clearance. Both identity checks passed, with observed onsets at +52.9 and +51.4 ms. Color alone had no left edge and abstained. A future guard should specifically test this case and new gradual replacements with matching onsets in both views. Keep an explicit refusal when identity is ambiguous. Accepting either guard's positive vote would retain the false start.

## Scope and replay

The fingers use simulated BGR (108, 126, 154) or (129, 129, 129), including the matching cover in the cover challenge. The colored wall uses separate random textures per channel, keeping the first channel fixed. The two seeds use different camera poses and exposure settings. They supply only two independent release geometries. The hard substitutions use sharp composites after decoding. No negative rate for the real desk follows. Permissions do not establish motor behavior. No controller, launcher or hardware settings changed.

From the repository root, replay the saved receipts with Python 3.12. Generation also uses NumPy 2.5.4, OpenCV 4.12.0, the pinned public Desk 65 Git object and the CL805 archives at `1c1e565fcd71616b8672b2dd05ce8a690b96157b`. Keep one OpenCV thread per worker. The registered generation used 145.54 Python CPU seconds and 157.52 seconds elapsed on one worker. Final scoring used .0074 CPU seconds. Prior exploratory probes took another 80.35 Python CPU seconds.

```sh
python -m scripts.continual.chroma_flank --workers 1
python -m scripts.continual.chroma_flank_score
python -m pytest -q tests/test_chroma_flank.py
```
