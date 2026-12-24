# CL816 · A second check stopped the known false release and missed slower substitutions

[Protocol](PROTOCOL.md) · [Public veto](../../scripts/continual/release_identity.py) · [Image generation](../../scripts/continual/release_identity_images.py) · [Saved marks](marks.json.gz) · [Scoring](../../scripts/continual/release_identity_score.py) · [Results](results.json) · [Tests](../../tests/test_release_identity.py)

**Continuing the initial fall check stopped the [CL812](../cl812_chroma_flank/README.md) false permission and six new substitutions.** All previously accepted genuine releases kept their original permission times. The proposed veto passed the registered improvement screen. **It still authorized 20 of 40 visibly changed substitutions and two of 32 waits.** Keep this as a simulation diagnostic. Stop the standalone solution. No motor ran and no live guard changed.

## The second observation mattered

[CL721](../cl721_identity_gap/README.md) asks how far a held ball could have fallen by the first visible movement. Continue applying that same test to every distinct mark through permission. Each view uses its own held radius and last stationary timestamp. Convert vertical pixel displacement to apparent metres using a .020 m ball radius. For elapsed time `t` in seconds veto if displacement exceeds `.003 + 7 × (t + .020)²`. This inherits the 3 mm margin, 20 ms onset uncertainty and 14 m/s² acceleration envelope. Perspective, motion blur and changes of apparent scale can all bias the measurement.

An overrun remains a veto until another stationary lock before the decision. Missing observations add no displacement evidence. Reused wrist marks add no samples. The original support, orange clearance and both identity checks must all pass before any permission is possible. At that read, compare the original decision with an additional side veto, a wrist veto and a veto from either camera. No approval can be advanced, delayed or added.

On 81202 the stationary target disappeared and the nearby orange substitution moved in both views. The first marks passed narrowly on the side. At the original +100 ms permission read both exceeded the retained limit.

| Reading from last pause | Side fall, mm | Wrist fall, mm | Allowed, mm |
|---|---:|---:|---:|
| First movement, 32 ms | 21.79 | 18.44 | 21.93 |
| Second movement, 64 ms | 63.90 | 54.19 | 52.39 |

The original receipts matched on all eight CL812 colored-wall, gray-finger cases for 81202. Neither of the two genuine releases had an original permission in that subset. On the earlier [CL805](../cl805_scene_vertical/README.md) reset observations all variants preserved 33 of 40 accepted releases, 26 before first collision and seven late, with no grants on four held descents. The seven earlier misses remain.

## New challenges

Eight independent seeds, each reused across 14 offers. Simulated starts from rest with original held marks. Every seed supplied a genuine free drop, a drop while the fingers withdrew, one with a brief occlusion and one with .15 m/s initial downward speed. On 32 releases all four decisions gave 28 permissions, 20 before the nominal arrival and eight late. The median lead on accepted releases was 30.1 ms. Three occluded and one withdrawing release were missed. No premature starts. Nominal arrival is the no-drag crossing of the starting plane under the specified initial velocity. It is an evaluator reference only.

| False grants, eight offers per row | Original | Side veto | Wrist veto | Either veto |
|---|---:|---:|---:|---:|
| Stationary / carried / falling with visible fingers | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Falling with support hidden | 2 | 2 | 2 | 2 |
| CL812 nearby substitution | 0 | 0 | 0 | 0 |
| 10 mm extra descent | 8 | 8 | 8 | 8 |
| 30 mm extra descent | 7 | 7 | 7 | 7 |
| 50 mm extra descent | 7 | 6 | 6 | 5 |
| 70 mm extra descent | 4 | 2 | 0 | 0 |

The either-view veto blocked distinct errors on six seeds. At 50 mm the wrist alone caught 81606 and the side alone 81607. At 70 mm the wrist caught all four original errors. Hidden-support offers 81603 and 81605 passed all guards at +133 and +167 ms. The apparent motion stayed inside the permitted envelope when the fingers disappeared. A plausible fall alone cannot verify that support has cleared.

The nearby CL812 object is composited after decoding. For the graded substitutions, a single identical-looking sphere replaces the original at its last position. Both views integrate the replacement during exposure. Relative to ordinary free fall it moves an extra 10–70 mm over 64 ms at a constant additional speed, then retains that displacement. Only the visible sphere and fingers are modeled. This idealized identity change can also describe an unusually fast release. Both decoded image stream digests differed from the matched genuine release in every visibly changed condition. Differences later in the stream do not establish that identity was observable before permission.

## Limits of the evidence

**Post hoc comparison.** On all eight seeds the 10 mm substitution passed on the same frame as the genuine .15 m/s nudge. The extra distance at 64 ms is 10 vs 9.6 mm. Through permission, the largest vertical separation between the detected centers stayed below 2 apparent mm in the side view on seven seeds, and in the wrist view on one. See `nudge_vs_swap10` in the results. These use the first common stationary scale per camera. The measurements illustrate an ambiguity, without ruling out other cues.

**Exact control.** In eight additional trials the evaluator assigned a replacement identity to the identical free-drop rendering. Both camera streams and all detections matched exactly. All eight decisions necessarily matched the genuine drops, including the permissions. These twins are separate from the 40 changed substitutions. No function of those same public histories can resolve that label. A useful next challenge would require independent evidence of the original object's continued presence or support, score refusal on genuinely unresolved views and retain every lost release in the denominator.

The fresh sample crosses gray and ordinary finger colors with colored and grayscale textured walls and two exposure settings. Camera pose and seed vary together. Repeated scenarios share release geometry and sensor phases. The detector and renderer are simplified. These counts give no physical error rate or evidence for safe unattended operation.

## Replay

Run at the repository root. Saved-mark scoring requires Python 3.12 and the local Git object `0404752601bf29f8dd4b0d9c74c75bf4ee85b48d` for the pinned CL805 archive manifest. Image regeneration also uses NumPy 2.5.4, OpenCV 4.12.0 and the CL812 environment. One worker used 147.315 Python CPU seconds and 148.553 seconds elapsed for registered generation. Scoring used .296 CPU seconds. The earlier development probe used 1.417 CPU seconds.

```sh
python -m scripts.continual.release_identity_images
python -m scripts.continual.release_identity_score
python -m pytest -q tests/test_release_identity.py
```
