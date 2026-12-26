# CL1303 · A rigid visual reference separates camera lag from racket vibration in simulation

[Protocol](PROTOCOL.md) · [Rendering and detection](../../scripts/continual/bracket_view.py) · [Replay](../../scripts/continual/bracket_clock.py) · [Data](results.json) · [Example side image](view-0.jpg)

In [CL1302](../cl1302_lag_split/README.md) simulator-only removal of tool flex largely eliminated apparent delay. Here the external camera sees a mock gripper with a wrist camera above the handle, inspired by the user's photo. Its dimensions, rigidity and visibility are assumptions. The original paddle and handle still flex. Detect the face from its dark ellipse and red rim. A bright housing detector failed on all frames. A single compact dark patch near the paddle was much easier to follow in this render. It could also match unrelated objects in a real room.

Re-render all 32 CL1293 online drops at the recorded delivery timestamps. Compare the first second of movement after activation with joint history, searching for the delay that best aligns the two measured height traces. Use an unknown positive scale. Approximate the shorter lever of the camera lens from the median horizontal separation on the first five paired frames, using the face radius as scale. No projected ground truth enters this operation. The public image measurements were taken retrospectively. Nothing changed the actions in this replay.

| Tracked movement | Usable drops | Mean absolute delay error, ms | Fixed 40 ms on same subset |
|---|---:|---:|---:|
| Paddle | 30 | 29.90 | 6.93 |
| Lens with original paddle lever | 28 | 1.71 | 7.11 |
| Lens with shorter lever | 28 | 1.00 | 7.11 |
| Shorter lever with every third observation masked | 29 | 1.21 | 7.00 |

The shorter lever beat 40 ms in each room. Coverage varies because the fit requires enough observed motion. Masking frames can change that test. The lens detector returned a point in 1,209/1,209 positive views and 0/312 views rendered without the gripper assembly. This is a favorable synthetic scene with simple backgrounds. A genuine lens could be obscured, cropped or pointing elsewhere. We have no real camera frames for validating this detector. A physically compliant wrist or rolling shutter could bias alignment.

Run `python -m scripts.continual.bracket_clock` from the repository. CPU 65.61 s. [CL1304](../cl1304_bracket_play/README.md) tests the available movement before a drop. [CL1305](../cl1305_lens_memory/README.md) carries observations after movement.
