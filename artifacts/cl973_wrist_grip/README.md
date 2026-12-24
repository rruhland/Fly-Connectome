# CL973 · Learning what level looks like from the wrist

[Protocol](PROTOCOL.md) · [Estimator and renderer](../../scripts/continual/wrist_grip.py) · [Results](results.json)

**Prior learning gave a useful first estimate within the original family of camera mounts. Moving the lens by millimeters erased that advantage.** With a consistently displaced mount, the running correction recovered on 25 of 28 later drops. It hurt on the first visit after a second movement.

| Wrist mount | First four starts within 1° | Eight room entries within 1° | Later error frozen → online | Online within 1° on later 28 |
|---|---:|---:|---:|---:|
| Original range of optics | 4 | 8 | .38° → .30° | 27 |
| Changed height and distance | 0 | 4 | 2.74° → .46° | 25 |
| Displacement reverses in second room | 0 | 0 | 2.68° → 2.12° | 11 |

A five-frame wrist image measurement estimates grip from the ratio of the short and long axes of the dark blade. Fit the relationship to 22 available optical lessons on the 24 CL968 reset releases. True angle is used only for rendering and grading. Add mean prior prediction error from the current history for online correction. The latest lesson alone achieved 8/32 within 1° and 2.41° mean error. Predicting zero gave 0/32 and 1.88°. The original training family varies bearing, roll, focal length, horizontal displacement and sensor effects but shares height and distance. With unchanged dimensions the frozen predictor got all 32 within 1°. The small improvement in mean error online cost one of those.

Use CL972's four reset histories as a fixed source of feedback. Carry memory across the two rooms within each. Cross height ±8 mm and distance ±12 mm. All 32 shapes available under each condition. Reversing the displacement in the second room increased online error over the eight room entries to 3.86° vs 2.56° frozen. These are extra simulated observations before preparation, reusing labels from the original trajectories. Actual play with altered wrist optics and reuse on new arms remain open. [CL974](../cl974_wrist_invariance/README.md) tests an extra cue.

Run `python -m scripts.continual.wrist_grip` with CL972 dependencies. 17.03 Python CPU seconds.
