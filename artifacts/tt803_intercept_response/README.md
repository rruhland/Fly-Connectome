# Allow contact time and angle to change while moving away from the edge

An independent Sol review found unusually concentrated rim contacts on downward failures. TT802 shows many of them can be flagged. To do something about them, account for how moving the paddle changes when the ball crosses the face and how the normal rotates in that interval. Project the learned TT750 drive response into three effects, namely radial offset, departure velocity and crossing time. Solve one bounded linear system targeting a 50 mm offset, reducing the requested displacement to at most 40 mm. The coupled version also asks for more forward speed and lift on short trajectories and less on long ones. It computes one direct drive from one forecast. Rehearsal is separate.

| Movement on 70 historical ordinary approaches | Legal | Saved | Lost |
|---|---:|---:|---:|
| TT788 | 34 | 0 | 0 |
| Coupled | 40 | 14 | 8 |
| Preserve velocity | 37 | 14 | 11 |
| Reverse coupled | 9 | 0 | 25 |
| Earlier 35 mm translation | 37 | 13 | 10 |

Unchanged grading agreed with 64 of 70 native outcomes. **Reject blanket application.** The losses exceeded two. The speed objective spared three additional wins on balance. Recorded grades motivated a separate study of selective use, so these approaches remain development data. Preparation took 2.87 CPU seconds and rehearsal 10.11.

[Protocol](protocol.json) · [Grades](summary.json) · [Code](../../scripts/experimental/tt803_intercept_response.py). Run `python -m scripts.experimental.tt803_intercept_response run`.
