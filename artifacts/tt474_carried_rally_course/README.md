# A shared direct-joint learner revisits its next miss

One checkpoint learned to extend short points through three passes over eight varied starts. In one ordinary point it went from four legal arm returns to nine, then ten. The final frozen memory preserved or improved every original practice point. The gain did not raise the median on twelve separate starts.

| Consecutive legal arm returns under the win-carry rule | Starts | Total | Median | Zero-return streaks | Best |
|---|---:|---:|---:|---:|---:|
| Practiced starts, before | 8 | 12 | 1 | 3 | 4 |
| Practiced starts, after | 8 | 30 | 1.5 | 1 | 11 |
| Held-out starts, before | 12 | 27 | 2 | 1 | 5 |
| Held-out starts, after | 12 | 26 | 2 | 1 | 5 |

The arm won the first point of its eleven-return practice streak on its fourth legal return. It made seven more after the new serve before it faulted. A separate native replay reproduced both scored points, their actual ball placements, and court clearance. The longest uninterrupted ordinary practice point was ten, on a different start. All forty initial point tapes in the before/after streak assessment matched the originals. [Native replay](streaks/verified-practice.json) · [Per-streak results](streaks/learned.json) · [Incumbent](streaks/base.json)

Practice associated a successful camera/body observation with a bounded joint-rate change. All eight starts shared one memory. The actor received camera and encoder observations and public score information. Training comprised 24 ordinary practice points and 72 physical alternatives from the same measured launches. Each accepted alternative had to match the real incoming shot and the full issued control prefix, then score on the shot previously missed. Five corrections qualified. This was repeated simulator practice. TT471 separately tested learning from a single chronological pass. Frozen assessment made one attempt per serve and continued across won points.

The initial eight ordinary point scores were [4, 0, 1, 0, 1, 0, 4, 2]. After three passes they were [4, 1, 1, 1, 1, 0, 10, 4]. On held games the new memory extended 13228 from three to five, but shortened the streak on 10424 from five to two after a non-playable first feed. Ordinary opening-point totals rose from 22 to 24 while total consecutive returns fell from 27 to 26. The held starts were disjoint from motor practice and had previously been played in the opponent study. The official median-30 and 100-return goals remain open. [Course, practice cost, and held scores](results.json)

Run the modules `tt474_carried_rally_course`, `tt474_streaks` (base and learned), `tt474_verify`, and `tt474_report` within `scripts.experimental` in the project's native headless environment.
