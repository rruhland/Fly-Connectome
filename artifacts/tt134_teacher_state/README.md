# The two false-legal motions depend on incoming vertical state

On both TT129 misses, the exact same selected signed rates were legal in the public camera-initialized model but did not clear the real referee, even without a last-minute replacement. TT134 recovered those two acquired states using the original standard camera and issued prefix. It did not issue the motions again. The same native teacher was changed to accept the sealed signed rates directly instead of converting target trajectories, leaving body, actuator, collision and scoring equations unchanged. This controls for the distinction between a proposed goal and the actually issued motion. The observed actual fork outcomes come only from the independently recorded TT129 native qualification. [Frozen comparison](protocol.json) · [Outcome and all stage variants](diagnosis.json)

| State supplied to the native teacher | 6500 | 7776 |
| --- | --- | --- |
| Original public optical state | Legal | Legal |
| Only true incoming height and vertical velocity | Rejected | Rejected |
| Whole true incoming ball state | Rejected | Rejected |
| Whole true body state with original optical ball | Legal | Legal |
| Exact native state | Rejected | Rejected |

Full native state and whole-ball-only state each predicted the same actual contact time and radius for both misses. For 6500 the actual contact was 272.917 ms after the decision, 74.779 mm off center. For 7776 it was 329.167 ms and 75.004 mm. The exact-state teacher differed by less than one picosecond and one picometer in these outputs. Correcting vertical position and velocity alone changed both false legal classifications, but did not reproduce every detail of the impact. This diagnoses those two old motions, not the ability of a public sensor to find a real new movement.

After that gate passed, two independently changed first far aims from the existing TT129 holdout were assigned to a single matched causal test. The native prefix and motor-prior queries remain standard 30 Hz. Only the corrected nominal forward twin receives 120 Hz fitted `z` and `vz`, with an otherwise identical proposal budget, perturbation votes, and final hard 55 mm nominal interior bound. Both motions, if available, are physically replayed once at the exact same new attained state through the actual impact. No true plant state enters nomination. [Held vertical-correction protocol](vertical-protocol.json)

## Causal correction did not yield a different paid interior stroke

| New physical aim | Absolute height error, original → dense | Absolute vertical-speed error | Uncorrected interior shortlist | Corrected interior shortlist |
| --- | ---: | ---: | ---: | ---: |
| 6500 | 2.61 → 0.33 mm | .0468 → .00849 m/s | 7 | 0 |
| 7776 | 1.85 → 0.41 mm | .0170 → .00772 m/s | 9 | 8 |

On 6500, the ordinary-belief proposal made a real legal return at 53.9 mm radial distance and the opponent answered. The corrected search did not produce an eligible physical attempt. On 7776, the corrected and ordinary-belief planning chose **bit-identical motion tapes**. Both exact attained-state branches landed and were answered after a real 39.2 mm contact. All issued branches were clean over 2,360 CAD samples. The ordinary continuous control also returned both of these changed incoming balls. There is no new rescue or broad transfer claim. [New cameras, choices and matched physical tapes](vertical-forks.json.gz)

The two stages distinguish prediction from discovery. Correcting vertical state was enough to reject both known false-legal paths, and the live correction really was closer to the native state at the new planning decisions. It still did not find a distinct better movement. The next useful comparison would hold the candidate shortlist fixed and ask whether a more accurate forward belief re-ranks or rejects existing motions reliably, without letting a changed cost surface discard already playable proposals during generation.

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt134_teacher_state seal
nice -n 6 python -m scripts.experimental.tt134_teacher_state run
python -m scripts.experimental.tt134_vertical_receiver seal
nice -n 6 python -m scripts.experimental.tt134_vertical_receiver run
python -m pytest -q tests/test_tt134_teacher_state.py
```
