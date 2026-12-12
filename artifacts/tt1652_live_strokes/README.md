# Four shared postures in fresh rapid games

The [isolated gain](../tt1651_shared_strokes/README.md) did not carry into full TT1366 play. Twelve new starts were assigned before play. The four learners started with the same TT994 memory and carried their separate experience to each next start. The deployed correction read only public camera and body history after a previous legal return. The simulations issued direct rate-limited joint commands. Only arm failure ended each run. Replacement serves added zero.

| Value learning | Total | Median | Immediate failures | Physical answers |
|---|---:|---:|---:|---:|
| Online | 28 | 2 | 1 | 28/28 |
| Incumbent | 28 | 2 | 1 | 28/28 |
| Frozen values | 28 | 2 | 1 | 28/28 |
| Cold values | 24 | 1.5 | 1 | 24/24 |

Every score matched between online, frozen and incumbent. The online learner chose the fourth offset on 15447, 10209 and 2822 and lost all three, as did the incumbent on these shots. Frozen chose that same offset twice more. Cold starts without the paired training awards. All four retain the base motor and its independent online memory. Evidence favors retaining earlier experience over cold values here, but gives no live advantage over the original player.

[Sealed online protocol](online/protocol.json) · [Joint readout](bank.npz) · [Command and switch audit](../tt1653_stroke_audit/summary.json) · [Movement availability](../tt1654_rapid_options/options.json)

## Reproduction

Use separate processes for play and verification. The original combined entry point completed every game but left the native far drive installed when the verifier tried to attach it again. The separate verifier reads saved games without changing actions or enrollment. In a clean copy with the sealed plans, reproduce each mode with these commands, changing the mode to prior, frozen and cold in turn. Run the audit once all roles are present.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
.venv/bin/python -m scripts.experimental.tt1652_reissue play online 0
.venv/bin/python -m scripts.experimental.tt1652_reissue verify online
.venv/bin/python -m scripts.experimental.tt1653_stroke_audit
```

The physical checks in TT1654 can be repeated with the sealed plan and separate invocations of `scripts.experimental.tt1654_rapid_options capture 0` and `scripts.experimental.tt1654_rapid_options grade 0`. The practice runner TT1651 takes `run 0` with the same environment and sealed protocol.

## Which arrivals defeated the controller?

Separate replay verified 16,381 commands over 48 complete streaks. The [audit](../tt1653_stroke_audit/summary.json) recomputed the entire value memory and selected actions. On the online side, 11 of 12 openings returned. Of the 28 physical follow-ups, 19 changed at least two measured dimensions from the previous bounce and 10 were returned. Nine were successive such changes and five were returned. The arm returned 3/6 crossings under the separate receiving-line test. There were two brush fallbacks and no bounces beyond 1.10 m depth. This panel does not establish full reachable coverage.

[TT1654](../tt1654_rapid_options/options.json) captured all 28 ordinary approaches both at onset and at control six. All 56 original checks agreed. Nine of eleven follow-up faults made contact. The four practiced offsets could save four faults, the four random offsets also four and the combined set five. Every recoverable fault had a multi-dimensional change. Gains here assume hindsight and independent trials. They cannot be added to any live streak.

[TT1655](../tt1655_missed_choices/summary.json) verified all public prefixes and recomputed scores before each actual feedback update. On each of the three live replacements, no trained offset could return the shot. Two of the four recoverable shots had the wrong top alternative. On the other two, the ordinary stroke was scored above 0.5 and even the best alternative failed to clear the 0.1 improvement margin.

| Missed launch | Winning offsets | Ordinary estimate | Best alternative and estimate |
|---|---|---:|---|
| 2737 | 2 | 0.74 | 2 at 0.79 |
| 5657 | 1, 3, 4 | 0.79 | 2 at 0.61 |
| 4222 | 1, 3 | 0.18 | 4 at 0.24 |
| 4853 | 2 | 0.72 | 2 at 0.43 |

Offset 2 had three rescues among six nearby earlier distinct launches for each of 2737, 5657 and 4853. It failed on 5657 and was the only successful alternative for the other two. Local success counts alone cannot separate these cases. Preserve the incumbent. The next effort should teach how the joint change affects the ball given this swing, including when the original contact will send it out.

[Scoring code](../../scripts/experimental/tt1653_stroke_audit.py) · [Physical practice](../../scripts/experimental/tt1654_rapid_options.py) · [Choice decomposition](../../scripts/experimental/tt1655_missed_choices.py) · [Regression tests](../../tests/test_tt1650_side_evidence.py)
