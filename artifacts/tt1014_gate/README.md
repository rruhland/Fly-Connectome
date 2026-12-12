# Replay and sensitivity of the outcome learner

[Design](protocol.json) · [Comparison](summary.json) · [Checkpoints](gate.json) · [Implementation](../../scripts/experimental/tt1014_gate.py)

Recomputed all 142 public +6 optical keys in TT969. The stored support bank uses the first 24 TT905 games. Its fifth-neighbor distances reproduced all measured ratios. The TT1013 learner reproduced the 119 eligible decisions and selected training awards. The trained state uses earlier TT1000 outcomes. The carried state also includes the 119 selected TT1013 awards on archived TT969 approaches.

On the seven decisions where editing could change the award, keep the factual chosen-action history and filter out its earlier successes or failures. This holds earlier actions fixed, unlike independently running the learning conditions.

- Omitting earlier faults prevents the two additional saves over freezing, on launches 4372 and 8629.
- Omitting earlier wins spoils a legal return on launch 9502 and repairs a miss on 11641.
- Leaving out all prior observations from launch 5095 eliminates **both** additional saves over freezing. No other single launch eliminated either of these two saves.

The small advantage of the online selector depends on one lesson. These comparisons are historical, and no grade here measures the following rally.

For deployment initialize `gate = G.load('carry')` once and `distance = G.support()`. Use `G.load('trained')` only to replay TT969 from before that practice. At +6 obtain `ratio = distance(H.view(x6) / phase.SCALE[:6])` with TT830 and so101_phase. At +10 on a valid TT1000 packet, compute `f = G.R.feature(packet, ratio)` and `a = int(gate.choose(f, bool(np.any(learned))))`. Issue the TT1001 learned change only for action one. After the award call `gate.observe(f, a, 1 - int(legal))` exactly once, including eligible strokes where no change was offered. No training example is contributed by an ineligible stroke. `G.state` and `G.restore` round trip the online state. Use the trained checkpoint only with later, disjoint launches.

Run `python -m scripts.experimental.tt1014_gate run`.
