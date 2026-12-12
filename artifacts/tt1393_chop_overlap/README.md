# TT1393 · Which forced-chop cases reached live practice?

The [TT1368 reissue](../tt1368_backspin_probe/README.md) tried the chop
on every first earned return. It retained at least 20 rad/s of backspin
after bouncing in starts 01, 02, 04, 06, 07 and 08. The [TT1391 live
run](../tt1391_chop_games/README.md) chose a chop on just one first reply,
start 11. On that shot both the earlier reissue and live run produced
+4.74 rad/s of topspin after the bounce. The other live chops faced
different incoming shots. The forced study therefore did not predict
six successes in this mixed run.

Nine of the 12 complete event histories were identical to TT1366.
Start 03 first changed at leg 2, start 07 at leg 2 and start 11 at
leg 1. Those interventions had matched incoming states and nominal
targets. The live draw did not consult the earlier reissue results.
This overlap check was conducted after the run. Three changed starts
are insufficient to infer a general benefit for the learner.

From the repository root, the original sequence on one CPU worker with
one BLAS thread was

```sh
python -m scripts.experimental.tt1391_chop_games design
python -m scripts.experimental.tt1391_chop_games run 3
python -m scripts.experimental.tt1391_chop_games report
python -m scripts.experimental.tt1391_chop_games witness
python -m scripts.experimental.tt1392_chop_audit
python -m scripts.experimental.tt1393_chop_overlap
```

The design command expects a new protocol path. For existing receipts
run `python -m pytest -q tests/test_tt1391_chop_games.py`.

[Per-start records](summary.json) · [Comparison code](../../scripts/experimental/tt1393_chop_overlap.py)
