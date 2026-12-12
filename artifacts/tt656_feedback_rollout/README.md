# One-pass closed-loop practice

**Validated on every TT655 practice arrival.** All 296 legal labels matched, the maximum loss difference was below 8 × 10⁻¹² and all 2,958 observed commands matched the Python calculation within 10⁻⁹. Two simulated policies over 148 approaches took 5.11 CPU seconds including readout and loading the body history. The prior TT655 experiment took 46.90 CPU seconds including its three extra open-loop controls and causal checks. The ratio describes the two complete grading jobs. Compilation and startup are excluded.

The compiled variant inserts a fixed-size feedback calculation into a temporary copy of the pinned TT29 actuator loop. Each tick uses only the current and previous encoder readings, reference and optical drive. The simulation is confined to an isolated training evaluator. The original court and its source remain unchanged. A control record can end early when the isolated trial terminates.

[Protocol](protocol.json) · [Parity results](summary.json) · [Implementation](../../scripts/experimental/tt656_feedback_rollout.py)

```bash
python -m scripts.experimental.tt656_feedback_rollout test
```
