# CL178 · Adaptive native search found fragile returns

[Plan](PROTOCOL.md) · [Teacher](../../scripts/continual/native_discovery.py) · [Recount](../../scripts/continual/native_discovery_score.py) · [Results](results.json)

On 51 high misses from CL170 the 11 archived choices left 23 without a return that held at nominal and both ±1 mm offsets. Seven of these had a fragile legal option. **Of the remaining 16 with no legal option, adaptive search found six nominal successes and fixed exploration found four. None survived both perturbations among the four top-ranked proposals.**

| Inputs | Count | Original legal | Fixed legal | Adaptive legal | Fixed stable | Adaptive stable |
|---|---|---|---|---|---|---|
| Earlier | 15 | 2 | 6 | 8 | 1 | 1 |
| Separate | 8 | 5 | 5 | 5 | 3 | 3 |

Both methods stabilized the same four already playable arrivals, indices 100, 104, 131 and 135. The adaptive rule recovered all four on its top choice versus three for fixed exploration.

The teacher used physical diagnostics and repeated attempts. It started from a single selected movement and shaped smooth residuals. Only its four best nominal candidates received perturbed evaluations. The failure limits this local procedure. It cannot prove that better movements are physically impossible, and two offsets give a weak robustness check. Stop this search.

An initial test caught the adaptive rule storing the first common batch at a quarter of its executed magnitude. The code now uses the identical first batch and the tests check this invariant. All 3,703 branches were rerun from scratch. Only corrected results are included. Reproduction took 92.55 CPU seconds excluding imports for the corrected run. Run `python -m scripts.continual.native_discovery_score` to reconstruct the proposals and rankings. The native_discovery module generates the four trial shards in an empty results directory containing the protocol.
