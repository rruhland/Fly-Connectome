# CL684 · Different decisions without a net gain from body attention

[Protocol](PROTOCOL.md) · [Direct controller](../../scripts/continual/body_attention.py) · [Audit](../../scripts/continual/body_attention_score.py) · [Tests](../../tests/test_body_attention.py) · [Results](results.json)

Read a joint command on each cycle from a local weighted regression over measured movements. The first seven inputs are the assisted optical cue and side. Another 20 inputs are displacement of the reference since the cue, tracking error, measured velocity and previous command. Use 32 neighbors from the 140 stable CL673 practice movements, matched by fraction of forecast time before the forecast and elapsed cycles afterward. The readout predicts change in reference in joint stride units and clips it to the original limits. The learner receives current body feedback but no additional camera forecast. The coefficients are fitted for the query from practice. There is no learning across test decisions. This evaluates acquisition on fixed approaches.

| Readout | Legal | Stable |
|---|---:|---:|
| Rolling reference | 69 | 64 |
| CL640 original | 60 | 52 |
| CL673 stable only, inverse | 69 | 59 |
| Cue only, direct | 68 | 59 |
| Cue and body, direct | 68 | 59 |
| Reverse body correction | 68 | 61 |
| Rotate training states | 66 | 55 |

On 93 native CL510 arrivals, using body feedback gained three legal decisions and lost three versus cue only, with two stable gains and losses. Against the inverse with the same library it gained three and lost four. Reversal did better on stability. Stop this readout. The remaining gap calls for a better choice of movement or updated optical evidence during the movement.

The first attempt exposed a singular design because diagonal regularization had been written to a NumPy copy. No case files were generated. The corrected implementation explicitly indexes the diagonal and the test includes constant and duplicate state columns. Recreated the CL673 stable-only control exactly and verified native outcomes and public commands. Run `python -m scripts.continual.native_batch body_attention 0 1 2 3`, then `python -m scripts.continual.body_attention_score`. Recorded CPU 110.94 s.
