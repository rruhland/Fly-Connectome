# CL132 · A large change is detectable through outcomes, but vision wins

[Plan](PROTOCOL.md) · [Filter](../../scripts/continual/hidden_grip.py) · [Paired scoring](../../scripts/continual/hidden_grip_score.py) · [Results](results.json) · [Actions](actions.npz)

**Do not replace the calibrated wrist reading.** With a .18 rad change in each direction the filter improved on frozen by 7.21 and 4.50 mean target hits. It also lost 4.88 and 3.67 targets on the neutral grip. The learned response beat the simpler cold filter by just .41 on earned large twists. Only the later large-twist case passed the full improvement rule. The feedback and neutral retention criteria failed to replicate.

Each cell reports mean requested-half hits / legal returns. The CL129 practice schedules, initial goals, grip signs, and fixed vs concurrently changing goal are averaged on the same arrivals. The ordinary TT2051 stroke does not aim. Frozen uses CL129 without any grip correction. Visual uses the CL071 wrist estimate with its extra paired image practice and exact uses a supplied angle. Neither supplies the grip to the two-bit filter.

| Roster | Twist | Ordinary | Frozen | Outcome filter | Wrist visual | Exact |
|---|---:|---:|---:|---:|---:|---:|
| Later 55 | 0 | 15.50 / 31 | 23.39 / 32.94 | 18.51 / 32.12 | 22.88 / 33.02 | 23.39 / 32.94 |
| Later 55 | ±.06 | 15.50 / 31 | 18.64 / 30.29 | 17.68 / 30.95 | 22.58 / 32.62 | 22.92 / 32.31 |
| Later 55 | ±.18 | 7 / 14 | 6.52 / 17.91 | 13.73 / 24.91 | 19.81 / 33.00 | 19.92 / 32.96 |
| Earned 41 | 0 | 9.50 / 19 | 13.83 / 19.09 | 10.16 / 19.04 | 13.62 / 19.09 | 13.83 / 19.09 |
| Earned 41 | ±.06 | 8.25 / 16.50 | 10.83 / 17.60 | 9.68 / 17.72 | 13.08 / 18.62 | 13.62 / 18.69 |
| Earned 41 | ±.18 | 4.50 / 9 | 2.91 / 9.34 | 7.41 / 13.29 | 11.18 / 18.45 | 11.45 / 18.48 |

The filter reached 13.8 and 13.7 targets with constant and changing goals on the later large twist, and 7.4 and 7.4 earned. Writing only on legal returns gave 7.60 and 5.00 averaged over goal conditions. Writing only on faults gave 11.47 and 5.91. Updating on legal versus illegal without the side bit gave 12.37 and 6.75. At the smaller twist, skipping failures helped compared with full feedback. The results include first shots, first five, gains and displaced wins relative to frozen, revisit and stress performance. Visual preserved 12.71 and 8.84 large-twist targets across both endpoint changes vs 8.61 and 5.47 with the filter.

**Mechanism and limitations.** The [COIN implementation](https://github.com/jamesheald/COIN/blob/796a8dad3861cbc7c5702ae2d0925f2421e9b9eb/COIN.m#L580-L820) separates prediction under context uncertainty from assigning responsibility after observing feedback. Here a small discrete filter uses that ordering. Each possible shift translates the learned CL129 action response. Choose a wrist correction by its average expected score. Then update the seven probabilities from the two public outcome bits. Only these probabilities continue to change. Transfer of the shared fit assumes the effect of the grip is a translation, with extrapolation beyond the practiced range. The controller has no switch clock. The informed reset control sees block boundaries. No effect on subsequent arrivals, physical transfer or full game scores was tested. Scoring took 6.34 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.hidden_grip_score
.venv/bin/python -m pytest -q tests/test_hidden_grip.py
```
