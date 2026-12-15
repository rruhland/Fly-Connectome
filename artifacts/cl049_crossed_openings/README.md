# CL049 · One acquired opening works on both mounts

[Plan](PROTOCOL.md) · [Fourth live condition](../../scripts/continual/crossed_openings.py) · [Paired comparison](../../scripts/continual/crossed_score.py) · [Opening outcomes and command differences](results.json) · [First three conditions](../cl048_live_stand/README.md)

**Keep TT2051 as the common opening control for this development challenge.** It returned all twelve opening shots on both mounts. TT994 did so on the clamp and lost nine when moved to the stand. There is no justification here for a learner that identifies the mount and switches between these two opening movements. Continued learning needs an opportunity to outperform the best common stroke.

| Fixture | Opening | Legal openings | Earned wins | Total | Median | Immediate faults |
|---|---|---:|---:|---:|---:|---:|
| Clamp | TT994 | 12/12 | 2/14 | 14 | 1 | 0 |
| Stand | TT994 | 3/12 | 7/10 | 10 | 0 | 9 |
| Clamp | TT2051 | 12/12 | 1/13 | 13 | 1 | 0 |
| Stand | TT2051 | 12/12 | 9/21 | 21 | 1.5 | 0 |

All rows played TT2051 on earned deliveries. The last two used the same frozen motor throughout. Each row played the same twelve historical TT2280 assignments. On every first playable ball the opponent contact, bounce, receive line, onset and incoming optical vector matched across configurations. For each motor, the largest absolute discrepancy between mounts in the first joint readings and references was below 2e−14 rad. Commands from commitment through the earlier of the two opening contacts matched within 4.6e−12 for TT994 and 2e−13 for TT2051. The different motors issued different opening commands in every comparison. No manual initialization of the paddle from a saved grip was used.

With TT2051 throughout, moving to the stand added eight total returns on this panel. This is a comparison of whole game sequences. Subsequent trajectories depend on earlier shots, so the extra returns do not identify eight distinct arrivals saved by the same action. TT2051 continued to struggle on high replies. Neither fixture has qualified on this challenge. The fourth cell took 59.86 CPU seconds of measured game time.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional regeneration in a clean direct folder
# .venv/bin/python -m scripts.continual.crossed_openings
.venv/bin/python -m scripts.continual.crossed_score
.venv/bin/python -m pytest -q tests/test_live_stand.py
```

## Independent replay of physical events

[Replay code](../../scripts/continual/live_witness.py) · [Clamp TT994](../cl048_live_stand/clamp/witness.json) · [Stand TT994](../cl048_live_stand/stand/witness.json) · [Stand TT2051](../cl048_live_stand/all/witness.json) · [Clamp TT2051](witness.json)

With the learner removed, TT1188 replayed 11,737 six-joint commands across 48 streaks and 52 points. The native events and opponent placements matched the original digests, including all 184 observed racket contacts. All four configurations encountered one opening that produced no playable feed. Each replacement carried the original score. The checker used the same opponent, native engine and stand adapter, with a separate contact observer and command replay. This verifies reproduction on these twelve assignments per configuration. Replay cost 223.26 CPU seconds including setup.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
for role in clamp stand all clamp_all; do
  .venv/bin/python -m scripts.continual.live_witness "$role"
done
```
