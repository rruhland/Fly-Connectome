# CL1688 · Independent joint corrections on the first visible rise

**The earlier visual read changed the motor without adding hits.** The two models improved their practice reward from 6.021 to 6.477 and 6.471. The earlier one lost seven hits on the two development rosters. Removing the additional optical signal from that fitted motor left every score unchanged.

[Design](PROTOCOL.md) · [Training](../../scripts/continual/branch_rates.py) · [Early fit](fast.json) · [Delayed fit](delay.json) · [Screen](screen.json.gz) · [Turn recount](../cl1692_response_drive/motion.json)

Each model starts with [CL1680](../cl1680_shared_opening/README.md). It learns three separate rate corrections as functions of the public arrival forecast. The fast model can also react between two rising observations and the ordinary revision. Use the first point with positive vertical speed and the next later sample, convert their secant to equivalent speed at 20 mm, divide by optical speed at activation and split at .68. Both use .71 after revision. This early threshold comes from practice observations. Position, rate and actuator feedback continue during each movement.

Practice used 45 active CL1652 and CL1668 films, each with ordinary response and with the shoulder and elbow response shapes exchanged while keeping long gains. Replay the original controller to produce incoming estimates. For 14 rounds compare 64 paired perturbations, best and mean, weighting mean reward .55 and worst .45 across the two arms and three ballistic timings. Include losses for rapid turns and residual movement.

## Fixed camera histories

Replay both CL1680 and CL1684, 24 offers each including inactivity. Each variant carries its own joint response. Reproduce the original motor commands. The altered ball does not feed back into the recorded images. Count consecutive powered hits from physical contact two before expiry with speed >50 mm/s and rise ≥45 mm. High uses ≥50 mm. Floor sums each offer's minimum at −10, 0 and +10 ms. Reached counts offers with at least one, two and three. Turns count rapid measured pitch reversals.

| Policy | Hits | High | Floor | Reached | Turns |
|---|---:|---:|---:|---:|---:|
| Original | 60 | 55 | 52 | 43 / 16 / 1 | 18 |
| Fast | 53 | 48 | 46 | 43 / 8 / 2 | 28 |
| Delayed training | 55 | 50 | 47 | 43 / 9 / 3 | 19 |
| Fast with early cue removed | 53 | 48 | 46 | 43 / 8 / 2 | 28 |
| Fast with early cue reversed | 55 | 50 | 46 | 43 / 9 / 3 | 28 |
| Fast with fixed response | 62 | 61 | 57 | 38 / 14 / 10 | 27 |
| Reset per offer | 56 | 55 | 52 | 39 / 12 / 5 | 27 |
| Activation snapshot | 59 | 54 | 47 | 43 / 10 / 6 | 28 |
| Exchange memory at boundaries | 49 | 45 | 43 | 40 / 8 / 1 | 27 |

Fast scored 29 vs 31 and 24 vs 29. All two gains and nine losses were on .78 drops. Totals on first offers fell from ten to nine. Fixing the response yielded many triples but lost five weak first lifts. Reject both models. Test which contact can still change at the instant the evidence arrives. See [CL1691](../cl1691_rise_authority/README.md). About 93.54 CPU seconds for fits and screen.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.branch_rates fast
.venv/bin/python -m scripts.continual.branch_rates delay
.venv/bin/python -m scripts.continual.branch_rates_screen
.venv/bin/python -m pytest -q tests/test_branch_rates.py
```

The shared test uses the supplied CL1689 and CL1692 outputs as well.
