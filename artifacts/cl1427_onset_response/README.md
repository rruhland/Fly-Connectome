# CL1427 · What the arm can learn from a similar first movement

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/onset_response.py) · [Replay](../../scripts/continual/onset_response_score.py) · [Results](results.json) · [Follow-up](SUPPORT.md) · [Support test](../../scripts/continual/onset_support.py) · [Support results](support.json) · [Tests](../../tests/test_onset_response.py)

**Learning a separate startup response improved the first five forecasts on Desk 65. The benefit reversed when earlier commands differed.** Keep this as an offline diagnostic. The candidate missed all six abrupt reversals and failed the requirement to preserve full-recording accuracy against [CL1313](../cl1313_servo_state/README.md).

## Same recorded movements, different experience

Read the public [Desk 65 pitch recordings](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) in order. Learn from activations 41–50 and predict the next measured shoulder, elbow and wrist increments in 51–58. Score before updating. The opening is the first five intervals per activation. Error is mean absolute degrees per joint, pooled within each window. All 197 intervals scored, including 40 opening and 72 with unchanged targets. First refers to activation 51.

| Forecast | First opening | All openings | After opening | Held | All |
|---|---:|---:|---:|---:|---:|
| Learned startup | .07709 | .05488 | .07627 | .05644 | .07192 |
| Remove startup term | .09141 | .06557 | .07796 | .06027 | .07545 |
| Freeze learned model after 50 | .07605 | .06872 | .07999 | .06225 | .07770 |
| Start at 51 with table prior | .16166 | .06946 | .08509 | .06273 | .08192 |
| Start at 51 with zero prior mean | .23675 | .07839 | .08434 | .06161 | .08313 |
| Reset to table each time | .16166 | .14554 | .10572 | .07749 | .11380 |
| CL1313 adaptive | .12292 | .06796 | .06985 | .04793 | .06946 |
| CL1313 residual recall | .08523 | .05643 | .07445 | .04989 | .07079 |
| CL1420 response with Desk history | .10626 | .09002 | .08606 | .06475 | .08686 |
| CL1420 response from table at 51 | .16476 | .11149 | .09065 | .06774 | .09488 |
| Frozen table response | .16476 | .15277 | .10926 | .07391 | .11810 |
| Predict zero motion | .25267 | .20417 | .11295 | .06986 | .13147 |

Online kernel ridge regression combines the table prior's command response with a nonlinear correction for target gap and recent motion. An additional term uses earlier three-joint command prefixes at the same index in the first eight exchanges. The fit updates by extending a Cholesky factor after each encoder receipt. Only the commands issued so far and observations at hand are available. CL1420 keeps its linear coefficients fixed during each attempt and updates between attempts. All other learning models here can update within attempts.

- **Opening gains.** Continuing to learn cut opening error by 20.1% vs freezing, winning five and losing three. Earlier Desk experience cut error 21.0% vs the fresh table start, winning seven and losing one. Removing each best recording left gains of .00853° and .00458° respectively. The first activation alone slightly favored frozen.
- **Cost.** Against CL1313 adaptive the opening improved on seven of eight, with a loss on 54. Full error worsened on six. Opening error projected through the fixed Ready tangent fell from .688 to .524 mm, but full error rose from .668 to .699 mm. These are estimates from encoders. CL1313 called two of six abrupt reversals vs zero here. Neither called any of the three held reversals or had false calls. No stillness or stop inference.
- **Simulation.** Replaying the public [CL1420](../cl1420_as_placed/README.md) commands and encoders reproduced the three stored response summaries at all 32 active starts. Four inactive holds supplied no motion. Train separately on the first four activations of each room and score the last four. Averaging rooms, startup / removed / CL1313 adaptive gave .02795 / .02924 / .02862° opening and .02305 / .02347 / .01967° full. Residual recall did better at .02398 / .01889° opening / full.

## Does startup experience transfer?

The exploratory follow-up used the same eight Desk targets. For each first request, rank previously completed activations by distance to that request alone. Refit on the first eight increments from each of four earlier starts in chronological order. Both groups receive 32 lessons. Distances are RMS across joint targets, relative to their respective activation references.

| Earlier first requests | Distance in counts | Opening with startup | Without | CL1313 adaptive | Residual recall |
|---|---:|---:|---:|---:|---:|
| Four nearest | 0–5.23 | .05313 | .06752 | .06977 | .05975 |
| Four farthest | 8.04–13.29 | .08459 | .07094 | .07833 | .07484 |

**Adding the startup term helped all eight with near experience and hurt all eight with distant experience.** These are two readings of the same development panel. Ranking also changes which earlier trajectories the estimator sees.

All 32 CL1420 starts used positive first increments on all three pitch axes. All eight Desk targets used negative increments on all three. The nearest simulated start in each room was 13.53–20.32 counts away from the recorded Desk targets, farther than even the distant Desk comparison. No conclusion about different physical actuator laws follows from this crossover alone.

| Source → destination | CL1420 warmed / fresh | Startup warmed / fresh |
|---|---:|---:|
| Each CL1420 room → Desk 51–58 | .10529 / .09488 | .08363 / .08192 |
| Desk 41–50 → each full CL1420 room | .03928 / .03213 | .03404 / .02776 |

Full error averaged over four alternate histories. The CL1420 response helped rooms 0 and 2 in both directions and hurt 1 and 3. The new estimator showed the same split toward Desk but lost in all four rooms on the opposite transfer. Retain the existing players. A useful next comparison would match the direction and span of first movements in simulation before attributing the difference to a changed arm. Historical replays cannot establish outcomes under changed commands, durable physical learning or improved play.

## Reproduction

From the repository root with the public Git object available locally, run the following. The model uses NumPy and SciPy, assumes a nominal 30 Hz and caps its offline fit at 1,024 training intervals. Its storage and per-observation cost grow quadratically with experience. No timing qualification.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.onset_response_score
.venv/bin/python -m scripts.continual.onset_support
.venv/bin/python -m pytest -q tests/test_onset_response.py
```

Recorded CPU 17.52 s for replay and 1.08 s for the follow-up. Six tests passed, including independent batch solves at each prefix, future independence, history selection and file pins.
