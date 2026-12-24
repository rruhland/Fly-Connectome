# CL754 · The same simulated drop sustained 63 or five active hits

[Single disturbance, 63](single-63.mp4) · [Repeated disturbance, five](repeated-5.mp4) · [Protocol](PROTOCOL.md) · [Verification](../../scripts/continual/finish_flex.py) · [Render](../../scripts/continual/flex_movie.py) · [Results](results.json)

**Reusing the disturbance changed the result sharply on release 75121.** Both starts used the same flexible tool, swapped actuators, ordinary rolled cameras and negative initial disturbance sign. They ran the same [CL749](../cl749_shaft_control/README.md) centered direct controller. The first passive hop counts zero. The motor updated from public observations inside each drop with no retained bounce memory. Both use assumed geometry, a rebound prior, nominal timing, a still starting reference and an assumed .36 s lateral correction interval. This is a sensitivity test on a known simulated start.

| 75121 flexible | Single | Repeated |
|---|---:|---:|
| Consecutive active impacts | 63 | 5 |
| Contact indices | 2–64 | 2–6 |
| Active interval in seconds | .528–22.268 | .528–1.632 |
| Minimum upward speed in mm/s | 90.1 | 71.3 |
| Median rise in mm | 151.9 | 90.7 |
| Within 140–180 mm | 55/63 | 0/5 |
| End | Off edge | Settled |
| Measured path after expiry | 1.68° | .47° |
| Near Ready | No | Yes |

The first three impacts agreed. The second disturbance began at .840 s, just after the third impact at .815 s. The fourth impacts happened at the same time (1.102 s), but surface speed was 191.4 vs 124.6 mm/s. Encoder readings and commands first differed at .867 s and camera-based input at .900 s. The recurrent condition had five disturbance events. Angular reversal and motion limits still matter. Even the longer run had 381 measured joint reversals across the arm over 21.9 moving seconds. At least one joint used the full eight-count step on 367 of 678 changed writes. Physical smoothness and readiness remain unverified.

## All matched CL753 starts followed to termination

| Per 24 starts | Best | Median | Active hits | Within 140–180 mm | Edge / settled | Near Ready |
|---|---:|---:|---:|---:|---:|---:|
| Single rigid | 48 | 2 | 169 | 78 | 10 / 14 | 4 |
| Single flexible | 63 | 1 | 107 | 79 | 7 / 17 | 11 |
| Recurrent rigid | 20 | 2 | 117 | 44 | 10 / 14 | 6 |
| Recurrent flexible | 19 | 1 | 52 | 26 | 6 / 18 | 10 |

On flex the single condition gained 55 total hits over recurrent, but **removing 75121 gives 44 vs 47**. On rigid removing 75109 and 75121 gives 96 vs 97. Recurrent stress changes which runs last and can also improve some runs. The 12-second [CL753](../cl753_repeat_settling/README.md) comparisons stand. The direction and repetition of this perturbation are hypothetical and overpredict motion on at least one quiet real hold. No general rate for physical jitter can be inferred.

## Reproduction

The independent reviewer first_strike_uncertainty reconstructed the five signed disturbance onsets and 777 camera packets, reissued all 2,192 actions across both records and verified exact measured motion and collisions.

Use the [CL752](../cl752_finish_repeat/README.md) rendering environment. Verify that all new CL753 records except the single flexible 75121 had already ended by 12 seconds. Generate the same start to 60 seconds including the held reference after expiry. Check the earlier marks, trace and contacts, reissue the policy and collision path. Reuse the verified CL752 outcome of rigid 75109 and all unchanged CL753 outcomes. The videos rerender the delivered simulated images to the first stopped read and check marks, actions and contacts. Overlaid counts, impact position and rise use evaluator data. About 35.07 Python CPU seconds for the new trajectory and checks excluding Node and video.

```sh
python -m scripts.continual.finish_flex
python -m scripts.continual.flex_movie
python -m pytest -q tests/test_finish_flex.py
```
