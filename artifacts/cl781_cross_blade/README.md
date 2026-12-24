# CL781 · One assisted pitch sequence per release worked on both blades

**The flex teacher's pitch commands preserved the aggregate CL778 result on these eight simulated releases.** With each release played once per blade, 11/16 stayed active through the fourth hit, up from 7/16 on CL761 gradual. This aggregate gain used the same pitch plan on both recipients of each release. The teacher still used hindsight for every release. The two remaining axes and all subsequent control used feedback. This is an offline sensitivity test with no evidence of learning, physical readiness or fresh transfer.

## Evidence

The two [CL778](../cl778_assisted_opening/PROTOCOL.md) extra-speed teachers disagreed on the first assisted write on three seeds and the second write on five. Their public movement requests and measured joint histories matched through that decision on all eight seeds. On six, including all releases where CL778 gained a sequence, even every public camera packet reaching the controller matched. Exact imitation would have required unavailable information. We tested whether those particular differences mattered.

We ran 32 new two-second simulations under the [registered crossover](PROTOCOL.md). Each source teacher supplied its own held-speed and extra-speed pitch references on the opposite blade. Combining those with the original CL778 runs gives each fixed source 16 matched starts per condition. The rows below reuse those same starts. A pair means both the second and third hits were active. Through fourth also requires the fourth to be active. The first rebound remains passive.

| Source for pitch commands | Held pairs | Held through fourth | Extra pairs | Extra through fourth | Extra active hits |
|---|---:|---:|---:|---:|---:|
| Own blade, CL778 | 13 | 8 | 15 | 11 | 51 |
| Opposite blade | 12 | 8 | 15 | 9 | 50 |
| Rigid on both | 12 | 9 | 15 | 9 | 48 |
| Flex on both | 13 | 7 | 15 | 11 | 53 |

- **Flex on both passed.** Against CL761 gradual (11 pairs, 7 through fourth and 37 active hits), four pairs and four through fourth gained, none displaced. Three extra through fourth occurred on flexible recipients. The net through fourth stayed +3 after removing the best release. Against flex held speed it gained five through fourth and displaced one, net +2 after trimming. Relative to the original CL778 extra-speed teacher, it gained 77502 rigid and lost 77508 rigid through fourth. Both fixed sources preserved all the original extra-speed teacher's pairs.
- **Rigid on both failed.** The extra-speed teacher gained two through fourth over gradual and zero over its held-speed comparison. It lost two through fourth relative to CL778 on flexible recipients. Median paired second-hit speed and rise increased by 104 mm/s and 27.6 mm vs gradual, exceeding the flex source's 83 mm/s and 21.6 mm. More speed alone did not rank the outcomes.
- **Recovery remains weak.** Flex on both reached a median 110 mm rise on hit two, compared with 96 mm for gradual. Only three of its 53 active hits landed within 20 mm of 160 mm. Six runs settled, six exited at the edge and four were still open at two seconds. One terminated near Ready, compared with two on gradual. The longest active run was six at cutoff.

## Command and observation audit

The [runner](../../scripts/continual/cross_blade.py) reused the original .70 law from hit two, both actuator orders, camera conditions and CL753 recurring settling. Six starts per condition had zero disturbance, six positive and four negative initial polarity. Each trace had two to four triggers, which produce no perturbation in the zero control. The [scorer](../../scripts/continual/cross_blade_score.py) verified saved input hashes, replayed all 75 exchanges including the initial half-second on each of the 80 trajectories and checked every command and contact. All new trajectories matched the recipient's unassisted history up to the intervention. No pre-gate writes.

All 268 crossed pitch requests matched the donor's issued values, with no missing, clipped or post-impact requests. Gate index, previous five references, first provisional opening index and the discrete horizon to hit two agreed. Actual collision times differed from the donor's by up to 5 ms. Every joint stayed within 34 counts of Ready and eight counts per exchange. Non-pitch commands differed from the donor during 10 of 134 extra-speed writes and 13 of 134 held-speed writes. Only the three pitch commands were shared. The controller kept receiving its actual issued commands.

For flex on both vs gradual, median measured jerk per speed was 643 vs 690 and command jerk per speed 1,153 vs 1,272. Measured reversals per moving second were 16.81 vs 17.10. Median motion after expiry was 1.21° vs 1.58°. Full-size writes rose to 545 from 433, and measured speed rose to 17.22 from 15.67°/s. These unmatched-speed summaries cannot establish smoother motion. The settling stress is an assumed response. This panel did not include the single-disturbance condition or waiting-only intervals.

[Results and paired substitutions](results.json) include continuous timing differences and exact receipt checks. Reproduce from the repository root in the CL775 simulation environment with the public Desk 65 reference available.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
for i in 0 1 2 3; do .venv/bin/python -m scripts.continual.cross_blade "$i" & done
wait
.venv/bin/python -m scripts.continual.cross_blade_score
.venv/bin/python -m pytest -q tests/test_cross_blade.py
```

The four generation processes used 117.826 CPU seconds combined and the final full verification used 16.398, including child processes. This excludes a preliminary replay, tests and analysis.
