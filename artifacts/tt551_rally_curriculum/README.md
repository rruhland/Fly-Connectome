# TT551 — easier physical practice, then the ordinary opponent

Contracting the actual reactive TT478 opponent's request variation made the unchanged direct player rally longer in a six-start commissioning check. This did not make every point easier. The central law shortened the 22-return stock point to two, while turning another stock zero into 23 answered returns. The question for the next stage is whether spending some **unassisted** practice in this band improves play when the original opponent range returns.

| Six complete commissioning points | Original TT478 requests | Contracted TT478 requests |
| --- | ---: | ---: |
| Own legal returns / actual far deliveries | 26/32 | 43/49 |
| Powered answers | 26 | 43 |
| Median | 1 | 4.5 |
| Zero points / at least five | 2 / 1 | 0 / 3 |
| Ten or more | 1 | 1 |
| Consecutive score vectors | 1, 2, 0, 22, 1, 0 | 6, 8, 23, 2, 1, 3 |
| Opening no-feeds | 0 | 0 |

The unchanged far carriage executed its own physical shots. Its independent seeded requests were contracted around the midpoint of their ordinary central band. No release was skipped, reset, or reclassified. The actual measured bounce central-80% lateral span fell from 44.6 cm to 22.9 cm, much less than the contraction of the requested locations (42.8 to 5.55 cm). Actual depth still spanned roughly 34 cm, and speed did not contract. All twelve terminal misses (six per role) physically touched the paddle, and all twelve points ended in an arm fault. The result is easier real legal departure under reduced lateral variation, not extra credit for unreceived balls. [Native receipt summary](commission.json) · [Actual trajectory and miss audit](physical-audit.json)

## Learning without a coach

The two pupils start from the same previously learned but frozen TT503 direct controller. Both train on the same 12 assigned chronological measured releases and use the same stochastic interventions and limits. The curriculum opponent uses 16%, then 55%, then 100% of ordinary request variation in three four-point blocks. The other uses the original law throughout. Equal practice means equal assigned points, and the realized delivered and learned-reward counts are reported separately. All points play to their natural referee decision. No different streak length is manufactured by extra serves, and a point is not a win-carry streak.

The new readout learns two signed gains from its own trials. The gains modulate the **real-time** stock joint drive and its error relative to achieved proprioceptive movement. The reader emits only a signed joint command for this clock, bounded by the unmodified native position and rate limits. It does not recall, queue or reissue a stroke. At the start of a visible approach, the training gain has a random bounded component that is tried on that ball exactly once. A regularized contextual least-squares fit measures which gain was associated with a legal landed return and, more weakly, with returning the next powered ball. Legal game-winning shots receive full credit. The next point uses all unambiguous earlier measurements, including faults. The fitted gains begin at zero without extra exploration at deployment. No new backpropagation, near planner, coach, frozen counterfactual, hidden target or native world state is used by the acting arm.

A source review caught the initial wrapper rearming on legal score timing. The seven resulting trial tapes are preserved in `pre-visual-only/` and contribute nothing to this comparison. The revised arm rearms only after seeing actual outward motion and then a later inward observation. Legal outcomes are attached to completed recorded windows after a physical point, using a separate evaluator. The same measured assignment and stock-only commission are pinned unchanged. [Original registration](protocol.json) · [Revised optical-only registration](protocol-visual-only.json)

## Training and ordinary-opponent transfer

Equal 12-point courses yielded 44 legal returns from 53 actual offers under the ramp (43 powered), compared with 27 from 36 when practicing ordinary throughout (26 powered). Each had two opening no-feeds, one actual point won after a legal shot the opponent failed to return, and nine arm faults. All 53 and 36 unambiguous real causal outcomes entered the respective fits, including misses. At least one signed control changed by more than .02 on 52 and 35 of those windows respectively. The ramp therefore bought more actual successful practice and more feedback under an equal assigned point count, not equal physical CPU or an equal number of learned strokes.

The eight separate held assignments used the original, uncontracted TT478 law in all roles. They do not inform the fits. An independent audit checked every chronological lesson against the fitted endpoint and each held point against its frozen coefficients.

| Eight complete ordinary held points | Frozen entrance | Ramped training | Equal ordinary training |
| --- | ---: | ---: | ---: |
| Legal returns / real deliveries | 43 / 50 | 27 / 34 | 19 / 26 |
| Powered answers | 42 | 26 | 18 |
| Median legal returns | 3.5 | 3 | 1.5 |
| Zero points / at least five / at least ten | 1 / 3 / 2 | 0 / 2 / 0 | 1 / 1 / 1 |
| Best | 18 | 7 | 10 |
| Compact legal / deliveries (median) | 23 / 27 (4.5) | 14 / 18 (3) | 15 / 19 (2) |
| Lateral legal / deliveries (median) | 20 / 23 (1) | 13 / 16 (2.5) | 4 / 7 (1) |

The ramp outscored equal ordinary training head-to-head in six points, gave up one and tied one. It beat neither the total nor the median of the unchanged entrance. Against entrance, the ramp had three gains, four losses and one tie. It kept all seven formerly legal openings and saved the eighth. The two longest inherited points deteriorated after their initially paid strokes changed subsequent balls (compact 15465 11→3 and lateral 14105 18→4). These are not identical-ball losses. All 24 held points completed naturally. No opening feeds were missing, and each role also earned one additional legal winning return that was not powered back. No continuation service was used after the official decision because the experiment unit is one complete point.

**The easiest band is useful for feeding own experience, and the ramp improved the learned controller relative to equal point-budget ordinary training. This motor update does not reliably preserve the unassisted original skill.** Do not promote the learned gains as a general player or read the 17-return easy practice point as a wider result. The actual assigned points, signed controls, event ledgers, and outcomes are preserved for future training work. [Full paired results](results.json) · [Factual scope, faults, support and contact audit](physical-audit.json) · [Ramp endpoint](endpoint-curriculum.json) · [Ordinary endpoint](endpoint-ordinary.json)

## Signed-only witness of an actual opening rescue

On lateral release 10889, the original and ramped actors received exactly the same ball and both contacted it at the same 1.325 s clock, with less than 1 mm between measured contact locations. Original forward separation was 3.811 m/s and the ball landed on the near half. After ramped practice, it was 4.105 m/s and the ball landed legally and drew a real powered reply. Vertical speed rose only from 1.899 to 1.910 m/s. The next ball was a genuine arm fault. Equal ordinary training also failed the matched opening. Independent replay using only previously issued controls reproduced events and placements for the original and ramped roles, with zero stock-arm penetrations across 2,471 monitored native substeps. The minimum sampled separation was 15.92 mm. [Signed and clearance receipt](signed-opening-rescue.json)

On one core, the valid trial used 65.5 s CPU to commission the easier law against archived stock controls, 128.3 s for both courses, and 167.8 s for the fresh three-role comparisons. These are summed physical run times, not learning deadlines or simulated match duration. No additional gain sweep was run.

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt551_rally_curriculum course --core 4
python -m scripts.experimental.tt551_rally_audit
python -m scripts.experimental.tt551_rally_witness --core 4
python -m pytest -q tests/test_tt551_rally_curriculum.py
```
