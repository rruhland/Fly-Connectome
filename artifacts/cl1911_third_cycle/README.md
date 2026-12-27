# CL1911 · Learning to power a third rise

**A third lift was reachable on all 24 speed-dependent drops and on one constant rebound.** That result used separate hindsight searches on each release. A single learned readout then earned five triples on 16 later drops, including four across all timing shifts. It kept all openings but lost four earlier pairs. Rapid measured turns rose from three to 19. Keep the readout for simulation studies of choice and coordination only.

[![The same early evidence can favor different recoveries on two materials](trade.png)](trade.png)

**Why these gains matter.** On paired release 190205, [CL1908](../cl1908_motor_rehearsal/PROTOCOL.md) achieved two powered lifts on each ball. The new motor achieved one under constant rebound and three under speed-dependent damping. In the latter it lifted at 176, 135 and 313 mm/s, producing rises of 73, 54 and 62 mm. All three cleared 50 mm at every timing shift. The paired offer 190223 also split in opposite directions. These are genuine cases for testing past visual experience before deciding how to move. No prior lesson was used by the motor in this study.

## What the mechanics allowed

[Plan](PROTOCOL.md) · [Rate envelopes](../../scripts/continual/third_cycle.py) · [Search](../../scripts/continual/third_cycle_search.py) · [Finalists](teachers.json.gz) · [Reissue](../../scripts/continual/third_cycle_review.py) · [Scores](results.json.gz)

Use all 24 pairs of [CL1902](../cl1902_repeat_damping/README.md) development offers, four known setups. Recompute pitch commands, movement and contacts. Keep the recorded optical observations, pan and roll and the original stop. Verify CL1902 and CL1908 rehearsal tapes and contact grades first. Count consecutive powered lifts starting at contact two before expiry, requiring upward speed over 50 mm/s and rise at least 45 mm. Robust requires every one of 13 timing offsets within ±10 ms. Recheck 50 mm separately. No camera rerender or hardware.

Earlier work on [weak returns](../cl1780_flight_floor/README.md) perturbed the previous motor and [CL1798](../cl1798_cycle_reserve/README.md) studied steady centered cycles. Instead, seek a transient movement that anticipates the weakest of three rises. Join independently timed lifting requests with half-cosine interpolation. Each joint can move either way between lifts. Start at activation or preserve rehearsal until the first optical low. Reward computed by a teacher using simulated contacts. The individual solutions are mechanical examples only.

| Hindsight search | Nominal triples | Robust 45 / 50 mm | Robust 45 after copying to next offer |
|---|---:|---:|---:|
| Constant, activation | 1 / 24 | 0 / 0 | 0 / 20 |
| Constant, first low | 0 / 24 | 0 / 0 | 0 / 20 |
| Damping, activation | 22 / 24 | 22 / 22 | 12 / 20 |
| Damping, first low | 24 / 24 | 21 / 19 | 10 / 20 |

Copy the chosen parameters from the preceding offer within each six-drop setup and law. After the first low on damping, 20 of 20 copies earned two and 12 earned three nominal powers. Using instead the same drop's teacher from the constant law yielded 11 nominal and seven robust triples on the 24 damped drops. The other direction yielded none. On constant 190206 the third rise was 45.47 mm, and only two of 13 timing offsets earned all three. Failure to find robust triples there gives no impossibility proof.

Suppressing positive rate requests after the first lifting peak erased every selected robust triple. Of all robust finalists with the same ablation, nine of 986 at activation and one of 934 at first low still reached three robustly. Recovering travel between lifts helped, with a cost. Of the 22 and 21 robust cases, only six and two respectively offered a triple without extra rapid turns on either channel vs CL1902. None also preserved measured jerk per speed within 5% speed.

## What a single learned response could do

[Shared correction plan](SHARED.md) · [Practice](shared.json.gz) · [Selection](CHOICE.md) · [Correction scores](transfer.json.gz) · [Distillation plan](DISTILL.md) · [Rate function](../../scripts/continual/third_cycle_distill.py) · [Practice](../../scripts/continual/third_cycle_practice.py) · [Learned weights](distill.json.gz) · [Evaluation](distilled_scores.json.gz)

Keep the original CL1908 split. First four releases per setup and law for practice, last two for comparison. These are familiar development histories, previously inspected in the diagnostic above. Starting from zero, an additive correction at the first optical low scored 53 vs 50 in practice, 26 vs 28 later. Waiting for the second low tied rehearsal at 50 and 28. Neither yielded triples. [Choice](choice.json) records the additive comparison only.

Then fit direct rates to the timing-robust damping teachers from the 32 practice drops. Try pooled and individual regressions or a zero start, choose by mixed practice, then refine with 30 generations of physical trials. Use **picks.mixed** in [distill.json.gz](distill.json.gz). The first optically observed low switches the rate field. Only the initial forecast, elapsed time and ongoing body response estimate enter the replacement. No material label, contact time, teacher or planner at play. The frozen control disables updates to the active body observer after Ready.

| Split and readout | Powers 45 / 50 mm | Timing floors | Reach 1 / 2 / 3 | Rapid measured / issued | Measured °/s | Jerk per speed |
|---|---:|---:|---:|---:|---:|---:|
| Practice rehearsal | 50 / 45 | 46 / 44 | 32 / 18 / 0 | 7 / 15 | 18.50 | 456 |
| Practice mixed | 59 / 53 | 54 / 45 | 32 / 17 / 10 | 35 / 51 | 19.11 | 525 |
| Later rehearsal | 28 / 25 | 27 / 23 | 16 / 12 / 0 | 3 / 2 | 19.15 | 431 |
| Later regression | 31 / 25 | 28 / 24 | 16 / 11 / 4 | 39 / 42 | 19.22 | 512 |
| Later mixed | 30 / 26 | 27 / 22 | 16 / 9 / 5 | 19 / 22 | 19.48 | 507 |
| Later mixed frozen | 30 / 27 | 28 / 22 | 16 / 9 / 5 | 20 / 18 | 19.53 | 509 |

No fourth power. On the first drop of each history mixed gave 14 vs 12. On the first of the two later drops it gave 15 vs 14. Later mixed earned one new pair, lost four, added five triples, and tied after omitting the best setup. Three triples also cleared 50 mm on all shifts. Issued speed 25.54 → 27.15 °/s, issued jerk per speed 515 → 578. Mean travel over 500 ms after expiry .051 → .172°, peak .497 → .469°. Motion uses all five joints on the same 30 Hz intervals. The alternative ranking using only damping practice also selected a 30-power response on later offers. Neither improvement requires active observer learning.

## Where knowing the material could help

On later offers, damping improved 15 → 20 while constant fell 13 → 10. Using rehearsal on constant and mixed on damping would yield 33. That is a diagnostic use of labels. With hindsight, choosing one motor per paired release achieved 32, allowing a separate choice per law achieved 34. Require no per-drop losses at both heights and all offsets and these numbers become 30 and 34. Add no extra rapid turns and both become 28. The four later and practice pairs with strictly opposed nominal choices were 190205, 190219, 190220 and 190223. Test recognition and movement quality together on independent, responsive drops.

## Can the movement be made smoother?

[Repair plan](REPAIR.md) · [Trials](repair.json.gz) · [Braking follow-up](BRAKE.md) · [Trials](braking.json.gz)

Reoptimize only the 14 robust mixed triples. Allow independent smooth corrections after the first optical low for each example. Keep the original as an option. Test earlier braking separately on the resulting finalists. The cumulative count preserving a robust triple and all prior grades, then limiting rapid turns on both channels, then matching measured speed within 5% without worse jerk per speed, then preserving tail travel was **14 → 6 → 1 → 0** vs rehearsal. Against CL1902 it was 14 → 8 → 0 → 0. The additional braking screen, 5,038 combinations including controls, did not change those counts.

On 190220, among repairs meeting the measured jerk and speed check, the shortest tail was .656° vs .082° for rehearsal. Measured speed 21.70 → 22.67 °/s, jerk per speed 464 → 461 and zero rapid turns. Issued speed 26.06 → 28.33 °/s, issued jerk per speed 536 → 602. Further work should include settling in practice and protect the earlier pairs before treating a triple as progress in smooth continuous movement.

## Reproduction

[Tests](../../tests/test_third_cycle.py) · [Chart code](../../scripts/continual/third_cycle_plot.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts from the repository root. Keep all six plans in a separate copy without generated CL1911 outputs. Recorded experiments and chart used 232.89 CPU s.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
for part in search review shared pick shared_score practice compare repair brake plot
do
    .venv/bin/python -m "scripts.continual.third_cycle_$part" || exit 1
done
.venv/bin/python -m pytest -q tests/test_third_cycle.py
```
