# CL1576 · Learning which observation to trust protected the old wins

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/packet_duel.py) · [Native evaluation](../../scripts/continual/packet_duel_native.py) · [Decisions and scoring](../../scripts/continual/packet_duel_score.py) · [Trials](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_packet_duel.py)

**Updating changed 48 of 351 ordinary follow-up strokes. It kept every nominal win and gained none.** Replacing the initial forecast unconditionally added just two legal returns at a cost of 67 prior wins. Even choosing perfectly between those two responses on the recorded histories could have saved only two of the 62 original nominal faults. The registered requirement for a net nominal gain failed. No complete games used this check.

Keep the existing rolling revision on short histories and the ordinary opening stroke. After four reads on a longer follow-up, choose between the scheduled integrated CL908 response and retrieving the same motor with the raw later packet. Preserve the four issued rates and spread missed early travel over the next four. Learn which of the two observations will be closer to a later measured x, height and time. The score uses the signed difference of standardized absolute errors and a ridge regression on disagreements, intermediate observations and history length. No simulator state, action search, teacher or reward in the readout. The inherited camera forecast and stored movements retain task-specific assistance.

Practice used 189 eligible earlier CL486, CL488 and CL523 observations. Restart from that practice at the beginning of each panel and update from each later optical label including on a fault. The median control chooses the forecast closer to the median of the intervening forecasts. Reset restores practice before every start. Rotated shifts available target differences by half their history. All 351 ordinary decisions had valid labels.

| Rule | Changed | Nominal | Saved / lost | Stable | Stable gains / losses | Optical error |
|---|---:|---:|---:|---:|---:|---:|
| Keep initial | 0 | 289 | — | 264 | — | .500 |
| Always replace | 351 | 224 | 2 / 67 | 191 | 5 / 78 | .812 |
| Intervening median | 336 | 224 | 2 / 67 | 191 | 5 / 78 | .814 |
| Freeze practice | 42 | 288 | 0 / 1 | 263 | 1 / 2 | .467 |
| Practice and update | 48 | 289 | 0 / 0 | 265 | 2 / 1 | .462 |
| Reset to practice | 43 | 288 | 0 / 1 | 263 | 1 / 2 | .464 |
| Update from empty | 44 | 289 | 0 / 0 | 266 | 2 / 0 | .469 |
| Rotate labels | 0 | 289 | 0 / 0 | 264 | 0 / 0 | .500 |

Stable requires awards at nominal and both ±1 mm perturbations. The comparison uses the same incoming histories. Optical error averages absolute deviations in x, height and time scaled by 30 mm, 30 mm and 10 ms. The three panels had 141, 101 and 109 ordinary approaches respectively. At nominal the ongoing learner tied the original on all three, with 121, 80 and 88 legal. It changed the first response of interest in 33 launches where 32 remained legal. Its eight disagreements with frozen practice included preserving a nominal CL1102 win on 12843. On CL914 it added robustness on 10309 and 6110 but gave up a stable win on 4259. Starting empty also retained that win.

Measured common-prefix velocity variation rose from 23.34 to 23.38 and command variation from 2.80 to 2.81. The added comparison and retrieval alone took median 1.10 ms, p99 6.60 ms and maximum 30.63 ms in the diagnostic loop. One call exceeded 16.67 ms. This times the full replacement path using the same solve shape but an empty coefficient history. It excludes camera processing, writing and actuation. No real-time claim.

## Reproduce

Every native cut reproduced the archived nominal award and contact, and the commands through recovery. The first pilot found unequal closest-approach measurements on a late trajectory because the controller stopped observing at read 46 while the independent tape engine observed through 72. Both now run to 72 with the ordinary zero commands after 46. All 2,106 branches passed exact native cross-checks. The original simulated games could change after the first new command. These local awards do not predict complete-game totals. [CL1580](../cl1580_aligned_pair/README.md) tests movement encoding without substituting optics.

Use the committed trials or regenerate in a disposable checkout without generated outputs. Recorded CPU was 90.28 seconds for native comparisons, 2.89 for scoring. Total including imports, first diagnostic run and tests about 137 CPU seconds.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 2 .venv/bin/python -m scripts.continual.packet_duel_native
taskset -c 2 .venv/bin/python -m scripts.continual.packet_duel_score
taskset -c 2 .venv/bin/python -m pytest -q tests/test_packet_duel.py
```
