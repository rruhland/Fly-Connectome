# CL1895 · What does earlier recovery cost the first lift?

**27 December 2026 · Keep the original player.** On 36 varied simulated offers the camera revision earned 11 powered lifts against 13 unchanged. Moving the reversal one read earlier improved smoothness but still lost one opening. On the 80 mm higher releases the camera revision gained two pairs while rapid measured turns rose from 9 to 21. On lively releases the conditional correction made no changes. Applying the same blend on a fixed clock without a rebound check cut powers from 51 to 32.

[Plan](PROTOCOL.md) · [Public correction](../../scripts/continual/shared_reversal.py) · [Mechanical replay](../../scripts/continual/shared_reversal_replay.py) · [Detailed outputs](results.json.gz) · [Summary](summary.json) · [Nine changed outcomes](changes.json) · [Checksums](files.sha256)

![The first active rise fell in all nine changed outcomes. Four additional pairs remained above the required height while five other drops lost their first qualifying lift.](tradeoff.png)

## Test and control

[CL1887](../cl1887_subread_velocity/README.md) found three shared pitch choices that tied after seeing all earlier scores. Their target rates changed sign seven and nine reads after activation. Here the correction starts only after five completed reads. When the public optical estimate revises the first return and the estimated rebound ratio is .53–.72, use the latest optical horizon to blend each pitch rate toward a common rate. The [locked interpolation](PROTOCOL.md) gives up to 75% weight to recovery just before projected contact, then to renewed lift. The three joints continue to receive different commands from their existing direct-rate readouts, actual prior references, position limits and ongoing encoder-response estimates. This is a designed correction informed by earlier bouncing practice.

Compare the unchanged player, the primary camera revision, shifting the same revision one read earlier or later, the same eligibility on a fixed horizon, that fixed horizon with no rebound eligibility condition, and CL1887's index 346 as a maximum-rate diagnostic. The fixed horizon is nine reads minus the active read index. At activation the index is zero. Fixed movements are offline controls. All branches retain ordinary activation, visual age caps, acceleration and braking bounds and the same expiry. No fitting on the comparison panels.

Use the already rendered online sequences from [CL1884](../cl1884_short_flight/README.md), [CL1889](../cl1889_setup_generalization/PROTOCOL.md), [CL1891](../cl1891_release_coverage/PROTOCOL.md) and [CL1882](../cl1882_depth_rescue/README.md). The two higher conditions match the 24 earlier offers by seed. They are related observations. CL1882 includes its existing extra depth correction. Reproduce each original issued and measured pitch sequence and all contacts, then update the motor from each branch's own encoders with the recorded optics, pan, roll and cutoff. New motion can disagree with the unchanged imagery. The 18 panel-specific held-ball histories remained idle. No live changes, new physical evidence or comparison of online learning with frozen memory.

## Powered lifts and pairs

Each cell reports consecutive powered contacts / offers reaching at least two. Begin at the second physical contact. Each needs over 50 mm/s upward blade speed, at least 45 mm rise and contact before expiry. Keep inactive offers at zero.

| Player | CL1884 prior 24 | CL1889 varied 36 | CL1891 +40 mm 24 | CL1891 +80 mm 24 | CL1882 lively 24 |
|---|---:|---:|---:|---:|---:|
| Unchanged | 9 / 1 | 13 / 0 | 12 / 1 | 9 / 3 | 51 / 17 |
| Camera | 8 / 2 | 11 / 0 | 12 / 2 | 11 / 5 | 51 / 17 |
| Earlier | 6 / 0 | 12 / 0 | 11 / 1 | 8 / 3 | 51 / 17 |
| Later | 9 / 2 | 10 / 0 | 12 / 1 | 10 / 4 | 51 / 17 |
| Fixed with rebound check | 10 / 2 | 12 / 0 | 12 / 1 | 9 / 3 | 51 / 17 |
| Fixed without check | 11 / 3 | 12 / 0 | 14 / 3 | 7 / 2 | 32 / 12 |
| Maximum rate 346 | 11 / 3 | 12 / 0 | 15 / 4 | 9 / 4 | 25 / 5 |

No tested movement reached three on the shorter or raised panels. The unchanged and conditional players retained nine through three and three through four on the lively panel, with no eight. The unconditional fixed and maximum-rate controls both lost all fours there. At +40 mm the maximum-rate diagnostic gained three powers while measured rapid turns rose from 13 to 28. Its total at the stricter 50 mm threshold was 11, identical to unchanged.

| Primary vs unchanged | Active | Different writes | Before contact two, writes / motion | Gained / lost | Net without best history | 45 mm floor | 50 mm floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior | 22 | 14 | 13 / 3 | 1 / 2 | −2 | 5 → 6 | 5 → 6 |
| Varied | 35 | 24 | 21 / 5 | 0 / 2 | −2 | 9 → 7 | 6 → 5 |
| +40 mm | 21 | 11 | 11 / 6 | 1 / 1 | −1 | 11 → 12 | 10 → 7 |
| +80 mm | 14 | 9 | 9 / 6 | 2 / 0 | +1 | 8 → 11 | 7 → 7 |
| Lively | 24 | 0 | 0 / 0 | 0 / 0 | 0 | 44 → 44 | 44 → 44 |

Motion means at least half an encoder count of simulated pitch separation at a read before both second contacts. Smaller differences between reads can still change a hit. Floors sum each offer's minimum across 13 timing shifts within ±10 ms. On varied offers omitting the best of six histories left the camera revision one power behind each fixed clock. On +80 mm it stayed ahead by one vs the gated clock and two vs the unconditional one. The two added +80 mm pairs on 188417 and 188422 survived all 13 shifts at 45 mm. Only 188422 retained the gain at 50 mm.

## Movement and interpretation

Compare all five joints at 30 Hz through the same active frames within each offer. Weight speed and jerk per speed by duration. Rapid turns are summed. For travel, hold the final reference for 500 ms after each actual cutoff, extending the mechanical trace when necessary. The [scoring file](../../scripts/continual/shared_reversal_score.py) separately retains complete unextended tails. On lively trials 21 releases expired and 14 had full recorded tails. Those 14 give 1.225° unchanged, matching CL1882. The remaining three stayed active through recording.

| Unchanged → camera | Rapid measured | Rapid issued | Measured °/s | Jerk per speed | Mean tail ° |
|---|---:|---:|---:|---:|---:|
| Prior | 7 → 13 | 6 → 24 | 19.81 → 19.87 | 439 → 478 | .219 → .240 |
| Varied | 8 → 9 | 10 → 33 | 20.48 → 20.42 | 431 → 462 | .132 → .176 |
| +40 mm | 13 → 28 | 13 → 44 | 19.95 → 19.96 | 439 → 474 | .498 → .515 |
| +80 mm | 9 → 21 | 12 → 30 | 20.00 → 20.29 | 415 → 439 | .686 → .784 |
| Lively | 20 → 20 | 24 → 24 | 18.80 → 18.80 | 530 → 530 | 1.143 → 1.143 |

On the varied panel, moving one read earlier lowered measured rapid turns to six, jerk per speed to 417 and tail to .101° at 21.38°/s. It still lost an opening. The primary correction failed score, timing, retention and movement requirements. Stop before rendering new feedback.

**Post hoc observation.** Across the nine score changes the first powered opportunity had less blade speed and lower rise after the revision. All four gains had at least 69 mm rise on the unchanged path. All five losses had at most 50.2 mm. Offer 188422 lost its opening at the earlier height and gained a pair at +80 mm. These heights were measured after the decision and on a counterfactual branch. They cannot select a movement at play time. A distinct test would ask whether early public optical and joint history can predict sufficient remaining height on unseen releases before a change can move the arm. Avoid interpreting +80 mm as a physical recommendation. Only 14 of those 24 offers activated.

## Reproduction

Use the CL1885 environment and earlier saved studies. Existing numerical archives are verified in place. The figure script regenerates the plot. Six tests passed. The single-CPU replay including input verification took 80.89 CPU seconds. Summary, plot and tests took 5.18 more, total 86.07 excluding development and inspection.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
sha256sum --quiet -c artifacts/cl1895_shared_reversal/files.sha256
taskset -c 1 .venv/bin/python -B -m scripts.continual.shared_reversal_replay
taskset -c 1 .venv/bin/python -B -m scripts.continual.shared_reversal_score
taskset -c 1 .venv/bin/python -B -m scripts.continual.shared_reversal_plot
taskset -c 1 .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_shared_reversal.py
```
