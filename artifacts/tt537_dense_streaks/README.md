# TT537 · Fresh complete-streak replication of genuinely fresh stereo

TT536 improved incoming odd-clock measurements on exact older trajectories and then made one real same-ball opening rescue in a bounded eight-point pilot. TT537 tests that **same frozen direct policy and full interleaving** on 24 completely new, previously assigned starting recordings. Both reference and test roles play every normal point to real native termination. A legitimate opponent miss carries the count into the next ordinary serve. Points are not substituted for streaks, difficulty is not resampled after a failure, and the unchanged TT478 opponent stays physically reactive.

Three modes share the same direct TT503 motor field, learned optical checkpoint, fixed body, 60 Hz control and native scoring.

- **Stock** captures actual original even RGB at 30 Hz. No extra exposure.
- **Dense** is unchanged TT536. Its separate odd tracker sees genuinely new odd-camera frames, also at its original 30 Hz timing. Even state never reads this separate estimate.
- **Shutter** uses the same odd tracker but only renders an odd image when the previous even stock packet sees an inward ball between y = +.90 m and −1.69 m, with a brief five-control hold over missing observations. It stops immediately on publicly visible outward or deep progression. This permits prior actual odd samples to accumulate well before a bounce without rendering throughout the whole point. The actor and shutter receive no referee signal, native evaluator state or future image.

Every mode follows its own real complete streak. The even estimate law remains unchanged across modes. The raw even images and public optical packets are tested for exact equality up to the first different issued command on each common trajectory. After real motion changes the ball or bodies, the even stream sees that different real world, not a replay of old pixels.

## Admission of the optional shutter

The shutter and admission rule were pinned before any new role played. On the same eight old TT536 signed trajectories it retained all 163 accepted near-inbound odd substitutions. The focus was the actual current approach and especially the first 25 ms after a real near bounce. Native motion truth is used only for the evaluator.

| Original signed trajectory diagnostics | Always-on odd images | Camera-only shutter |
| --- | ---: | ---: |
| Total real odd stereo frames | 928 | 351 |
| Measured sensor CPU | 30.08 s | 20.91 s |
| Near odd mean position error | 1.4441 mm | 1.4445 mm |
| Near odd mean velocity error | .073362 m/s | .073362 m/s |
| Same 12 near odd post-bounce position MAE | 1.222 mm | 1.225 mm |
| Same 12 near odd post-bounce velocity MAE | .2745 m/s | .2745 m/s |

It removes 62.2% of extra frames and 30.5% of sensor CPU with no material loss on that old optical target. All eight signed physical event/placement records and original even packets remained exact. The shutter qualified automatically before the fresh exam. No fresh result was used in a threshold, model change or choice between alternative shutter parameters.

For every new physical control the benchmark records process CPU and elapsed wall separately, both until the current command is ready and until the simulation step has completed. These include real rendering work. The simulated control grid remains 16.67 ms whether or not compute can meet it. Full logical 60 Hz play cannot be presented as a wall-time deployment result when frames miss the deadline.

[Sealed allocation and controller](protocol.json) · [Old optical shutter check](old-optical-shutter.json)

## Reproduce

Use the project Python and `PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1`. The three physical shards are independent and may run in parallel.

```sh
python -m scripts.experimental.tt537_dense_streaks old --core 4
python -m scripts.experimental.tt537_dense_streaks play --part 0 --parts 3 --core 0
python -m scripts.experimental.tt537_dense_streaks play --part 1 --parts 3 --core 3
python -m scripts.experimental.tt537_dense_streaks play --part 2 --parts 3 --core 4
python -m scripts.experimental.tt537_streak_report
python -m pytest -q tests/test_tt536_interleaved_vision.py tests/test_tt537_dense_streaks.py
```

## Results on all new streaks

| 24 ordinary complete streaks per role | Stock | Full dense | Camera-only shutter |
| --- | ---: | ---: | ---: |
| Own legal returns | 109 | 106 | 144 |
| Actual received balls | 133 | 130 | 168 |
| Pooled median | 1 | 3 | 4 |
| Compact median | 1 | 4 | 6 |
| Lateral median | 1.5 | 3 | 3 |
| Zero-return streaks | 4 | 2 | 4 |
| At least five returns | 7 | 11 | 10 |
| At least ten returns | 5 | 3 | 2 |
| Longest streak | 22 | 14 | 37 |
| Better / worse / tied versus stock | — | 13 / 9 / 2 | 12 / 7 / 5 |

Both new modes improved the observed median across both widths without changing the motor weights. Full dense cut immediate losses but did not improve total returns. Shutter's total gain is concentrated: removing its 37-return winner at 2965 (stock was 1) removes the net total gain. It still advances the observed median on both widths. Paired stream-bootstrap uncertainty is wide. The 95% range for the pooled median difference is [0, 4] for dense and [−.5, 5.5] for shutter. Neither is remotely the requested typical 30 or sustained 100. There were no absent feeds. The original opponent physically answered all 359 legal shots, so the normal win-carry rule was active, but no one needed to use it in this exam.

All 24 original played openings were physically identical and had the same signed arm commands through the far strike. The complete even-camera packet sequence remained identical through the first different actuation on 608 dense and 713 shutter clocks. Dense saves three old opening faults on real answered returns (7525, 11989, 6725) and spoils one formerly paid opening (4661). Shutter saves two (7525, 6725) and spoils two (4661, 13989). Exactly same-ball physical evidence exists both ways. In 7525, the stock arm's touched fault becomes a legal and powered opening under both photo modes, and the completed streak changes 0→3→8. The largest new shutter streak 2965 goes 1→7→37 across the three modes, but the later balls need not be comparable after the opening is redirected.

The separate action-only verifier reproduces every physical event, movement, and official placement on seven reissued whole streak traces, including both 7525 gains and the adverse 4661/13989 openings. It runs no near actor or optical camera. All 22,262 physical clearance samples were clear. Contact counts are 132/133, 129/130 and 168/168 actual received balls, respectively, on the different induced trajectories. New legal exact openings are redirection gains, not previously untouched balls becoming touched.

## Measured budget

The timing is host software compute on the recorded CPU configuration, including actual incurred rendering/readout and physical simulation. Native simulated time is an independent clock. The ordinary loop also has deadline misses, particularly on the original exposure ticks.

| Clock measure | Stock | Full dense | Camera-only shutter |
| --- | ---: | ---: | ---: |
| Actual control updates | 13,377 | 12,951 | 16,473 |
| Extra odd stereo frames delivered | 0 | 6,469 | 3,207 |
| Mean process CPU per complete control | 13.97 ms | 22.96 ms | 17.68 ms |
| Mean wall time per complete control | 14.20 ms | 23.13 ms | 17.89 ms |
| Full control CPU above 16.67 ms | 48.67% | 96.65% | 67.61% |
| Full control wall above 16.67 ms | 48.76% | 96.67% | 67.65% |
| Mean CPU until near command issued | 9.35 ms | 18.22 ms | 12.96 ms |
| Command-ready CPU above 16.67 ms | 29.12% | 57.07% | 43.67% |
| Actual physical simulated time | 222.79 s | 215.69 s | 274.40 s |

Shutter opens on about 39% of its possible odd exposures. Compared with full dense it cuts about 23% of mean full-control CPU, even with longer actual play, while retaining a higher median on this sample. It does **not** meet a hard 60 Hz elapsed deadline. An image/runtime optimization or genuinely improved lower-cost estimator is a separate task. There is no excuse to infer that better optical geometry implies universally better motor behavior, or to count the slower simulated loop as a qualified wall-time controller.

**Decision.** Real, better-timed imagery warrants treating the shutter as a promising experimental input for further direct motor practice, while preserving stock and recording prior paid actions. It is not a deployment-ready or uniformly stronger arm. Full dense's smaller zero-return count is useful evidence, as is shutter's extra later depth. Keep both adverse exact translations and their costs as regression controls when deciding whether new motor learning is warranted. Do not tune the shutter on this exam.

[Individual signed streak results and deadlines](results.json) · [Independent signed gained/lost openings](signed-opening-transfer.json)

## Same lateral serve at real-time playback speed

On 6725, the original arm touched its first incoming ball and faulted. With selective stereo the same motor policy earned 19 uninterrupted legal returns. The opponent answered all 19. This is the longest lateral example for selective stereo in this cohort. The two courts replay their actual signed commands from the same physical serve. The left image freezes once its point ends. Independent reissue reproduced the original events, placements and counts with zero penetrations in 16,341 clearance samples across both arms’ runs. [Watch the 32-second comparison](lateral-19-native.mp4) · [Signed physics replay](lateral-film.json)

## Physical coverage of the incoming shots

On selective stereo the opponent physically delivered 144 replies after the opening exchanges. Actual bounce positions spanned 68.0 cm sideways and 56.3 cm in depth on the near half. The middle 80% of lateral bounce positions were −17.3 to +18.9 cm. Ball speed at the receive line ranged from 3.34 to 4.89 m/s. Of 33 replies crossing that line more than 15 cm left or right of center, the arm returned 28 legally. These are the replies induced by this arm on these starts. The figure shows the full near half so the narrower reach of this benchmark is visible. [Map of every physical reply](incoming-coverage.png) · [Distributions by role and width](incoming-coverage.json)
