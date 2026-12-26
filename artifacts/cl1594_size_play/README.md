# CL1594 · The radius correction changed one movement and no score

[Protocol](PROTOCOL.md) · [Active intervention](../../scripts/continual/size_play.py) · [Verification](../../scripts/continual/size_play_score.py) · [Results and pins](results.json.gz) · [Tests](../../tests/test_size_play.py) · [Follow-up](../cl1598_side_reference/README.md)

**The camera correction left every activation, stop and powered score intact.** Across 56 simulated releases and 12 holds, 53 releases activated. All 12 holds stayed inactive. The corrected and raw cameras sent different position or velocity packets on 11 offers. Eight releases had at least one different timing estimate and only one had a different applied command. The first difference was one elbow count, after the only contact. No prior win was lost or new win gained.

[CL1582](../cl1582_chroma_speed/README.md) found opposite size errors near the first low on the simulated and recorded side camera. To measure what this means for control, remove only the [CL713](../cl713_sensor_residual/README.md) radius correction before all camera consumers. Every release guard, camera center, wrist detector, learning rule and rate limit remains active. Re-render the changing scene and run the existing joint controller to expiry. Use [CL1546](../cl1546_desk_span/README.md) instant with both exposure clocks and [CL1570](../cl1570_settle_credit/README.md) base. Even and stamp-locked reuse launches. This is a sensitivity test of a practiced controller. It does not recreate Reactive 8, establish learning benefit or measure physical performance.

## Active results

Powered counts start at the second contact. Each needs upward paddle speed above 50 mm/s and subsequent rise of at least 45 mm. Scores and arrival counts match for both cameras. First two columns after grants give powered totals by attempt index summed over four rooms.

| Panel | Granted / offered | First | Second | Hits / pairs / triples | Median | Ordinary contacts | Changed horizons / actions, releases |
|---|---:|---:|---:|---|---:|---:|---|
| Even | 16 / 16 | 2 | 3 | 9 / 4 / 0 | 0 | 52 | 3 / 0 |
| Stamp-locked | 16 / 16 | 2 | 3 | 9 / 4 / 0 | 0 | 54 | 3 / 1 |
| Mixed | 21 / 24 | 2 | 6 | 23 / 4 / 1 | 1 | 81 | 2 / 0 |

On common physical prefixes, checked 3,249 side frames against the independent raw measurements from CL1582. Radius changed on 2,585. The corrected radius crossed above 1.45 times the initial held median 14 times, vs zero raw. Neither arm had a size outside .50–1.85 of that reference. The older observation of a 1.45 rejection in [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) concerned another observer. The modern [vision path](../../scripts/continual/flexible_desk.py) uses a five-mark stereo reference and checks a wider bound. Equal numbers of usable packets were delivered, 732, 746 and 1,116 per panel including holds. Input values still differed because which marks entered the reference mattered.

## One consequential reference difference

On stamp-locked 154621 the side detector saw a ball before the wrist had a usable mark. Its first five side marks ended one read before the five paired marks used for packet projection. The simulator starts applying the fitted size correction after those first five side marks. A later corrected radius entered the stereo median. The calibrated and raw projection scales were 23.4212 and 23.4387 px per held radius, differing by .075%. The prior optical estimates inherited from the previous release also differed, by about .000006.

Both activated at 133.33 ms on the simulation clock. The first impact was identical at 210 ms. On the fourth active decision at 233.33 ms the forecast horizon changed from 5.178206 to 5.173520 reads, about .16 ms. The elbow target moved from .9668° to .8789°. Eleven active decisions diverged, maximum two counts. Including held targets after expiry gave 52 different target vectors in 5,100 total reads. No second contact occurred. On the subsequent 154622, prior motion changed preparation and contact details while the issued active targets and all four contact times matched. The [next experiment](../cl1598_side_reference/README.md) isolates how to make the packet projection less sensitive to this starting history.

On matched active windows the measured rapid turns were 8, 9 and 14 for both arms. Stamp-locked issued turns within three reads went from 19 to 18 and the measured speed from 18.30 to 18.31°/s, with jerk per speed 504.19 to 504.01 s⁻². Even and mixed movements matched. No out-of-envelope step or post-expiry powered score. There is no justification here for loosening a size check or omitting sensor validation.

## Reproduction

The generated files are lossless deltas from the archived calibrated trajectories. Rebuild and hash the full modified records, verify early raw radii against the independent second detector, and reissue pitch decisions against their actual public histories. The camera and motor use their ordinary active path throughout. The result keys `zero` and `other` refer to calibrated and raw. To regenerate use a disposable checkout without this directory's generated JSON files. Run `scripts.continual.size_play` and then the score command with `--record`. CPU timing affects file hashes. Generation took 274.34 CPU seconds and the first full actor check 22.19 including child processes, excluding inspections and test development.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.size_play_score
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_size_play.py
```

Exact recomputation used another 22.15 CPU seconds. Four [tests](../../tests/test_size_play.py) passed, including rechecking the first changed joint count from the raw archive. Combined test costs are under [CL1598](../cl1598_side_reference/README.md).
