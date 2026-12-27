# CL1731 · Paired practice taught the arm to keep every ordinary strike

**Keep the original player.** On 42 earlier approaches, changing the strike gained one return, displaced eight and tied 33 times. A learner using both outcomes of those trials preferred the ordinary ending on every later warning. Adding the paired outcomes from each completed launch did not change that preference. A control predicting only the alternative's own success rescued two untouched balls and lost one stable return. Rotating the paired labels earned more stable returns than either learner.

[Protocol](PROTOCOL.md) · [Native practice](../../scripts/continual/paired_endings_native.py) · [Practice evidence](practice.json.gz) · [Choice](../../scripts/continual/paired_endings.py) · [Scoring](../../scripts/continual/paired_endings_score.py) · [Results](results.json.gz) · [Tests](../../tests/test_paired_endings.py) · [Hashes](files.sha256)

## Paired experience

[CL1727](../cl1727_strike_choice/README.md) learned from the outcome of the chosen strike. It tried the alternative only on nine common failures. Here an offline teacher can replay both endings from the same native state. Include every ordinary gap above 55 mm, even if the ordinary strike was successful.

- **Practice.** Start with 159 CL909 follow-ups from the 24 archived [CL917](../cl917_stroke_attribution/README.md) launches. Their saved native states begin at the ordinary cue, with the arm waiting. All 42 warnings received the CL908 movement and the first-ranked CL1687 refit using the CL909 speed budget. All original commands through recovery or the end of the tape matched. Contact and native legal returns agreed with the original. Of 84 nominal trials, both endings won on 12 pairs, both failed on 21, only ordinary won on eight and only the refit won on one.
- **Transfer.** Use all 228 [CL1696](../cl1696_early_refit/README.md) follow-ups from two disjoint panels of 24 launches each. Each had been inspected in earlier studies. The primary early preparation updates from the public cue after each approach. The fixed preparation uses the original CL909 approach memory. Waiting matches the practice preparation. Preserve the first movement and vary only the ending at the ordinary cue. The fitted ending uses an expensive offline solver.
- **Decision.** Compare the two predicted transverse gaps, one for each ending, to earlier pairs. A Gaussian weight uses a 15 mm scale per coordinate. Estimate the weighted mean of refit award minus ordinary award, with one extra tie of weight one. Refit only on a positive estimate. Ties affect the magnitude but cannot change the sign. Train on nominal results. The paired learner adds the outcomes of both actions only after a whole launch. Those extra outcomes would require additional training in simulation. They cannot be observed from playing one ball.

## Continually updated preparation

Gains and losses use the same ordinary preparation. Stable means that a single motion earned legal returns at nominal and both ±1 mm starting heights. The original waiting action earned 180 legal and 166 stable. No player can earn credit for a contact alone.

| Award rule | Refits / 71 | Contacts | Legal CL914 / CL1102 | Legal | Stable | Legal gained / lost | Stable gained / lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 0 | 200 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| Refit every warning | 71 | 212 | 89 / 92 | 181 | 168 | 9 / 10 | 7 / 7 |
| CL1727 frozen risk | 27 | 207 | 92 / 92 | 184 | 169 | 3 / 1 | 1 / 0 |
| CL909 pairs frozen | 0 | 200 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| CL909 pairs and earlier launches | 0 | 200 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| Reset to CL909 on panel change | 1 | 200 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| Earlier launches only | 14 | 203 | 91 / 92 | 183 | 167 | 3 / 2 | 1 / 2 |
| Rotate earlier paired labels halfway | 6 | 201 | 92 / 92 | 184 | 170 | 2 / 0 | 2 / 0 |
| Ordinary gap only | 0 | 200 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| Fitted gap only | 0 | 200 | 92 / 90 | 182 | 168 | 0 / 0 | 0 / 0 |
| Refit success above .5 | 12 | 202 | 91 / 92 | 183 | 169 | 2 / 1 | 2 / 1 |

All primary estimates were negative. On 64 of 71 warnings there was a CL909 practice pair within 15 mm Euclidean distance in this two-gap space. Adding earlier launches raised that count to 66. **All nine possible nominal rescues** had a previous pair within this distance. The estimates were −.130 and −.177 for the two stable rescues from complete misses. A nearby gap pair need not have a similar change in award.

The paired learner, ordinary and frozen pairs each earned 40 legal and 37 stable on the 48 first follow-ups. They earned eight legal on 13 approaches from the first five CL914 launches and nine on 14 from the first five CL1102 launches. The pooled legal difference stayed zero after omitting any launch, including when rebuilding later award decisions. Earlier motor preparation histories stayed fixed in this check.

The absolute success control rescued 11580 and 4708, both leg five on CL1102. It displaced 6399 leg four on CL914 at nominal and in the three-height count. The rotated control saved two contacted balls on CL1102, 6541 leg four and 9579 leg two. With frozen early preparation, paired learning and ordinary both earned 183 legal and 168 stable, versus 182 and 166 for absolute success. With waiting, all three earned 180 and 166. The promotion test failed.

## Movement and limits

Average over 71 shared nominal windows through the shortest available matched interval. Variation and rapid reversals sum five controlled joints. A rapid reversal is a second turn within three 60 Hz reads, excluding adjacent increments of magnitude .001 or less. No rapid command reversals occurred. Commands are normalized rates. Measured speeds are in rad/s. Full per-axis turn and variation means are in the results.

| Award rule | Command variation | Command RMS | Measured velocity variation | Rapid measured turns | Measured RMS | Measured jerk / speed, s⁻² |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary, frozen pairs or updated pairs | 3.16 | .212 | 19.55 | .37 | 1.10 | 421 |
| Earlier launches only | 3.22 | .218 | 20.05 | .39 | 1.13 | 420 |
| Rotated | 3.21 | .215 | 19.93 | .42 | 1.12 | 424 |
| Refit success | 3.20 | .217 | 19.97 | .41 | 1.13 | 421 |

The archive fixes subsequent camera packets and later opportunities even after a different outcome. Practice began with a waiting arm and had just one positive difference. It did not directly cover moving preparations. No active rally, independent confirmation, safety or hardware claim.

**Post hoc check on the same 71 warnings.** Of nine nominal gains available with continual preparation, waiting exposed only two gains. Both endings failed on six others and both won on one. For the seven stable gains, waiting exposed zero. Both failed the three-height test on six and both passed on one. A frozen early preparation exposed seven of nine nominal gains and five of seven stable gains. These counts are verified in the final test. For future teaching, prioritize experience under moving preparations. A shared failure under one preparation can hide a useful choice under another.

## Reproduction

One numerical thread. Native generation used 37.74 CPU seconds including setup and serialization, scoring 1.50 and final tests 1.12. Producers create their outputs exclusively. For regeneration use a disposable checkout with these two generated outputs absent. Timings and generated hashes can vary. Run tests and hashes directly on the archived outputs.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
(ulimit -t 68 && .venv/bin/python -m scripts.continual.paired_endings_native)
.venv/bin/python -m scripts.continual.paired_endings_score
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_paired_endings.py
sha256sum -c artifacts/cl1731_paired_endings/files.sha256
```
