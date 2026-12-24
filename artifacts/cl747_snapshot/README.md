# CL747 · A matched frozen state preserves the behavioral gains

[Protocol](PROTOCOL.md) · [Prediction comparator](../../scripts/continual/face_snapshot.cjs) · [Rollouts and audit](../../scripts/continual/face_snapshot.py) · [Results](results.json)

**No credit for additional visual updates after offer two.** The [CL745](../cl745_tool_control/README.md) freeze control pooled experience before freezing. Online discounted previous data. Here each history starts with the same two actual online offers. Freeze the exact serialized visual statistics at the point they would enter offer three. Subsequent arms receive their own images and keep learning joint and flight response within each drop. Verify that the initial coefficient on the third offer equals the online coefficient and remains constant for each of the next four offers.

| Original 24 offers through read 45 | Seconds | Pairs | Active through fourth | Total active | Median reversals |
|---|---:|---:|---:|---:|---:|
| Online | 19 | 15 | 12 | 49 | 20 |
| Matched frozen | 20 | 15 | 13 | 52 | 19 |
| Pooled frozen | 20 | 15 | 11 | 49 | 19 |

On the sixteen later offers, online gained one pair and displaced one vs the matched copy. It gained one active run through fourth and displaced two. The difference reversed direction relative to freezing the pooled model. The original decision against promotion holds. [CL746](../cl746_long_offer/README.md) extends only the original five arms.

The same correction on [CL743](../cl743_face_response/README.md) kept the prediction screen positive. Mean early error was 9.70 mm/s frozen vs 10.86 online, while whole-offer error was 43.33 frozen vs 27.16 online and local second and third error was 58.85 vs 43.11. A predictor that improves across a movement can still fail to help the critical opening actions. These are replayed prediction histories and repeated simulated drops. No new releases or hardware claims.

Run after CL743 and CL745. About 56.79 Python CPU seconds for new frames excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.face_snapshot "$k"
done
python -m scripts.continual.face_snapshot
python -m pytest -q tests/test_face_snapshot.py
```
