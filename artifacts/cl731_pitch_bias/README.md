# CL731 · Correcting pitch helped centering but a fixed angle matched

[Protocol](PROTOCOL.md) · [Online estimator and direct motor](../../scripts/continual/pitch_bias.cjs) · [Panel](../../scripts/continual/pitch_bias.py) · [Verification](../../scripts/continual/pitch_bias_score.py) · [Results](results.json)

**Keep a positive two-degree pitch control.** Learned pitch achieved a 13.3% smaller fourth radius than the original 50 ms lead, below the 15% screen. Twelve of twelve fourth contacts remained on the face, up from nine, but only three sequences were active from second through fourth. A fixed two degrees did just as well. All warm arms made the same three active pairs and eleven active seconds. The only new active through-fourth sequence vs lead was 73108.

| Variant | On disk at fourth | Active through fourth | Mean fourth radius, mm | Mean fourth rise, mm | Median third change in shaft speed, mm/s | Near ready |
|---|---:|---:|---:|---:|---:|---:|
| No preview | 9 | 2 | 57.7 | 26.9 | −78 | 9 |
| Simple lead | 9 | 2 | 58.5 | 34.6 | −88 | 7 |
| Preview direction only | 10 | 2 | 55.3 | 38.4 | −60 | 7 |
| Online | 12 | 3 | 50.8 | 57.9 | −30 | 8 |
| Fixed | 12 | 3 | 49.4 | 57.3 | −29 | 8 |
| Reverse | 8 | 1 | 56.9 | 24.8 | −52 | 8 |
| Cold | 12 | 0 | 39.1 | 25.5 | −15 | 10 |

Missing fourth contacts count as 76 mm and zero rise. The cold arm made just one active second. It often held the center through passive hops. Online median reversals were 11.5 vs 12 lead, jerk per speed 633 vs 633 s⁻², speed 14.6 vs 13.4°/s and total movement in late holds 3.64 vs 6.11°. No missed or early triggers. No physical or native result.

The provisional direction uses the last incoming velocity and measured angle, assuming a normal impulse. The posture bias is the mean difference between requested and encoder-derived pitch at past estimated crossings. The first correction was a median 1.6°. Each update adjusts the angle at the estimated crossing, leaving requested velocity unchanged. CL724 timing, CL721 permission, geometry assumptions and CL726 body variation apply. No previous drops supplied.

An initial partial run exposed a variable collision that reset the inherited response coefficient. It was stopped and excluded. After separating the statistics, the same preregistered seeds were rerun and every warm arm reproduced the first two impacts exactly. Treat this as a development panel. About 277.75 Python CPU seconds in the corrected run excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.pitch_bias "$k"
done
python -m scripts.continual.pitch_bias_score
python -m pytest -q tests/test_pitch_bias.py
```
