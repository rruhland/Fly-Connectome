# CL163 · The high sweep helped one panel and lost ground on the other

[Watch a verified 13-return rally](rally-4960.mp4) · [Plan](PROTOCOL.md) · [Deck](../../scripts/continual/pan_deck.py) · [Live player](../../scripts/continual/pan_games.py) · [Audit](../../scripts/continual/pan_games_score.py) · [A](panel-0/results.json) · [B](panel-1/results.json)

Both players use two fixed external cameras, the 92 mm grip on the stand and the unchanged opening stroke. The reference uses the CL151 high arc after public credit. The new player uses the CL160 optical gap predictor to add the CL161 sweep. The learned predictor was frozen after observing 103 earlier stock strokes. The wrist capture at launch is passive. Both players drove their joints directly against the native TT2260 opponent. All 64 complete starts were independently reissued, including camera-based command checks. Every streak ended in an arm failure. No preparation preceded a delivered opponent shot.

| Fresh panel | Total | Median | Immediate losses | Longest | Opponent replies |
|---|---:|---:|---:|---:|---:|
| A reference | 28 | 2 | 1/16 | 4 | 28/28 |
| A sweep | 40 | 2 | 1/16 | 13 | 40/40 |
| B reference | 29 | 1 | 3/16 | 11 | 29/29 |
| B sweep | 25 | 1 | 3/16 | 7 | 25/25 |

**Stop before promotion.** Eleven starts had a different command. Across those eleven first differences, one old fault became a legal return, two legal returns stayed legal and eight faults stayed faults. On 15341 a direct save added three total. On 4960 both players scored return four. The changed shot led to a different rally and nine extra returns. On 12087 the new policy prepared for a sweep, then used the stock strike. Both scored their seventh return but the new player lost the next ball, four shorter overall. Every other pair tied on total. The 13-return video is an illustrative success. Across all 32 starts, the median stayed at one and immediate losses at four. The sweep strike itself earned 2/10. Additional shots later in a rally do not measure a causal gain on the original incoming shot.

The sweep player saw 65 earned deliveries with no alternate proposals or missing preview certificates. Lateral bounces spanned −.329 to +.372 m, depth .310–1.254 m, departure speed 3.99–8.06 m/s and horizontal angle −17.33° to +20.33°. Median successive changes in lateral bounce, speed and spin vector were .215 m, .85 m/s and 22.72 rad/s on A, and .215 m, .65 m/s and 20.78 rad/s on B. Fifteen had no receive-line measurement. Reference B had one later proposal and one missing proof on 12087. The summary's family fallback count separately tracks nonregular deliveries without the family proof. Preview certificates describe an earlier fixture, with [known limits](../cl103_reach_audit/README.md). These samples cannot establish 99% long-run opponent reliability or full reach on this stand.

The stored role names stock and prepared mean the credited arc reference and the sweep player respectively. The per-panel launches include continuation cards. One initial unusable feed in A per policy added zero. Games and native command reissues used 634.85 worker CPU seconds. The [film](../../scripts/continual/pan_film.py) replays all 1,447 controls of launch 4960 with both spectator views, the ball trail and labels added offline. [Checks](film.json) include event and placement hashes. [CL164](../cl164_shadow_errors/README.md) separately measures further updates.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Decks already allocated. The player skips completed cases.
for panel in 0 1; do
    .venv/bin/python -m scripts.continual.pan_games "$panel"
    .venv/bin/python -m scripts.continual.pan_games_score "$panel"
done
.venv/bin/python -m pytest -q tests/test_pan_games.py
# Optional spectator reissue
# .venv/bin/python -m scripts.continual.pan_film
```
