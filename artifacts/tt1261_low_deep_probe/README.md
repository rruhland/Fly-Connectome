# TT1261 · Low and deep replies

[TT1260](../../scripts/experimental/tt1260_low_deep.py) produced six
verified low opportunities on the same 12 first earned returns where
[TT1250](../../scripts/experimental/tt1250_mixed_pressure.py) produced none.
Five were on the right and one on the left. The evidence for an improvement
in deep arrivals is weaker. This is a small development probe of partner
deliveries. No learner scores were measured.

| Actual result | TT1250 | TT1260 |
|---|---:|---:|
| Legal deliveries | 12 | 12 |
| Low opportunities, z < 0.95 m | 0 | 6 |
| Deep opportunities, y < −1.60 m | 2 | 3 |
| Held arm contacts | 0 | 2 |
| At least two major changes from the opening | 6 | 7 |
| Opposite sides, both ≥ 12 cm from center | 4 | 4 |
| Missing comparisons at y = −1.10 m | 1 | 1 |
| Median speed along y at that line | 2.71 m/s | 4.10 m/s |
| Median far strike interval | 1.621 s | 1.660 s |
| Ordinary partner fallback | 1 | 0 |

Of eight low calls, six had a matching native preview and all six crossed
a timed blade position at z = 0.881–0.903 m. Their speeds along y ranged
from 2.72 to 4.60 m/s. One unmatched low call reached a deep position
instead. All four deep calls had a deep preview. Only two reached a deep
position, on opposite sides at x = 0.188 and −0.214 m. Launches 10816
and 7805 touched the held paddle earlier at y = −1.547 and −1.541 m.
Both stay out of the deep count and the requested-depth error estimates.
TT1250 received no explicit TT1260 calls.

## Measurement

The [paired replay](../../scripts/experimental/tt1261_low_deep_probe.py)
checks the opening and issued arm commands against the first 12 eligible
TT1181 prefixes through the legal return. It then holds the arm reference.
Both conditions use the [TT1220 clamp guard](../tt1221_clamp_audit/README.md)
and unchanged native contacts and scoring. The recorded post-bounce flight
stops at first impact or point end. The sector count follows TT1015 and
TT1235, checking all TT273 crossings and actual contacts. With neither,
it checks TT256 then TT261. TT1181's separate first support field checks
the core first. A timed crossing establishes that the arm previously
attained that position within the timing limits. Recovery from the
current swing remains untested. TT1185 changes are measured at y = −1.10 m
and by bounce depth, separately from the sector counts.

## Use

TT1260 samples around previously attained low positions on both wings
and varies the width, height and pace of deep shots. It uses TT1180's
lateral response, TT1225's paddle search and TT1220's clamp forecast.
Enter `tt1260_low_deep.enabled(arena)` in the usual TT994 game context.
For a mixed partner, route both `draw` and `choose` by the same card and
leg decision. Pass `request='low'` or `request='deep'` to `draw`, or omit
the argument for the reactive mix. TT1250 can also draw low targets, so
target height alone cannot identify the planner.

Run `python -m scripts.experimental.tt1261_low_deep_probe` from the repository root.

[Summary](summary.json) · [Trajectories and source hashes](pairs.json.gz)
