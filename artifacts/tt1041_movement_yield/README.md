# TT1041 · Does cheap practice produce additional winning movements?

**Stop this local selection rule.** Across 360 held translations of 45 historical TT957 arrivals, picking by the translated camera coordinates earned 202 awards versus 199 for a single movement per arrival. The required margin was 20. The method did produce many alternative movements near previous failures.

| TT951 practice on eight other offsets per arrival | Wins out of 360 |
|---|---:|
| Original archived movement | 182 |
| One movement per arrival with highest training win rate | 199 |
| Local weighting of available training awards | 202 |
| Reversing the observed offset | 192 |

All choices need the known historical family. The same original joint preparation and cue timing were held fixed across shifts. No qualification games were run. The [stereo audit](../tt1042_rendered_shifts/README.md) checks the simplified input separately.

## Measured yield

Use one recorded drive and 16 small smooth changes per approach. Test 25 horizontal translations with [TT1040](../tt1040_shared_swing/README.md), then check every unshifted trial and one predicted-winning shift per remaining movement with TT951. The screen agreed on 749/765 unshifted labels. Every selected additional shift earned the award, **168/168**, including eight on unchanged movements. The distinct count below includes only altered movements with different first five signed commands at six decimal places. A win in any shifted condition counts once.

| Original outcome | Approaches | Distinct altered wins on original flight | With nearby training flights |
|---|---:|---:|---:|
| Failures | 17 | 24 | 139 |
| Wins | 28 | 400 | 445 |
| All | 45 | 424 | 584 |

The 1.38-fold increase missed the required 1.5. Among the 17 prior failures, at least one of the 17 movements earned a win on the original flight for five. Allowing different flights expanded this to eleven approaches. This gives a nearby training exercise. It does not repair the original misses.

The screen took 3.67 CPU seconds to propose 19,125 labels. Full central grading cost 5.45 seconds, checking extra wins cost 1.63 seconds and the held shifts cost another 5.90 seconds. Distinct winning alterations per proposal CPU second rose from 77.8 to 159.2. Charging both verification passes reduced this to 54.3. Setup and cached native prefixes are excluded throughout.

[Protocol](protocol.json) · [Summary](summary.json) · [Practice labels](practice.npz) · [Verified awards and command prefixes](audit.npz) · [Source](../../scripts/experimental/tt1041_movement_yield.py)
