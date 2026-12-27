# CL1824 · Two extra third lifts on one arm and material pairing

**Keep the existing player.** The full [timing rule](../cl1823_time_sense/README.md) gained two powers on 20 simulated releases. Both came on the .80 material with the delayed shoulder on the two offers using that combination. It lowered the timing floor at the higher threshold. The primary version with additional tracking terms removed preserved every nominal score. Neither achieved a broad improvement.

Each player saw its own rendered images, preparation, measured encoders and independent stop. Twelve releases used new ringing bodies and eight used the two [shoulder response assumptions](../cl1821_early_load/README.md). Compare against CL1774 under the same within-drop body updates. No prior trial from this test roster enters another. All players rely on bounce practice.

| Timing rule | Powers at 45 / 50 mm | Rises | Floors at 45 / 50 | Reached 1 / 2 / 3 | Rapid measured / issued | Measured jerk per speed |
|---|---|---:|---|---|---|---:|
| None | 25 / 25 | 26 | 23 / 23 | 18 / 6 / 1 | 12 / 15 | 506 |
| Erased | 25 / 25 | 26 | 24 / 24 | 18 / 6 / 1 | 12 / 13 | 493 |
| Full | 27 / 27 | 27 | 23 / 22 | 18 / 6 / 3 | 11 / 12 | 491 |
| Restricted | 26 / 26 | 26 | 24 / 24 | 18 / 6 / 2 | 15 / 16 | 490 |

Every candidate changed every command trace vs no retiming. Every median was one. No fourth lift. All four held controls stayed still under erased. All earned 11 powers on the ten weaker offers. On 182416 only full reached a third powered encounter, with 97 mm/s upward speed and 101 mm rise, retaining all three under timing shifts. On 182420 the third encounter reached 76 mm with the unchanged player but only 19 mm/s upward speed. Full reached 78 mm/s and restricted 53. Both lost the third under timing shifts. On 182404 full kept all three nominally but its minimum went from three to one. On 182405 the higher minimum fell from one to zero.

[Active motor](../../scripts/continual/time_play.cjs) · [Independent checks](../../scripts/continual/time_play_score.py). Reconstruct all issued joint commands, pitch response and contacts. Verify each online update from issued rates, sensed increments and the earlier estimator, including tracking and prediction errors. Check shared observations through the first differing write. Apply [CL1822 scoring](../cl1822_load_play/README.md) under each action sequence. Motion totals cover each player's own active window. These paired results offer a specific test of the timing of the next upward movement. They do not establish a benefit from experience across drops. CPU 634.55 s.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/time_play.py) · [Tests](../../tests/test_time_play.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.time_play 0 24 1
for g in 0 1 2 3 4 5
do
  .venv/bin/python -m scripts.continual.time_play_score "$g"
done
.venv/bin/python -m scripts.continual.time_play_score results
.venv/bin/python -m pytest -q tests/test_time_play.py
```
