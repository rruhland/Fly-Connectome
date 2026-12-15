# CL190 · Five high arrivals playable, two across nine heights

[Protocol](PROTOCOL.md) · [Native experiment](../../scripts/continual/native_roll.py) · [Audit](../../scripts/continual/native_roll_score.py) · [Counts](results.json)

Starting at ordinary recovery, the [inverse wrist teacher](../cl189_free_roll/README.md) produced **legal movements for five of seven** previously difficult high shots. The [earlier teacher](../cl186_ranked_faces/README.md) found none on these seven. Full-blade contact and the roll solution changed together. For each of the five cases with a candidate, each selector chose 12 actions. Cases 7 and 55 remain in the denominator with no available movement.

| Selector | Contacts / 60 | Forward exits | Legal cases / 7 | Legal at all 9 heights | In first 4 | First |
|---|---:|---:|---:|---:|---:|---:|
| Static | 47 | 39 | 5 | 1 | 0 | 0 |
| Capped joint speed | 45 | 38 | 4 | 2 | 2 | 1 |
| Learned arrival | 44 | 33 | 3 | 1 | 1 | 0 |

13 and 15 had legal movements across the nine starting ball height offsets from −1 to +1 mm. 26, 29 and 53 had nominal successes only. Control 17 had one legal movement out of 36 and none stable. The ranks share candidate actions, so totals across ranks can count the same movement more than once. The static rank selected 25 of 60 beyond the 65 mm radius, capped 45 and learned 48. Achieving predicted joint angles did not guarantee a good shot. Use the simple selector for the next motor transfer test.

These were 420 native branches including original controls and conditional height checks. Every original approach matched exactly. The teacher had future ball trajectories and many attempts. **No gain in autonomous rally performance has been established.** Test whether the public cue can retrieve and retime a successful movement for a different launch. Reproduce with `python -m scripts.continual.native_roll 1` followed by `python -m scripts.continual.native_roll_score` (worker CPU 34.28 s excluding imports).
