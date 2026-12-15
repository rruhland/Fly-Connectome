# CL239 · The strongest geometric proposals are often too late

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/workspace_motor.py) · [Scoring](../../scripts/continual/workspace_motor_score.py) · [Results](results.json)

Use the current mount on all 62 CL227 cuts. Make a bounded preparatory movement and drive toward each [CL238](../cl238_mount_access/README.md) pose. The teacher **has the future flight**. The original four proposals used public forecasts. Counts across proposals reflect hindsight possibilities only. Repeated commands within a cut run once. All original approaches, nominal and stable labels reproduced.

| Proposals | Tried | Contacts | Legal actions | First legal | Inputs with any legal | With any stable | New stable launches missing any original win |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original four | 248 | 184 | 116 | 34 | 44 | 39 | — |
| Restricted eight | 374 | 347 | 300 | 39 | 44 | 36 | 7 |
| Wider eight | 480 | 243 | 170 | 16 | 37 | 33 | 8 |

Empty slots count as failures. Stable means the same command sequence succeeded at original height and both ±1 mm. The restricted set added ten legal inputs and lost ten. Wider added nine and lost sixteen. Preserving the originals and taking the union across all three sets gave 55 legal and 50 stable inputs. The wider set passed the narrow new-launch test by one. Neither set should replace the player. All 14 low falling inputs together gave nine restricted and three wider nominal possibilities.

At the target encounter, median center displacement from intent measured with interpolated encoders was 24 mm for restricted poses and 124 mm for wider poses. Face errors were .074 and .451 radians. One wider reading missing. Among wider proposals with maximum absolute initial-to-target joint displacement divided by time below 3 rad/s, 159 of 172 were legal. Just 11 of the remaining 308 won. This exploratory split motivated [CL240](../cl240_optical_practice/PROTOCOL.md). It can reflect pose and arrival differences too. Scheduled measurements may coincide with or follow collision.

Run python -m scripts.continual.workspace_motor for missing shards and python -m scripts.continual.workspace_motor_score under the CL161 environment. 1,845 branches, about 67 worker CPU seconds.
