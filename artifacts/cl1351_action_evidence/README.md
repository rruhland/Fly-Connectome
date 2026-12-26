# CL1351 · Prefer compatible memories with higher rebounds

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/action_evidence.py) · [Replay](../../scripts/continual/action_evidence_score.py) · [Results](results.json)

Keep [CL1350](../cl1350_hold_success/README.md) intact except for choosing which memory to use. Add each observed rise divided by 45 mm and clipped at one to the wrist log likelihood. Missing estimates add zero. Check identical histories up to the first reassignment in each room. All 12 first releases remained identical across all controls.

| Panel | Distance only | With rise | Earlier correction | Vision | Rooms with a reassignment |
|---|---:|---:|---:|---:|---:|
| Fixed grip | 27 / 2 | 28 / 2 | 23 / 0 | 30 / 2 | 4 |
| Changing arm | 31 / 8 | 31 / 8 | 31 / 9 | 27 / 5 | 3 |
| Short drops | 19 / 1 | 19 / 1 | 19 / 1 | 19 / 0 | 4 |

Powered hits / pairs on the same three 32-release panels. A single extra powered second in the first fixed-grip room. No displaced powered seconds or pairs relative to CL1350, no triples. The original correction still retains one extra pair after the arm is restored. Compared with the original correction, fast reversal rates on matched windows were 1.86 vs 1.81, .96 vs .96 and 1.15 vs 1.32 per second. No new activation misses or flags.

**Preparation changes were much smaller on the fixed grip.** Summed absolute pitch reference changes between releases within rooms fell from 25.84° for distance to 4.22°. Vision alone held the reference constant. A smaller reference change does not establish less jitter during a strike. Six of eight prior Desk 65 flights still had a visual match on both measures. The short panel matched five, up from four with the original correction. These comparisons do not establish physical performance. See [CL1353](../cl1353_memory_signal/README.md) for the effect of visibility.

Use the CL1350 commands with `action_evidence` replacing `hold_success`. CPU 726.04 s generation and 242.96 s replay and comparison. Retain as an experiment. No basis for replacing the existing players.
