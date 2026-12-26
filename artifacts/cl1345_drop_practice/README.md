# CL1345 · Practice the same opening estimate used in play

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/drop_practice.py) · [Weights](fit.json) · [Screen](../../scripts/continual/drop_practice_score.py) · [Results](results.json)

**Two more powered hits on .54, offset by a lost .61 single and .715 follow-up.** The change clears the predeclared screen to try in full feedback. It does not increase total power across this screen.

Keep the [CL1334](../cl1334_follow_energy/README.md) 64 practice starts. Start from its immediate and delayed readouts separately, with identical practice perturbations. Use the .55 opening estimate until a noisy simulated revision arrives. Sample 68% weak surfaces, vary the sideways position and speed and spin on 48% of starts, and penalize rapid changes in commanded velocity. These changes to the state at activation are for training only. Use population selection with no gradients. A teacher scores immediate and delayed powered hits, clearance and motion. Select by mean practice reward on 320 matched examples. The delayed initialization yielded 229 powered seconds and 39 pairs vs 239 and zero for the immediate initialization. Use the former for both inputs of the allocation interface, giving a single shared joint function.

Replay the recorded openings and first camera revision on CL1330 and CL1296 with fixed pan, roll, expiry and original body estimate. Keep the two missed activations in the offered counts. Physical replay of the original commands is checked before grading edits. Subsequent camera evidence is held fixed in this screen.

| Rebound / 16 offers | Archived seconds / pairs | CL1335 fixed | New | New gains / losses vs fixed |
|---|---:|---:|---:|---:|
| .54 | 3 / 0 | 1 / 0 | 3 / 0 | 3 / 1 |
| .555 | 8 / 0 | 11 / 0 | 11 / 0 | 0 / 0 |
| .61 | 14 / 0 | 13 / 0 | 12 / 0 | 0 / 1 |
| .715 | 13 / 3 | 13 / 5 | 13 / 4 | 0 / 1 |

[CL1346](../cl1346_weak_opening/README.md) runs both preparation controls on the fixed-grip challenge. Run `python -m scripts.continual.drop_practice`, then `python -m scripts.continual.drop_practice_score`. Training 33.98 and screen 1.04 CPU s excluding external processes.
