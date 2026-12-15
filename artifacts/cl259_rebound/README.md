# CL259 · Better interception under a muted bounce leaves most returns illegal

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/table_surface.py) · [Trials](../../scripts/continual/table_surface_trials.py) · [Verification](../../scripts/continual/table_surface_score.py) · [Results](results.json) · [Tests](../../tests/test_table_surface.py)

Test three settings from [TT7](../../scripts/experimental/tt7_surface_trial.py) in native simulation. Each of the 85 CL257 earned decisions precedes the incoming bounce. Retain the historical incoming state, camera packet, joints and references. Change the table contact damping in both the live and isolated rollout models for that arrival. Reissue the frozen CL242 action, then change the early forecast's vertical position and velocity by a surface-dependent amount and reissue the direct movement readout. The opposite sign is a control. Restore regular physics after every trial.

The informed action gets an externally measured restitution difference from a single independent [TT29-style](../../scripts/experimental/tt29_material.py) calibration under each condition. It is a diagnostic. The ratios of upward to incident vertical speed were .965 regular, 1.008 lively and .823 muted. [CL260](../cl260_surface_witness/README.md) measures substantial variation with collision timing. These are solver-specific ratios. No online observation, physical hardware or performance on full changed-surface rallies is claimed.

| Setting and action | Legal A / 55 | Legal B / 30 | Touched / 85 | Legal / 85 | Stable / 85 |
|---|---:|---:|---:|---:|---:|
| Regular unchanged | 40 | 17 | 70 | 57 | 49 |
| Lively unchanged | 35 | 16 | 67 | 51 | 40 |
| Lively informed | 38 | 15 | 70 | 53 | 52 |
| Lively reversed | 29 | 14 | 57 | 43 | 32 |
| Muted unchanged | 3 | 4 | 32 | 7 | 0 |
| Muted informed | 7 | 2 | 57 | 9 | 1 |
| Muted reversed | 1 | 0 | 14 | 1 | 0 |

All regular awards reproduced. The median change of vertical velocity after the bounce was +.138 m/s lively and −.441 m/s muted. The signs agreed on every matched arrival. Stability requires the same award at nominal and both ±1 mm initial ball height offsets. In both changed settings the informed action rescued seven and displaced five relative to unchanged. Even choosing the better of those two in hindsight gives only 58 and 14. Under muted physics both missed contact on 28 shots, while the informed action alone made contact without a legal return on 48. The live sample confirms frequent short landings.

**Neither passed.** Both interventions lost legal shots on panel B. Stop the scalar correction as a candidate for optical learning. The lively surface is more promising for stability alone, with no evidence of an online advantage.

Under CL161 settings run python -m scripts.continual.table_surface_trials for 0 and 1 separately, then python -m scripts.continual.table_surface_score. 1,317 native branches and 46.00 worker CPU seconds for completed trials. Two aborted checks are excluded. The first required correcting the sign assertion on MuJoCo's negative direct damping field. The second treated TT2160's repurposed first trace row as chronological. Ignore that row for bounce detection and compare the following pre-bounce records.
