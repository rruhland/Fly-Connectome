# TT1100–1103 · Four early controls and the later body correction

## Intervention

TT1084 identified three short, fast arrivals to the right where an earlier movement mattered. TT1100 defined a practice group from the +6 camera reading. The estimated y velocity is below −4.35 m/s, height below 0.965 m, and projected x above 0.26 m at y = −1.40 m in under 95 ms. The intervention only applies to an ordinary drive. Eight TT969 responses met these conditions.

TT1100 captured the untruncated optical drive at each update. The intervention adds its learned edit before the ordinary controller subtracts body feedback and clips signed rates. A second practice pass recomputes the regular +10 response using the changed body. The original TT951 rehearsal had two truncated traces and one incorrect +10 state. The TT1105 referee restored substep saturation and ongoing table contact. It reproduced all eight original awards, with maximum +10 encoder and reference error 2.31 × 10⁻¹⁴. Use the corrected saturation script when reproducing the check. The incomplete earlier attempt and its trace audit remain recorded.

TT1101 used the three nonzero TT1036 demonstration prefixes as seeds. It ranked perturbations with TT1038's learned response and encoder residuals, then compared 45 proposals with TT1105. The selected shared movement is the four-control prefix from one of those demonstrations, applied without speed scaling inside this group. Only one return was rescued when the ordinary +10 response recomputed its correction, compared with three if the later drive was held fixed.

TT1102 uses a one-step motion observer to isolate the effect of the four already executed edits. At each control, the learned encoder model predicts the difference between the unedited and issued movement, propagating only the difference into the next step. At +10, the ordinary optical readout receives the estimated unedited body while the actual movement controller still uses the measured body and fresh camera. There is no outcome lookup or selection among future movements. The same preparation recovered three returns with both original wins retained, two stable across at least six of eight perturbations. Omitting the body-dependent readout entirely recovered at most two.

For a live branch instantiate the ordinary TT934 early motor, set its preparation attribute to the decoded movement.json, and use TT1102 Select as the active movement. TT1103 installs the movement only on an audited response, preserving the reference controller through all earlier shots. Training and live edits use the same raw drive before the controller clip.

## Frozen native comparison

| TT1103 historical cohort | Cases | Original legal | Changed legal | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| TT969 practice | 8 | 2 | 5 | 3 | 0 |
| TT957 transfer | 2 | 1 | 2 | 1 | 0 |
| TT994 prior transfer | 2 | 0 | 0 | 0 | 0 |

These are matched physical responses. TT1103 verified the incoming history, public actions through the edit, and the final event digest from replay of the resulting command sequence. It did not follow later returns in the changed rally. Transfer on four shots gained one, below the preset two-save threshold. Do not infer streak length or a fresh qualification result.

The median norm of the difference between actual edited and original joint angles at +10 was 0.0477 radians in practice and 0.0461 on transfer. Comparing the observer's estimate with the original reduced these to 0.0248 and 0.0207. Error fell in six of eight practice cases and all four transfer cases. Accurate compensation alone did not produce a return on either of the two TT994 shots.

TT1100, TT1101, TT1102 and TT1103 protocols and summaries are stored in their corresponding artifact directories. The read-only checks in tests/test_tt1100_early_rehearsal.py verify input hashes, the intervention order, repeated programs, launch IDs, prefixes, commands and awards. TT1103 body measurements can be regenerated with scripts.experimental.tt1103_body_effects.

## Secondary historical check

TT1104 kept the same model and selected the earliest fast-right response per additional launch from TT919 and TT934. TT994 unusual and risk supplied no additional launch IDs after full primary-roster exclusion. In four additional native branches, TT919 lost one original win and all three TT934 outcomes stayed unchanged. Together these four went from three legal returns to two. This exploratory check leaves the primary gate unchanged and adds evidence against deploying this trigger. Rehearsal of earlier edits was useful for the timing diagnosis. A future test should identify which initial postures need this movement before issuing it.
