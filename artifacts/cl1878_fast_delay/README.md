# CL1878 · Faster second strikes often came with slower third strikes

**The fast update detected an extra read of delay with time to act. It earned zero additional powered lifts.** On 48 simulated offers both players earned 71, with exactly the same score on every offer. Of 37 active drops reaching a second and third physical contact on both paths, 26 gained speed at the second but lost speed at the third. Only two did the reverse. Keep the current player and stop before a new responsive camera test.

[Protocol](PROTOCOL.md) · [Summary](summary.json) · [Movements](results.json.gz) · [Desk forecasts](desk.json) · [Matched contacts](pairs.json) · [Checksums](files.sha256)

![By read three the delay estimate nearly separates all delayed from ordinary movements. The most common paired change in speed is a faster second and slower third contact.](transfer.png)

## When could the learner tell?

The [post hoc pairing](PAIRS.md) uses the original landing actions in each setting. Compare the mean of the three pitch delay estimates after each receipt. On read two the estimate on the delayed arm exceeded that on its ordinary counterpart in 36 of the 41 active offers, with five ties. On read three it exceeded its counterpart on all 41. Comparing each delayed movement with **every** ordinary one gave a rank probability of .999. The second physical contact was still 172–299 ms away, median 235. These are correlated development examples with a simulated delay of one read. The estimator cannot identify the cause on hardware.

On each active offer the first different write came after initial contact. Under added delay, commands on all 41 active offers differed before the second contact. On 39, continuous pitch position already differed at a preceding 30 Hz read. On the 37 active offers with both contacts, average upward blade speed changed from 179.3 to 184.4 mm/s at contact two and 175.9 to 166.8 at contact three. Second-contact speed rose on 31 and fell on four. Third-contact speed rose on nine and fell on 28. Contact radius at the second hit across all 48 offers was 26.72 mm for each player. Among 43 with both third hits it was 37.21 → 37.41 mm. These comparisons include inactive offers where the ball could still bounce.

## What the fast update learns

The [local estimator](../../scripts/continual/fast_delay.py) starts afresh at each activation alongside a persistent, table-informed arm response updated during ordinary Ready and live movement. Inspired by [Smith et al. (2006)](https://doi.org/10.1371/journal.pbio.0040179), separate fast and persistent changes. For each joint estimate a signed lag from the difference between consecutive forecasts of encoder increments. A positive lag shifts the current forecast toward the preceding forecast. Add half the most recent unexplained velocity error, limited to 1.5 encoder counts per interval. Save the prediction before each receipt. Recursive least squares updates lag with clipped innovations. The persistent model sees its own usual measurements and never learns from another branch.

Use four smooth functions of public optical time to the next low to weight joint lag, mean lag and residual velocity. Add at most two counts to the proposed rate before ordinary rounding and limits. [Score-only practice](practice.json) on CL1871's original 48 offers used the 47 active films. They included original and delayed arms, with one exposure per film. The paired search used 20 generations of 12 perturbation pairs. Landing earned 68 powered lifts, the fast update 70, and an equal-budget fixed adjustment 72. The fixed adjustment uses the same optical input with a constant, previous issued rate and issued displacement. All players have prior bounce practice.

### Forecasts on the same landing commands

Absolute error of one-read pitch changes in counts, averaged over joints and movements. Early means first five receipts, whole means available active intervals. Recent predicts the last measured change. Simulated movement before rounding is used only in the last column.

| Challenge after preparation | Early persistent → fast | Recent early | Whole persistent → fast | Early unrounded persistent → fast |
|---|---:|---:|---:|---:|
| Original | .834 → .953 | 1.667 | .630 → .686 | .767 → .871 |
| All pitch axes delayed | 1.462 → 1.146 | 1.218 | .813 → .778 | 1.456 → 1.116 |
| Signed shoulder | 1.291 → 1.198 | 1.452 | .866 → .824 | 1.242 → 1.122 |
| Same shoulder without the negative onset | 1.187 → 1.046 | 1.337 | .823 → .758 | 1.132 → .970 |

The 21.6% improvement under extra delay survived scoring the unrounded motion. The ordinary condition failed. The two shoulder stresses replace only that joint's response with [CL1821](../cl1821_early_load/README.md)'s development shapes scaled to the original gain. The recordings cannot establish either shape for new movements.

## Did movement improve?

Use [CL1871](../cl1871_rebound_drive/README.md)'s other 48 films from 12 histories. Each comparison begins with identical prepared memory. Every player receives its own quantized encoders. Joint movement, blade mechanics, ball trajectory and contact change with the issued commands. **Camera data, the other two joints and expiry stay on the original film.** The four arm panels reuse the same offers. Seven offers never activated. Automatic preparation is supplied anew on each offer. This tests within-movement learning only.

Count consecutive powers per offer starting at physical contact two. Each requires upward blade speed above 50 mm/s and rise of at least 45 mm before expiry. High uses 50 mm. Floors sum the minimum for each offer under 13 shifts of timing through ±10 ms with commands fixed. The lock variant stops updating the fast estimate just after the first revised optical request. Its actions and evidence match fast through the revision. All variants continue learning the persistent response.

| Extra read of delay | Powers / high | Floors 45 / 50 | Gained / lost vs landing | Reached 1 / 2 / 3 |
|---|---:|---:|---:|---:|
| Landing, fast estimate unused | 71 / 69 | 63 / 63 | 0 / 0 | 41 / 21 / 9 |
| Fast | 71 / 69 | 65 / 65 | 0 / 0 | 41 / 21 / 9 |
| Fixed adjustment | 70 / 68 | 63 / 62 | 1 / 2 | 41 / 20 / 9 |
| Reverse correction | 72 / 70 | 63 / 63 | 2 / 1 | 41 / 23 / 8 |
| Rotate estimates between joints | 72 / 70 | 63 / 63 | 1 / 0 | 41 / 21 / 10 |
| Remove lag inputs | 71 / 69 | 63 / 63 | 0 / 0 | 41 / 21 / 9 |
| Remove residual input | 73 / 71 | 64 / 64 | 2 / 0 | 41 / 22 / 10 |
| Lock at revision | 71 / 69 | 66 / 66 | 0 / 0 | 41 / 21 / 9 |

Median one, no fours or eights, no displaced powered openings. Fast gained both extra timing minima on 182022. Removing the residual gained two nominal powers on 186304 alone. Its third contact crossed the speed threshold from 49.57 to 50.27 mm/s. Rise exceeded 72 mm in both and both floors at 45 mm were one. Neither result warrants selecting a variant.

On the ordinary arm, fast gained one and lost one, tying at 73 powers. The 45 mm floor fell 70 → 69. The signed shoulder and onset-deleted panels tied landing on every offer at 69 powers each, with floors 67 → 69 and 66 → 68.

### Movement under added delay

Over the matched five-axis windows, issued and measured rapid turns held at 54 and 45 respectively. RMS speed in °/s was 23.94 → 23.98 issued, 19.23 → 19.10 measured. Jerk divided by speed increased 549 → 553 and 490 → 493 s⁻². On 28 complete 500 ms tails mean joint path after expiry rose .844° → .884°. No inference of stillness.

## Recorded shoulder motion

The [public Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) branch replays 41–58 in order using [CL1867](../cl1867_body_surprise/README.md)'s persistent model and onset terms. All underlying forecasts reproduce. The same fast correction runs on top of those forecasts. It uses read indices despite irregular physical intervals. The starts lack the supplied simulation history.

| Early error, counts | 41 | 42–50 | 51–58 | All intervals 51–58 | 72 holds | Third shoulder ≥+.5 |
|---|---:|---:|---:|---:|---:|---:|
| Persistent | 2.416 | .810 | .838 | .963 | .738 | 6/8 |
| Fast | 2.654 | .914 | .921 | 1.043 | .709 | 5/8 |
| Reversed correction | 3.136 | 1.095 | 1.021 | 1.137 | .932 | 6/8 |
| Copy preceding movement by index | 3.400 | 2.059 | 1.492 | 1.724 | 1.537 | 7/8 |

Hold means all three pitch commands stayed unchanged. These rows are pooled across held joint observations. **All six [CL848](../cl848_hold_risk/README.md) material shoulder reversals had greater prediction error** despite the lower average on holds. On 51 and 52 each measured +2 counts, while forecasts changed −.93 → −1.41 and −.92 → −2.32. Repeated movements on one physical setup do not identify delay, compliance or loading. No actions changed in these records.

**Decision.** Stop this correction. When testing the next shared motor, check speed at the following low when the current strike already clears the speed and height criteria. Distinguish excess effort from upcoming loss of range, and count the absolute losses at each encounter. Further work needs better recovery across two strikes as well as credible held shoulder reversals. No new hardware, camera, safety, table-retention or qualification claim.

## Reproduce

[Practice](../../scripts/continual/fast_delay_fit.py) · [Controller](../../scripts/continual/fast_delay.hpp) · [Mechanical scoring](../../scripts/continual/fast_delay_score.py) · [Desk reader](../../scripts/continual/fast_delay_desk.py) · [Post hoc analysis](../../scripts/continual/fast_delay_pairs.py) · [Independent reissue](../../scripts/continual/fast_delay_verify.py) · [Tests](../../tests/test_fast_delay.py)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and pinned public Git object. Verification regenerates outputs and checks equality after decompression. For new files in a separate copy preserve both plans, remove only generated CL1878 outputs and append `--record` to the module calls in order. Historical files stay untouched. Every writer refuses replacement.

```sh
sha256sum --quiet -c artifacts/cl1878_fast_delay/files.sha256
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for part in desk fit score pairs verify
do
  taskset -c 2 .venv/bin/python -B -m "scripts.continual.fast_delay_$part"
done
taskset -c 2 .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_fast_delay.py
```

The [independent Python reissue](reissue.json) reconstructed all 47,648 active three-joint writes across four panels and eight players. Entries give writes checked and writes changed by the extra rate at that same prefix. Fast directly changed 215 of 1,489 on added delay. The first verification stopped because the separate verifier omitted the inherited speed cap. Restoring the cap in the verifier recovered every command with no player or result change. A prior path check failed before practice. All outputs reproduced and 13 tests passed. Recorded procedures, retries, figure revisions, verification and tests used 171.60 CPU seconds, excluding exploratory inspection.
