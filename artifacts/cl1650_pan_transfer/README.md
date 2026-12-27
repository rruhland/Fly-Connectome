# CL1650 · Pan preparation on other first replies

**Reject the fixed preparation.** The positive offset kept 34 of 40 nominal wins and displaced six previously stable returns. The negative control kept 32. Neither fixed either of the two original contact faults. Rapid encoder turns more than tripled under both.

[Locked protocol](PROTOCOL.md) · [Launch reissue](../../scripts/continual/pan_transfer_capture.py) · [Control](../../scripts/continual/pan_transfer.py) · [Native tests](../../scripts/continual/pan_transfer_native.py) · [Analysis](../../scripts/continual/pan_transfer_score.py) · [Trials](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_pan_transfer.py) · [Hashes](files.sha256)

## Transfer question

[CL1645](../cl1645_award_pan/README.md) found one corrected contact fault on the 12062 sibling. Take the first follow-up in each of the remaining 42 games in [CL914](../cl914_stroke_replication/README.md) carry and [CL1102](../cl1102_inward_play/README.md) original. Exclude all six motivating openings. Prior work has inspected both panels. All six first-follow-up complete misses were excluded by that rule. The question here concerns the quality of an existing contact.

Start a fixed half-radian pan movement at the preceding public award. Test each direction and the original stationary reference. Stop the 12-tick cubic smoothstep at the ordinary cue even if incomplete. No command uses the length of the wait in advance. The waits range from 11 to 57 ticks. On 6285 only the first 11 writes fit. Reissue both moving preparations from launch and check every ball event up to the cue. For the stationary control reuse the native [CL917](../cl917_stroke_attribution/README.md) and [CL1107](../cl1107_swing_join/README.md) states.

Keep the second cue's archived optical forecast, any revision after four writes, the CL908 retrieval and the absolute joint destination. Translate the code by the actual earlier reference change. Recompute every joint command from public inputs. Score the same movement at nominal and ±1 mm incoming height from that cue. Changes in vision after moving are outside this diagnostic. No additional fitting, online learning, new games, hardware or qualification claims.

## Results on 42 other openings

| Preparation | Nominal contacts | CL914 / CL1102 nominal wins | Legal nominal / −1 / +1 mm | Legal all three | Rapid measured turns |
|---|---:|---:|---:|---:|---:|
| Stationary | 42 | 20 / 20 | 40 / 39 / 39 | 37 | 48 |
| −.5 rad | 37 | 17 / 15 | 32 / 33 / 33 | 30 | 163 |
| +.5 rad | 36 | 19 / 15 | 34 / 33 / 33 | 31 | 169 |

The positive pulse turned five legal returns into complete misses on 3268, 7631, 11580, 12843 and 14912. On 9424 the radius at contact changed from 63.90 to 75.99 mm and the return failed. The sixth missing contact was 6285, already a fault. The other existing fault, 12364, remained a rim contact at 75.62 mm. The negative offset displaced eight nominal wins, all on different openings from the positive offset. Seven had won at all three heights. Even choosing the sign in hindsight failed to rescue a single nominal fault.

As in CL1645, score from one read before the preceding award through the shortest matched nominal prefix on each opening. A rapid turn follows another turn on the same axis within three reads. Each turn requires a sign change between adjacent increments both above .001 in magnitude. Moving from stationary to +.5 increased mean summed command variation from 3.42 to 4.97, measured velocity variation from 26.08 to 36.22 rad/s, RMS speed from .85 to .95 rad/s and jerk per speed from 717 to 766 s⁻². No rapid commanded turns occurred. These are simulated movements at different speeds.

The independent tape engine matched the callback engine's approach, departure, landing and legal result on all 378 grades. All 42 baseline nominal outcomes match the archive. CPU seconds for generation and scoring totaled 248.57, comprising 204.97 capture, 41.75 native grading and 1.85 analysis. Separate read-only checks and tests are excluded.

## Reproduction

Use the repository environment from its root. Run generation in a disposable checkout with the new outputs absent.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1650_pan_transfer/files.sha256
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_pan_transfer.py
# Regenerate in a separate checkout only
taskset -c 4 .venv/bin/python -m scripts.continual.pan_transfer_capture
taskset -c 4 .venv/bin/python -m scripts.continual.pan_transfer_native
taskset -c 4 .venv/bin/python -m scripts.continual.pan_transfer_score
```
