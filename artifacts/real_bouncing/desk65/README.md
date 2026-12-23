# Desk 65 · What Reactive 8 did on the arm

[Research handoff](../../../docs/reconstruction/REAL_BOUNCING_TRANSFER.md) · [Offline expectations](../desk64/README.md) · [Attempts](attempts.csv) · [Joint traces](readings.csv) · [Camera and detector traces](optical.csv)

The operator judged this the best build so far. In both paired recordings the paddle lifts, the ball separates, returns farther toward the tip, makes a much smaller hop and leaves. **The lift runs out before the next hit. Neither recorded attempt used the new Reactive 8 recovery or reload.** There is no demonstration of sustained active bouncing. Gravity alone can produce a rebound. We have no matched passive release, contact switch or force measurement.

This is a retrospective read of the [Reactive 8 build](https://github.com/rruhland/Fly-Connectome/commit/fa38ccfb1b5253effba3a5e6f0c42cf010bc372d). No controller or motor settings changed for this report. The two clips were recorded at the beginning of the eight logged attempts. Counts below refer to logged activations, including any possible false activations. No denominator for all releases, untriggered misses or time holding a ball is available.

![Camera gaps, rejected ball sizes and the requested and achieved lifts in two recordings](timeline.svg)

The dashed lines mark low points **as seen on the host**. Camera exposure preceded delivery. The command staircase is indexed to the read that selected the command. The verified write followed it. Both lift curves use the arm model. The green curve comes from measured joint positions. Interpolating the chart cannot recover exact contact time or blade flex.

## Two recordings, read alongside the bus

All times are ms relative to the first active sample. Table and wrist frames have independent timestamps. “Low” means visually near the moving face. It only brackets a possible contact.

| Event | 51 | 52 |
|---|---|---|
| First near-face image, table / wrist | +111 / +97 | +117 / +119 |
| First visible rise, table | +143 to about +207 | +149 to about +261, more separation |
| Second low, table / wrist | +303 / +305 | +389 / +391 |
| Next motion | Small hop by +335. Drifts off around +767 to +847 | Small hop by +421. Off around +549 to +629 |
| First commanded lift / measured at +67 | 13.3 / 1.0 mm | 11.6 / 1.0 mm |
| Measured lift around +100 / +200 | 6.6 / 23.6 mm | 7.2 / 23.6 mm |
| Peak lift | 28.5 mm at +267 | 28.7 mm at +266 |
| Measured near +300 / +400 | 27.9 / 26.5 mm | 28.1 / 25.8 mm |
| Unchanged pitch targets, shoulder / elbow / wrist flex | −1.58 / −2.64 / −2.20° from +200 through +433 | −1.76 / −2.55 / −2.11° from +300 through at least +500 |
| First estimated crossing speed | Missing | +164 mm/s, +117 to +165 in timing sweep |

The first lift is real. In 51 the visible edge is still close to its starting height at the first low. In 52 the larger separation and positive speed estimate are consistent with a useful upward stroke. We cannot say how much energy the paddle added. By the next low, both encoder traces have flattened or turned down. Even allowing several tens of milliseconds of camera latency, neither shows a coordinated renewed upward drive. Other joints can keep changing while the three pitch targets stay fixed. The late unwind in 51 at +467 is distinct from a Reactive 8 recovery.

For scale, at +100 in 51 the issued shoulder, elbow and wrist flex offsets were −1.58°, −2.29° and −2.02°. The changes measured up to that read were **+0.09°, −1.14° and −0.09°**. The last target was still arriving as the next one was chosen. A higher speed setting by itself does not align those axes.

### How the release survived and the rebound disappeared

1. Both [replays](../../../scripts/bouncing/practice.py) reproduce the requested actions. At the +34 / +33 reads the [phase observer](../../../scripts/continual/bounce_rebound8.py) had seen approach. Table points and both camera marks remained available.
2. For 51, frames +47 and +79 had apparent radius 1.501 times the held reference. For 52, +53 and +85 reached 1.525. Both exceed the observer's strict 1.45 upper bound. On the +67 and +100 reads the observer cleared its history. The main optical stream still had usable points. A **present but enlarged** mark takes a different path from one missing trough with wrist support. Motion blur is plausible. The measurements establish the size change and software decision.
3. The near-face frame then initialized a new history. The following visible rise lacked the preceding approach required for credit. Neither the [anticipatory yield on measured approach](../../../scripts/continual/bounce_stroke8.py) nor the rise/apex reload appeared in the phase log. No wrist fallback reads occurred in these two. The first optical holds came much later. The [older rise adjustment](../../../scripts/continual/bounce_rise_drive.py) and stuck-ball logic have independent state.
4. Across the eight attempts, **seven** have at least one radius above 1.45 in the first 150 ms of reads. Several checks can reject an exposure. This count is a test case for uncertainty handling, not an estimate of how many attempts would succeed if the threshold changed. Recheck [a hand still holding the ball](../desk62/README.md), changing apparent scale, a true occlusion, a moving face and a second orange object before relaxing acceptance.

The [tip-axis estimator](../../../scripts/continual/bounce_lateral7.py) first reported +1.4 and +11.5 mm at about +167, with apparent speeds about +198 and +217 mm/s. The final accepted offsets were +64.7 and +65.0 mm, right against the 65 mm gate. Those values are censored. In the table image the ball moved right from near the center to the edge. Neither these offsets nor `dx_r` below supply full depth, face normal or spin. A successful vertical reload could still miss the ball.

## Eight attempts at 100°/s and raw arm output 400

| ID | First plane estimate (ms) | Up mm/s (timing range) | Lift there / peak (mm) | Reactive 8 phases at completed reads (ms) |
|---|---:|---:|---:|---|
| 51 | — | — | — / 28.5 | none |
| 52 | 102 | 164 (117–165) | 7.5 / 28.7 | none |
| 53 | 94 | 163 (110–173) | 6.7 / 27.6 | none |
| 54 | 120 | 59 (42–89) | 7.2 / 27.8 | recover 67 |
| 55 | 49 | 77 (17–159) | 0.9 / 31.5 | recover 233 |
| 56 | 43 | 34 (6–79) | 0.3 / 16.6 | recover 66, 333 |
| 57 | 38 | 41 (8–107) | 0.3 / 26.2 | recover 266, rise 299, apex 333 |
| 58 | 83 | 76 (56–78) | 3.4 / 10.4 | recover 66, rise 399, apex 433, recover 467 |

Five of eight issued a recovery change, two reached rise and apex, **zero logged a return phase**. A phase is a software decision. It cannot establish impact. Six ended through optical expiry. Two (55 and 58) ended on timing discontinuities later in the attempt. Their status reads took about 43.5 and 46.3 ms and sample gaps reached about 66.5 and 68.8 ms during additional outlier checks. Those incomplete exchanges are outside the normal completed-read distribution. They do not explain the two recorded early failures.

[Crossing](../../../scripts/continual/bounce_intercept.py) uses the estimated arrival at the **initial** plane, with a lag estimate subtracted. All seven usable R8 rows used 1.25 × 32 ms, with ±30 ms timing variation. Vertical speed is the difference of interpolated modeled heights 33 ms either side divided by 66 ms. The range varies timing alone. An ascending face can meet the ball earlier. 51 has no valid logged result. Peak speed can come well after the ball. Four estimates leave at most 83 ms from activation and three have under 1 mm of lift there.

## Where time went and how smooth it was

[Stream timing](../../../scripts/bouncing/sandbox_stream.py) over 205 completed active reads, excluding terminal feedback, with 161 writes. Percentiles pool reads. A longer attempt counts more.

| Stage | Median ms | p95 ms |
|---|---:|---:|
| Start through sampled status | 10.941 | 11.470 |
| Observe, including available measurements and updates | 0.366 | 0.519 |
| Choose joint action | 0.653 | 0.814 |
| Convert, round and prepare profile | 0.044 | 0.056 |
| Before write through verified completion, writes only | 6.580 | 6.800 |

Exposure, camera transport, acquisition of the next new frame, release evidence, waiting for a control tick and physical motion are separate. These stage statistics neither sum to a measured end-to-end latency nor include retries that terminated the run. [Resolved response](../../../scripts/continual/bounce_motion.py) after the first ≥0.25° goal took a median **67 ms at the elbow, 133 ms at wrist flex and 200 ms at the shoulder**. The shoulder resolved on 7/8, the others on 8/8. This includes bus time and sampling. It requires ≥0.25° signed travel on two successive valid reads and reports the first such read.

| Descriptive measure, median over attempts | Reactive 7 (41–50) | Reactive 8 (51–58) |
|---|---:|---:|
| Camera period from approach | 48 ms | 32 ms |
| Estimated initial-plane speed | 69 mm/s (10) | 76 mm/s (7) |
| Peak estimated up speed | 141 mm/s | 171.5 mm/s |
| Peak lift | 19.45 mm | 27.7 mm |
| Pitch goals unchanged together | 31% | 19% |
| All three pitch encoders changing on the same step | 31% | 38% |
| RMS second difference of pitch commands | 0.213° | 0.203° |
| RMS second difference of pitch encoders | 0.234° | 0.217° |

The last four rows use [readings](readings.csv), 14 samples in the first 450 ms per attempt. Use the three rounded pitch columns, difference successive rows within one attempt, and classify each axis as still below 0.04° or changing above 0.04°. For the last two scores, take a second difference, square, average over axes and steps, then take the square root. The opening jump from idle is excluded. This measures uneven changes per read, without time normalization. It cannot measure vibration between reads. A motionless arm would score perfectly on the last two rows.

The opening looks more progressive and all three axes sometimes move together. The strongest evidence is for **more lift**, with modest differences in these smoothness summaries and a long plateau in both clips. The grip family and settings were shared, but period, starting pose, exposures, drop history, learned state and releases were uncontrolled. The ten prior traces were already used to develop R8. No causal improvement, learned advantage or new success rate follows from this table.

## Using the traces off this machine

* [attempts.csv](attempts.csv) has 18 non-demo attempts, numbered in chronological order within the 100°/s report. A paired clip is available locally for 41, 42, 51 and 52. Blank response or crossing fields mean unavailable. `span_ms` may include a terminal feedback read. `prior_updates` and `final_updates` count valid joint/horizon contributions in local memory. The R8 series continued from 68,870 to 82,010. Counts measure exposure to data, never skill.
* [readings.csv](readings.csv) has 413 completed active exchanges, one row per sample, keyed by ID and relative `read_ms`. Stage durations are differences between consecutive start, sampled, sensed, chosen, before-write and acknowledgement times. With `wrote=0` the last duration is the retained-profile path. `cmd_*` is the rounded issued target relative to the initial reference. `enc_*` is the encoder relative to the initial reading, before that row's command. Wrist means flex. At this grip negative pitch changes generally lift. The two vertical columns use forward kinematics of the five joints with their respective initial baselines. These are derived coordinates. Pan and roll are omitted from the pitch columns.
* [optical.csv](optical.csv) has 225 R8 table samples assigned to control reads from −100 ms onward, including missing marks. Each row carries a frame timestamp and the read which consumed it. Use **read time** for availability. Multiple frames can share a read. The last two fields reflect observer state after ingesting the batch, before choosing. `face` and `wrist` mean a mark was present, `point` means an optical position was reconstructed, `approach` is the observer's flag, `retained` means it still had a last timestamp. Ratios use the held ball radius. `dx_r` is ball x minus face x and `gap_r` is face y minus ball y, both in those radii. Neither is a metric contact label. Empty cells are missing. Observer flags, future outcomes and labels are for audit only.

These are rounded diagnostic extracts. They allow timing and dropout tests, comparisons of commanded and measured lift, and checks of simulated distributions. They cannot reconstruct full observations, refit arbitrary camera detectors, rerun the complete learner, or tell how a changed strike would alter the ball. Keep video, absolute joint references, timestamps, local calibration and learned checkpoints private. The original 58 saved 100°/s records passed the [joint report](../../../scripts/bouncing/joint_report.py) replay. With the original local files, reproduce the linked review using

```powershell
python -m scripts.bouncing.joint_report --speed 100
python -m scripts.bouncing.clip_review runs/ready/clips/1798057519172903400.zip runs/ready/clips/1798057529350662600.zip --out runs/ready/clips/reactive8-live.html
```

The [Desk 64 comparison](../desk64/README.md) uses earlier R7 images with alternative commands and an estimated arm response. It answers a different question from this physical observation.
