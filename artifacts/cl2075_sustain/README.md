# CL2075 · Camera phase and repeated powered lifts

**Keep phase feedback for a posture experiment. Reject the interval update for transfer.** On 48 favorable projected drops, the phase readout with updates disabled powered two successive returns on every activation, 44/48, and four on 26/48. CL2039 had 33 and nine. On less favorable installations, leaving the blade was decisive. On 64 projected desk offers this same player dropped from seven to five pairs. No hardware or rendered MJPG test followed.

### Paired projections

Count consecutive successes beginning at the second physical collision. Each needs upward normal face speed over 50 mm/s and simultaneous 45 mm ball rise and clearance over the moving face, before expiry. Cells list openings / pairs / triples / four. Keep 10 waits on Desk and six on the 144 varied offers. The favorable subset of 48, including four waits, had near-centered drops and elasticity .775–.825. No player reached eight. No controller earned a powered initial collision or opened with 160 mm simultaneous clearance and rise.

| Controller | Desk 64 | Varied 144 | Favorable 48 of 144 |
|---|---|---|---|
| CL2039 updating | 36 / 7 / 0 / 0 | 106 / 60 / 36 / 12 | 34 / 33 / 28 / 9 |
| CL2039 frozen | 36 / 10 / 0 / 0 | 102 / 59 / 33 / 12 | 32 / 32 / 25 / 9 |
| Phase updating | 33 / 6 / 0 / 0 | 107 / 65 / 40 / 20 | 43 / 42 / 34 / 18 |
| Reset between offers | 32 / 5 / 0 / 0 | 110 / 71 / 43 / 24 | 44 / 44 / 38 / 23 |
| Phase frozen | 32 / 5 / 0 / 0 | 110 / 71 / 42 / 27 | 44 / 44 / 36 / 26 |
| Reversed period change | 31 / 5 / 0 / 0 | 107 / 65 / 39 / 22 | 42 / 41 / 32 / 20 |
| Remove angular inputs | 25 / 5 / 0 / 0 | 88 / 30 / 4 / 0 | 27 / 19 / 4 / 0 |
| Trained without interval learning | 36 / 11 / 1 / 0 | 112 / 61 / 36 / 13 | 41 / 40 / 31 / 12 |

The phase learner on varied drops opened 18/24 and reached nine pairs on the first offers, versus 16 and eight for CL2039. Overall it gained 15 pairs and displaced ten. Removing the most favorable setup erased that advantage. Desk gained one and lost two. At 50 mm the learner / frozen / earlier pair counts were 63 / 66 / 58 on varied and 5 / 4 / 5 on Desk. On varied, learning changed 117 issued trajectories versus the matched freeze. Measured joints differed before the reference second contact on 60. Updating displaced six pairs without gaining one. The one additional desk pair disappeared after removing one installation.

The acquired initial period reached 300 ms. The readout applies only 20% of each learned deviation from 260 ms to that timing, while also using the deviation as a rate feature. It incorporates 40% of each angular innovation. On 389 observed inter-impact intervals under its own policy, retrospective mean absolute error of the raw period memory was 44.9 ms vs 49.7 for a 260 ms constant. These are sampled intervals with observations before the earlier impact, including failed lifts. The actual rate map also responds to movement and age. This fit improvement did not translate into effective online control.

### Why did runs stop?

The [physical replay](loss.json) reissued the commands from both panels. On the 96 mixed and nonlinear offers, the frozen phase arm opened 66 times but reached 27 pairs. Of those 39 failed follow-ups, 37 crossed outside the disk before expiry, including 35 with more than 76 mm displacement in the y component alone. Two failed height. On the 64 desk offers, all 20 such escapes after opening were beyond the positive y edge. In contrast, on the favorable 48, CL2039 lost ten openings to insufficient upward speed and the frozen phase readout lost none. The latter achieved a median four and best five, with 14 scored offers reaching the two-second cap. This suggests testing a posture learned from earlier deflections. It does not show that posture can repair those escapes.

The no-memory acquisition was selected for an [additional response check](RESPONSE.md) after its 11 nominal desk pairs. With earlier response its pairs / triples were 8 / 0 versus CL2039 7 / 0 and the earlier frozen 6 / 0. With later response it reached 10 / 3 versus 11 / 2 and 8 / 1. No robust advantage. The [loss](LOSS.md) and [response](response.json.gz) analyses are exploratory.

### Braking and verification

On varied offers updating phase vs CL2039 gave measured speed .194 vs .174 rad/s, normalized jerk 392 vs 435 per second squared, rapid turns 6.34 vs 7.59/s, and mean 500 ms held travel 17.45 vs 16.53 counts. Issued normalized jerk was 622 vs 641. In 56 initial windows matched within 10% measured speed, normalized jerk was 353 vs 387 and turns 8.0 vs 9.75/s. On Desk normalized jerk was 307 vs 371 measured and 534 vs 627 issued. Held travel rose from 9.24 to 10.79 counts. Only five comparable early windows remained. The sudden hold changed final rates by more than four counts on 26 activations vs 23 earlier. The summary records motion by axis. No safety inference.

Verified 128 native practice reissues, 99,840 paired control reads and 30,720 additional timing checks. The main desk comparator matched the prior CL2065 motor history, commands, measurements, events and scores. Paired vision uses moving projections, the original experimental engagement rule, expiry, and responsive contacts. That cue cannot authorize movement. Practice used a simplified side projection. A parity test caught a late host timestamp. Training stopped before the first role finished, and both acquisitions restarted from zero with a delivery check. The first supplemental report adapter omitted archived memory fields in scoring. It was corrected and rerun without controller changes.

### What the controller learned

[Practice](../../scripts/continual/sustain75_fit.py) starts the three joint rate maps at zero. The [readout](../../scripts/continual/sustain75.py) estimates where a ball is in its visible arc from blade-relative image height, successive speeds, host timestamps, nominal gravity, a common 40 ms age assumption and a 20 mm near-face offset. It updates a circular estimate on each fresh observation, advances it between reads, and attenuates commands as observations age. An apparent low requires a negative or zero speed followed by a positive one close to the face. From successive lows, a running average learns the flight period. No scored impact or hidden setup information reaches that estimate.

The period estimate starts at 260 ms. Accept intervals of 170–420 ms, clip them to 195–350 ms, then move 55% toward the first and 23% toward later observations. A learned bias, sensitivity and innovation gain determine how phase responds to this evidence. Sine and cosine of phase enter the rate map along with optical height, speed, side offset, drift, joint positions, changes and current references. The three learned outputs request shoulder, elbow and wrist pitch rates directly. Pan and roll remain fixed. The supervisor retains ±34 counts from Ready, ±8 per active read and ±4 change, with braking room. Expiry can override active acceleration limits by holding the last reference.

Each acquisition used 540 rounds of 28 proposals plus the mean on ten common three-offer setups, 469,800 simulated releases per condition with reuse. The two conditions had identical budgets, initial parameters, perturbation seed and worlds. The independent learner never wrote period memory. Both retained the final population mean. This is practice at bouncing, with neither a table-only start nor evidence for table retention.

[Protocol](PROTOCOL.md) · [Clock correction](CLOCK.md) · [Paired test](PAIRED.md) · [Evidence](summary.json) · [Tests](../../tests/test_sustain75.py) · [Hashes](files.sha256)

Recorded CPU time was 371.89 s for training, paired play and scoring, 19.64 s for the response replay and 4.18 s for physical loss checks. The interrupted acquisition used about another 126 s. These figures exclude imports, compilation, the failed summary pass, tests and inspection.

### Reproduction

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with previous studies present. For a fresh run, use a separate checkout retaining the protocols and excluding generated NPZ and JSON outputs in this study only. Timings and compressed hashes can vary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_sustain75.py
taskset -c 4 .venv/bin/python -m scripts.continual.sustain75_fit verify carry frozen
taskset -c 4 .venv/bin/python -m scripts.continual.sustain75_live proxy-same varied
taskset -c 4 .venv/bin/python -m scripts.continual.sustain75_score
taskset -c 4 .venv/bin/python -m scripts.continual.sustain75_response
taskset -c 4 .venv/bin/python -m scripts.continual.sustain75_loss
```

With the archived artifacts present, run `sha256sum -c artifacts/cl2075_sustain/files.sha256` at the repository root.
