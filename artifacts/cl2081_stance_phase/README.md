# CL2081 · Starting posture helped both motors

**Retain CL2073 as the stronger simulated controller.** Over 288 fresh projected drops, adapting posture on the earlier motor raised powered pairs from 49 to 70, triples from 20 to 29 and runs of four from five to 14. The new phase motor also benefited from posture learning but reached only 60 pairs. Both peaked at six. No controller sustained eight or opened at 160 mm simultaneous rise and clearance. None earned a pair on the 96 softer constant-rebound drops.

### Fresh transfer

Each of 36 installations received eight independent releases. After four, reverse the release bias and change camera parameters for two offers, then restore the original conditions for two new drops. Memory persists across both changes. Include all waits. A run begins at physical encounter two. It requires upward normal surface speed above 50 mm/s and simultaneous absolute rise and clearance over the moving blade of at least 45 mm before the next encounter, loss or expiry. **Open** means the first such success. The last column raises both height requirements to 50 mm.

| Motor and starting posture | Wait | Open | Pair | Triple | Four | Pair at 50 mm |
|---|---:|---:|---:|---:|---:|---:|
| Earlier CL2073 updating | 24 | 169 | 70 | 29 | 14 | 68 |
| Earlier fixed +3 | 22 | 151 | 49 | 20 | 5 | 46 |
| Phase updating | 24 | 164 | 60 | 28 | 15 | 56 |
| Phase fixed +3 | 22 | 150 | 45 | 27 | 10 | 44 |
| Phase first observation only | 23 | 163 | 55 | 27 | 12 | 51 |
| Phase reversed | 18 | 140 | 42 | 23 | 11 | 39 |
| Phase unshifted | 23 | 152 | 53 | 24 | 9 | 49 |

CL2073 gained 23 pairs and displaced two against fixed +3. Omitting the most favorable installation left +18. It gained 12 triples and displaced three. Of the 21 net pairs, 15 came from the livelier group and six from speed-dependent contact. Openings followed by another physical encounter rose from 98 to 135. Both CL2073 conditions had six pairs in 36 first offers. During the first four offers per installation, their pair counts were 28 vs 24 on 144. During the change they were 20 vs 12 on 72. After restoration they were 22 vs 13 on 72.

The phase comparison gained 16 pairs and displaced one against fixed +3. The initial encoder differed on 246 later offers. Learning gained no activations and displaced two. Against first-only it gained six pairs and displaced one, still +4 excluding the best installation. This difference emerged after the change. Both had 26 pairs on the first 144 offers, then 16 vs 14 during the shift and 18 vs 15 after restoration. Against CL2073, phase gained four pairs and displaced 14. Its single additional run of four came with ten gains and nine losses. The [transfer conditions](TRANSFER.md) for replacing the earlier motor failed.

### Did the earlier controller need every update?

[Additional controls](REFERENCE.md) ran on the same 288 offers after seeing CL2073 outperform the phase substitution. Keep ordinary CL2039 updates running and vary only posture. The earlier controller earned most of its improvement from the first usable observation. Continuing to update gained six pairs and displaced two vs first-only, with a net gain of one after excluding the strongest setup. Triples and runs of four tied. Pair counts were 28 vs 28 before the change, 20 vs 19 during it and 22 vs 19 after restoration.

| Earlier controller posture | Wait | Open | Pair | Triple | Four | Pair at 50 mm |
|---|---:|---:|---:|---:|---:|---:|
| Continue updating | 24 | 169 | 70 | 29 | 14 | 68 |
| First only | 23 | 167 | 66 | 29 | 14 | 64 |
| Reversed | 18 | 140 | 40 | 20 | 6 | 38 |
| Unshifted | 23 | 152 | 60 | 21 | 8 | 53 |
| Fixed −8 | 32 | 149 | 66 | 19 | 11 | 64 |
| Fixed +3 | 22 | 151 | 49 | 20 | 5 | 46 |

Against fixed −8, updating gained 20 pairs and displaced 16. It gained eight activations. Omitting its strongest installation left one net pair. So the apparent advantage depends on the chosen fixed starting point. [Reference results](reference.json) use `earlier` for fixed −8 and `legacy` for unshifted. The main summary uses `earlier` for CL2073 updating and `legacy` for phase unshifted.

### Why posture mattered

In a [mechanical replay](CROSS.md), hold each recorded onset, relative reference sequence and expiry fixed and try the other controller’s settled posture. Preserve travel and braking limits at both starting points. These exercises use recorded requests, with no new images or control decisions. The two original placements were reissued and verified first.

| Recorded active requests | Fixed +3 posture | Learned posture | Offers needing some clipping at the other posture |
|---|---:|---:|---:|
| CL2073 fixed | 49 pairs | 69 pairs | 95 |
| CL2073 updating | 49 | 70 | 2 |
| Phase fixed | 45 | 57 | 137 |
| Phase updating | 43 | 60 | 58 |

For 286 CL2073 updating histories with [no relative command changes](CAUSE.md), learning the posture gave 69 pairs vs 49 at fixed +3, 20 gains and no losses. Physical edge losses after a valid opening and before another contact fell from 52 to 33. Runs of four increased from four to 14. With the phase motor’s updating requests, the corresponding 230 unchanged histories gained ten pairs and lost one. With its fixed requests, the 151 unchanged histories tied at 39 pairs each. The mechanical contribution therefore depends on movement and available travel. Selection by whether bounds changed a request limits interpretation.

### Motion costs

On transfer, phase vs CL2073 mean measured speed rose from .151 to .176 rad/s and raw jerk from 66.6 to 68.8 rad/s³. Jerk per speed fell from 401 to 358 per second squared and rapid turns from 5.35 to 4.21/s. Issued jerk per speed fell from 647 to 586. In 79 early windows matched within 10% measured speed, the normalized jerk comparison reversed, 366 to 381, while turns fell from 8.25 to 7.16/s. Mean 500 ms held travel increased from 11.98 to 12.44 counts. Relative to fixed posture, mean held travel decreased from 13.36 to 11.98 for CL2073 and 14.24 to 12.44 for phase. CL2073 posture learning increased turns from 4.86 to 5.35/s. Neither is a safety result.

On projected desk starts, phase vs CL2073 held travel increased from 7.02 to 8.25 counts. The combined development panels likewise rose from 12.40 to 13.94. Both exceed the 5% warning. In fresh transfer, the mean modeled reference approach for the learned posture took 127 ms and 6.79 counts of joint displacement vs 100 ms and 4.24 counts for fixed +3. The extra cost is separate from the active and held windows.

### Earlier development panels

Each cell gives openings / pairs / triples / four. The two non-desk panels met the preregistered continuation condition. Combined phase posture learning gained 24 pairs and displaced three vs fixed posture, still +18 after excluding the best setup. First-only had 109 pairs vs 110 for full learning. The nominal desk comparison failed the requirement to preserve CL2073 pairs.

| Condition | Desk 64 | CL2073 novel 144 | CL2075 varied 144 |
|---|---|---|---|
| Phase updating | 28 / 8 / 2 / 0 | 85 / 32 / 5 / 0 | 114 / 78 / 45 / 27 |
| Phase fixed +3 | 28 / 4 / 0 / 0 | 72 / 23 / 4 / 0 | 108 / 66 / 39 / 28 |
| Phase first only | 29 / 8 / 1 / 0 | 81 / 32 / 7 / 0 | 113 / 77 / 44 / 25 |
| Phase reversed | 27 / 4 / 0 / 0 | 67 / 20 / 5 / 0 | 104 / 48 / 24 / 17 |
| Phase unshifted | 32 / 5 / 0 / 0 | 76 / 26 / 5 / 0 | 110 / 71 / 42 / 27 |
| CL2073 updating | 31 / 9 / 5 / 0 | 83 / 36 / 8 / 3 | 110 / 69 / 34 / 13 |
| CL2073 fixed +3 | 31 / 6 / 1 / 0 | 72 / 25 / 3 / 0 | 104 / 59 / 37 / 12 |

### The two learned components

[CL2073](../cl2073_ready_stance/) measures the change in apparent horizontal velocity around a supported optical turn. It discounts the part explained by incoming motion and the previous posture. The next posture comes from accumulated deflection and incoming velocity. The elbow and wrist pitch targets move by the same amount, bounded within 16 counts of the nominal reference. With no usable history the acquired setting is +3 counts on each. The first-only comparison stops learning posture after one usable observation. Reversed flips the sign of the unexplained deflection. Each uses its own earlier experience.

[CL2075](../cl2075_sustain/README.md) estimates the current phase of visible ball motion from image height and velocity, then reads out three joint rates from that phase, visual drift and measured and requested joint movement. Here the coefficients are the interval-trained final mean with period learning disabled throughout. **Updating in CL2081 means learning posture between offers.** No period learning contributes. The earlier CL2073 comparison uses CL2039 with its own ordinary online updates in every condition. All controllers have prior bouncing practice. There is no table-only start or return-to-table comparison.

A simulated, externally authorized empty period permits a bounded approach to posture and complete settlement before each offer. The approach uses at most three counts per read with rate change at most two. During active feedback preserve both the ±34 count nominal travel limit and the same limit relative to the changed stance, at most eight counts per read and four change. Expiry holds immediately. Pan and roll are fixed. The ball is released in the same world coordinates across arms. Changing stance changes the optical registration, future measurements, activation and collision. No manual re-centering or teacher search. The estimate excludes time to restore the initial reference, settle and authorize another offer. This cannot establish autonomous readiness, physical safety or actual desk performance.

Every phase arm starts each offer with the same sensory state. When two such conditions chose exactly the same posture on that offer, one simulation supplied the identical observation stream. Each condition retained only its own memory. All seven roles were chronologically reissued from their individual public observations, reference receipts and encoder readings. CL2073's prior runs were retained on its original two panels. Unshifted phase exactly matched CL2075 commands and outcomes on their two common panels.

[Protocol](PROTOCOL.md) · [Transfer roster](TRANSFER.md) · [Development results](pilot.json) · [Transfer results](summary.json) · [Tests](../../tests/test_stance_phase81.py) · [Hashes](files.sha256)

Reissued 147,840 development reads, 120,960 main transfer reads and 69,120 supplementary transfer reads. The recorded CPU cost totals 389.18 s across completed panels, reporting and mechanical replay. It excludes an earlier failed subgroup report, an 87 s supplementary run that failed an in-memory tuple vs serialized list check, imports, tests and inspection. The supplementary controls were regenerated and reissued after writing and loading the records through the expected JSON interface. Their pair counts were unchanged.

### Reproduce

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with CL2073 and CL2075 inputs present. For regeneration, use a separate checkout preserving the Markdown protocols and excluding this study’s generated JSON and compressed outputs. Use the separate report command below. The original transfer module’s `score` argument tried to take the median of first offers in windows after the shift, which have no first offers. The [report adapter](../../scripts/continual/stance_phase81_report.py) calculates the requested subset directly, leaving the acquisition code and data intact. The 12 tests include a regression check for that path. Run tests after generating the earlier desk panel.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 4 .venv/bin/python -m scripts.continual.stance_phase81_live desk novel varied
taskset -c 4 .venv/bin/python -m scripts.continual.stance_phase81_score
taskset -c 4 .venv/bin/python -m scripts.continual.stance_phase81_transfer run
taskset -c 4 .venv/bin/python -m scripts.continual.stance_phase81_report
taskset -c 4 .venv/bin/python -m scripts.continual.stance_phase81_cross
taskset -c 4 .venv/bin/python -m scripts.continual.stance_phase81_cause
taskset -c 4 .venv/bin/python -m scripts.continual.stance_phase81_reference
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_stance_phase81.py
```

For the archived outputs, run `sha256sum -c artifacts/cl2081_stance_phase/files.sha256` from the repository root. CPU timestamps and compressed hashes can vary across regenerated trials.
