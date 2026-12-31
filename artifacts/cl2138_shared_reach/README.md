# CL2138 · Learn where to prepare before choosing a return

**Advance to paired whole-game testing.** The updating controller returned **1,190 of 1,253** distinct historical follow-ups (94.97%), up from 1,128 (90.02%) with CL2095. Most of that gain was already present before the new online updates. The high forehand remains a weakness. The local return rate falls short of 98%, and archived approaches cannot establish a new rally length.

[Results](results.json) · [Method and alternatives](METHOD.md) · [Reproduction and wiring](REPRODUCE.md) · [Acquired controller](../../scripts/continual/shared_reach138_live.py)

## Transfer after the decision was fixed

Each cell gives legal returns followed by the subset also legal at both ±1 mm changes in initial ball height with identical commands. Tests used 1,451 historical opportunities in chronological order. The table counts each distinct public approach once across all four streams. Original openings were unchanged and excluded.

| Historical approaches | Distinct | CL2095 | Acquired, frozen | Acquired, updating |
|---|---:|---:|---:|---:|
| CL2100 | 439 | 396 / 377 | 413 / 391 | 414 / 394 |
| CL2109 | 814 | 732 / 697 | 775 / 743 | 776 / 749 |
| **Combined** | **1,253** | **1,128 / 1,074** | **1,188 / 1,134** | **1,190 / 1,143** |
| First follow-up | 74 | 71 / 67 | 73 / 72 | 73 / 73 |
| Second follow-up | 98 | 87 / 83 | 92 / 89 | 91 / 89 |
| Later follow-ups | 1,081 | 970 / 924 | 1,023 / 973 | 1,026 / 981 |

The updating arm gained **98** legal returns and displaced **36** previously legal returns. Stable returns gained 120 and lost 51. Omitting the single most favorable game in each comparison still left gains of 61 nominal and 67 stable. All 1,253 distinct preparations changed. No input was missing from the early forecast in the four complete streams. The inherited support adjusted 24 updating movements.

## What transferred and what changed during play

The frozen policy acquired 60 of the 62 net nominal returns. It uses a learned early estimate from the outbound ball and delayed requested opponent view, plus a learned posture and movement fitted against arm dynamics in earlier practice. The online version changes the optical readout for future opportunities. The chronological comparison starts both versions at 183 optical observations for each stream.

There were **1,049 new optical writes** over the four streams, including repeated prefixes. None needed censoring at the altered contact. Of the 1,253 distinct approaches, 928 had a later label. On those, height error against the later public estimate changed from 20.6 to 20.3 mm. Earlier updates changed a pre-contact joint command by more than 1e-7 on 1,251 movements. The median largest change within the movement was .0094 in normalized action units. The updates gained five nominal returns and lost three against the frozen arm. They gained thirteen stable returns and lost four. This is a small additional effect on these histories.

## Where the arm still struggles

| Prior movement family | Count | Prior legal | New legal | Prior stable | New stable |
|---|---:|---:|---:|---:|---:|
| High front | 93 | 74 | 61 | 60 | 40 |
| High rear | 137 | 130 | 131 | 118 | 126 |
| High rejoin | 162 | 157 | 160 | 150 | 157 |
| Low | 77 | 58 | 72 | 54 | 71 |
| Rejoin | 265 | 229 | 256 | 219 | 250 |
| Wait | 148 | 133 | 143 | 128 | 137 |
| Wide | 371 | 347 | 367 | 345 | 362 |

These are diagnostic groups from the old player. The proposed movement does not consume those labels. A second grouping by frozen optical height also showed lower performance on high balls. For predictions at or above 1.20 m, returns fell from 308 to 303 of 348. Below .95 m they improved from 163 to 177 of 189, and in between from 657 to 710 of 716. Median legal landing depth dropped from .577 to .495 m. The lateral spread of landing positions increased from .204 to .240 m in standard deviation. A next comparison should retain the earlier high preparation based on its public prediction and test the resulting successor balls.

## Joint motion and clearance

The matched comparison included 107,322 control steps. Command jerk divided by speed fell from 1,924 to 414 per second squared. Measured RMS speed fell from 1.50 to 1.34 rad/s, RMS acceleration from 23.0 to 19.3 rad/s² and RMS jerk from 1,372 to 1,146 rad/s³. Absolute jerk fell on every joint. Measured jerk divided by speed fell overall from 915 to 854 per second squared but rose on the elbow from 873 to 953.

Small measured reversals became more frequent. With a .001 rad/s minimum magnitude, rapid reversals summed across joints rose from 15.68 to 21.69 per second, concentrated during near-zero commands. At .10 rad/s the rate fell from 3.43 to 3.00, and at .25 rad/s it fell from 1.13 to .89. This is a mixed smoothness result.

The nominal updating replay recorded no negative distance in 1,040,534 geometry samples at 480 Hz. Minimum measured clearance was 11.72 mm. Twenty strike traces terminated before the entire 46-tick window. The frozen replay also recorded no negative distances, with a minimum of 12.60 mm and nineteen truncated traces. These checks cover the replayed segments only.

## Interpreting the result

The intervention starts eight ticks into recovery. The earlier opponent image request and assisted ball stream are still required. The arm chooses a shared posture from its estimate of the possible arrivals. A later readout gives joint positions, speeds and timing. The third comparison allows the readout to learn from later camera evidence for future returns. All versions are evaluated on the original public incoming prefix. Initial serves and opening returns are excluded. A changed return could produce a different next ball, and this experiment cannot measure that effect.

The direct policy was selected after development on 660 distinct CL2077 and CL2095 follow-ups. It gained 47 and displaced 21 legal returns there. Stable wins rose from 560 to 588. An alternative jointly practiced three bounce heights with a late correction. The acquired version added no nominal development wins overall. The high-forehand investigation also remains outside the tested installation. The [method](METHOD.md) details teacher access to simulator trajectories during practice, controls and limitations.

* Read the [predeclared comparison](TRANSFER.md), [dependency lock](lock.json), [controller](../../scripts/continual/shared_reach138_live.py), [packaged readout](deployment.npz), [adapter evidence](adapter.json) and [integration instructions](REPRODUCE.md).
* Inspect [development results](development-summary.json), [transfer results](results.json), [reversal magnitudes](reversal-test.json), [public observation strata and dependencies](audit.json) and [tests](../../tests/test_shared_reach138.py).
* The original streams were [CL2100 carry](transfer-2100-carry.json.gz), [CL2100 frozen](transfer-2100-frozen.json.gz), [CL2109 carry](transfer-2109-carry.json.gz) and [CL2109 frozen](transfer-2109-frozen.json.gz). Their names describe the players that produced the historical prefixes. Both new arms see every stream.
* [Decision row](decision.csv) · [Study file hashes](files.sha256) · [Earlier player](../cl2095_rally_continuation/README.md)

This study used no new games, protected starts or CL2120 histories. It left standard players, hardware and motor settings unchanged.

The [audit](audit.json) rechecked 677 dependency paths. Recorded process counters across the contributing outputs total 2,112.26 CPU seconds. This excludes compilation in child processes, tests, exploratory runs, some setup and serialization, and the audit itself. Eleven tests passed.
