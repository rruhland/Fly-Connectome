# CL2011 · A smoother first lift cost the next one

**Keep CL1992 as the reference.** With weaker contact, reducing early shoulder movement improved the number of drops that produced a powered opening under every modeled settling direction from 56 to 68 out of 96. Across all three directions it displaced 11 of 12 powered pairs and gained none. A separately fitted correction reduced rapid measured turns further and made no pairs. Neither correction sustained weak repetitions without a favorable disturbance.

[Protocol](PROTOCOL.md) · [Earlier reissues](diagnosis.json.gz) · [Practice](PRACTICE.md) · [Locked comparison](COMPARE.md) · [Report](report.json.gz)

## Weak rebounds

Twenty-four independent development installations each received five drops under each of three matched conditions. Minus and plus apply opposite signs of the same simulated response following a stop or reversal of shoulder motion. Zero removes that disturbance. The three copies share the release conditions and camera noise, and experience each prior offer independently. These modeled disturbances are sensitivity tests. Their signs and amplitudes on the physical arm are unknown.

On first drops every control made 33 powered returns on 72 offers. Each later offer starts at independently restored stationary Ready. Simulated paired cameras provide delayed proxy measurements and an unoccupied view. Only guarded public measurements from completed offers persist. No movement calibration. The table covers [all 288 later offers](weak.json.gz), including nine waits and three late activations. Each run starts at impact two. Count local upward speed above 50 mm/s and at least 45 mm of rise before expiry. Strict counts require 50 mm. No first impact was powered and no run reached three.

| Method | Openings | Pairs | Returns by sign − / 0 / + | Total | Strict total | Strict pairs |
|---|---:|---:|---|---:|---:|---:|
| [CL1992](../cl1992_edge_return/README.md) | 214 | 12 | 90 / 73 / 63 | 226 | 161 | 8 |
| Shoulder correction | 227 | 1 | 80 / 73 / 75 | 228 | 161 | 0 |
| Shoulder after one valid update | 227 | 0 | 77 / 74 / 76 | 227 | 164 | 0 |
| Frozen from Ready | 131 | 1 | 46 / 44 / 42 | 132 | 92 | 0 |
| [Population fit](fit.npz) | 225 | 0 | 71 / 76 / 78 | 225 | 157 | 0 |

* **Minimum across signs.** Shoulder gained 13 openings and displaced one vs CL1992 on the same 96 underlying offers. Net +12, +10 excluding its best installation. The descriptive 95% interval across 10,000 matched resamples of whole installations was +4 to +21. At 50 mm, 29 to 40. No control produced a pair on the same offer under every sign.
* **All signs.** Shoulder gained 21 openings and displaced eight. All 11 lost pairs came from five installations under negative settling. Total +2, −1 without the best installation, interval −11 to +16. Positive settling gained 16 openings and displaced four. The zeros tied at 73. The pilot's two positive pairs did not repeat.
* **Continual learning.** On offers two through five, shoulder reached 59, 58, 59 and 52 returns vs frozen 36, 28, 36 and 32. The 96-return gain over frozen included 99 new openings and three lost. One prior update alone reached 59, 57, 58 and 53. Further updates added just one total, interval −5 to +7. Against CL1992 updating on the same schedule the gain on offer two was zero. The result primarily supports using the first experience.

## Timing of the lost pairs

The [shoulder correction](../../scripts/continual/small_wave.py) subtracts at most two counts per read during a visible descent near Ready. Public evidence of lower rebound and slower pitch response increases the weight. The original rate, braking, receipt and expiry rules remain. The [fitted motor](../../scripts/continual/small_wave_practice.py) learned 30 additional sensitivities by gradient-free rank selection over 76 rounds of 14 matched practice offers, each under all three signs. Simulated impacts enter the offline objective and scoring only. The simpler shoulder term was selected on the [pilot](pilot.json.gz). Earlier fixed-target reissues under changed response are diagnostic only.

On the 279 activations, 123 CL1992 movements reached the shoulder disturbance trigger before impact one vs zero with the shoulder correction. This is the trigger condition, including the zero-amplitude arm. With positive settling the median local speed at impact one improved from −41.7 to −19.8 mm/s. With negative settling it fell from −2.7 to −20.5 mm/s. Across 279 matched second impacts the median paired speed change was +9.4 mm/s. Across 253 matched third impacts it was −12.0 mm/s.

All 11 lost pairs kept the first powered hit. One lost third contact altogether. On the ten others, median initial rise fell from 73.7 to 66.6 mm. The second contact arrived at 438 vs 448 ms and the third at 650 vs 678 ms. At that third contact the median upward speed fell from 292 to 213 mm/s and rise from 54.6 to 36.7 mm. These are descriptive medians of the lost pairs with three contacts before expiry. Of 227 openings with the shoulder correction, 182 next impacts were fast enough but too low, 27 too slow and 17 absent. Test how to retain upward motion for an earlier subsequent contact using observed rebound timing.

## Movement and recovery

Weak offers two through five, averages at 30 Hz over the full two seconds. Entries show issued / simulated measured values. Held blade travel is mean / maximum over the 500 ms after active commands end, on activations only.

| Method | Speed rad/s | Jerk rad/s³ | Jerk per speed s⁻² | Rapid turns/s | Held travel mm |
|---|---|---|---|---|---|
| CL1992 | .193 / .156 | 122 / 70 | 613 / 433 | 2.42 / 2.61 | 2.87 / 14.10 |
| Shoulder | .190 / .153 | 117 / 66 | 602 / 417 | 2.29 / 2.28 | 2.67 / 13.39 |
| Population fit | .186 / .152 | 109 / 60 | 571 / 385 | 2.21 / 2.06 | 2.69 / 12.72 |
| Frozen | .227 / .164 | 151 / 88 | 647 / 518 | 6.69 / 5.33 | 7.79 / 29.86 |

Over the first 15 active reads with measured speeds within 10%, shoulder vs CL1992 jerk per speed was 555 vs 602 at shoulder, 391 vs 389 at elbow and 408 vs 412 at wrist pitch across 256, 252 and 245 matched offers. Pan and roll stayed fixed. The [analysis](../../scripts/continual/small_wave_report.py) checks contacts against a second reissue and reports all axes, eligible triggers, timing and signed pitch travel over one read before each of the first four contacts.

## Ordinary response and changes

On [30 ordinary histories](ordinary.json.gz), all controls made 40 returns on the first offers. In 150 later offers with nine waits, shoulder reached 272 vs CL1992 270, once 278 and frozen 202. Shoulder reached 139 openings, 60 pairs, 34 triples and 21 fours vs 138, 59, 34 and 21. Median one, maximum six and no eights. Both additional returns came from 75 nonweak fitted offers, 125 to 127. Two pairs gained and one displaced. The gain vanished without the best installation.

On [12 more histories](change.json.gz) the unannounced switch from weak to lively contact or vice versa lasted three drops, then the original law returned for three. Shoulder scored 47 / 46 / 41 across original, changed and restored stages vs 46 / 46 / 42 for CL1992, 46 / 31 / 57 for one update and 43 / 49 / 39 frozen. On the first changed and restored offers, shoulder reached 12 and nine vs ten and 20 for one update. Later observations helped on the changed stage relative to one update, but the gain disappeared on restoration.

## Reproduction and limits

From the repository root run `bash artifacts/cl2011_small_wave/reproduce.sh --check` to verify [files](files.sha256), [inputs](inputs.sha256) and [tests](../../tests/test_small_wave.py). For regeneration in an isolated checkout, retain the Markdown and shell files here, the CL2005 dependencies and the CL2002 environment. Run the same script without arguments with generated CL2011 data absent. Timings and archive hashes can vary.

Completed numerical work took 193.16 CPU seconds on CPU 1 excluding tests, inspection and compiler subprocesses. The interrupted earlier practice logged another 33.9 CPU seconds before reset. No standard player, hardware, launcher, motor settings or protected evaluation changes. These are simulated development releases with proxy observations and independent Ready resets. They provide no evidence of safe physical operation, transfer from table play or automatic recovery to Ready.
