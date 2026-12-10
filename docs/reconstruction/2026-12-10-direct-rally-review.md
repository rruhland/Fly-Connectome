# What would move the typical SO-101 rally to 30?

Across 116 distinct previously assigned full streaks, the retained direct arm returned a median of three balls. It paid 104 openings. Only 16 streaks reached ten. The largest gap is sustained play on lateral shots. The table aggregates the archived TT503 score once per assigned streak, with the agreed carry across opponent misses. [Source scores, native trace hashes and opponent identity](../../artifacts/tt530_role_crossover/opponent-ledger.json)

| Assigned opponent shots | Streaks | Opening returned | Reached 5 | Reached 10 | Reached 20 | Reached 30 | Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compact | 58 | 54 | 29 | 14 | 6 | 0 | 4.5 |
| Lateral | 58 | 50 | 16 | 2 | 0 | 0 | 3 |
| Combined | 116 | 104 | 45 | 16 | 6 | 0 | 3 |

Across those completed streaks there were 607 paid receives and 116 terminal playable misses, for an observed 84.0% return rate. As an illustration of the distance to median 30, a player with the same independent success probability on every ball would need to return about 97.7% of them for half of streaks to reach 30. Actual trajectories and shot difficulty are correlated, so the target is still measured on whole native streaks.

The 39-return direct record belongs to a different controller. That controller produced 36 in one continuous point and added three after winning it. On the same 24 fresh starts its median was two, compared with 2.5 for the retained player. Of the 39-return run, using only its improved opening produced six returns. Using only its later correction produced one. A movement changes the incoming ball the player must deal with next. [Record and replay](../../artifacts/tt527_shadow_replication/README.md) · [Same-serve crossover](../../artifacts/tt530_role_crossover/README.md)

## What has carried into real games

- **Learned direct body control.** Reusing the seven-frame camera and joint readout and learning the remaining motor correction improved the fresh median from three to 3.5. It also corrected all four missed openings on a separate older panel. The deployed pupil issues joint increments each control tick. Its original training includes coached examples and inherited timing rules. The expensive mentor reached 112 in native physics. [Direct controller and retention](../../artifacts/tt503_factored_servo/README.md) · [Teacher witness](../../artifacts/tt476_teacher_witness/README.md)
- **A correction learned from experience.** After 45 seconds of simulated experience and six changed receives, a carried player legally returned an identical incoming ball that the player reset between games missed. Across fresh games the learned policy spoiled a different legal opening and shortened the median. The correction was learnable. Transfer without losses remains open. [Carried versus reset](../../artifacts/tt526_online_return/README.md)
- **An identified sensory error.** On fixed-action replays, a fresh stereo exposure between usual camera frames reduced mean post-bounce position error from 30.3 to 1.2 mm on 12 relevant clocks. Changing only those available observations produced 23 legal returns versus nine in eight historical full points. Three lengthened and five tied. The compute cost was 21.5 ms per 16.7 ms control interval. [Paired points and replay](../../artifacts/tt536_interleaved_vision/README.md)

## Where progress has been lost

- **A physical hit is often already possible.** In the direct controller's original 24-game evaluation, 22 terminal faults involved blade contact and 14 landed on the arm's own side. Practicing contact alone leaves outgoing flight and the next receive unresolved. [Contact audit](../../artifacts/tt503_factored_servo/README.md)
- **A correction learned under one incoming flight can spoil another.** A new whole-arm movement repaired four of eight previously failed natural arrivals on a 16-arrival test, lost two of eight paid arrivals, and earned the same seven follow-up returns. Changing its amplitude with a learned speed-dependent rule subsequently repaired none of six held misses. Repeating this pulse search has low value. [Matched physical trials](../../artifacts/tt533_coupled_movement/README.md) · [Reward-optimized follow-up](../../artifacts/tt535_continuous_pulse/README.md)
- **Learning to imitate the teacher more closely can reduce play.** A student-aligned mentor legally returned all 30 practice balls and made its actions easier for the pupil to approximate. The resulting pupil returned 34 versus the original's 59 on ten fresh starts. Extra examples, a higher average rally, or a single spectacular recovery alone make weak grounds for replacing the retained policy. [Teacher and deployed pupil](../../artifacts/tt513_consistent_teacher/README.md)
- **Protecting the opening leaves the rest of the rally exposed.** A camera-only correction preserved all 64 paired openings over three panels. In its prospective 24 it scored 87 against the original's 103, median 2.5 against three. The same intervention made one streak 3→19 and another 16→1. [Native positive and negative replays](../../artifacts/tt534_camera_selector/README.md)

The next investment is in getting the right visual input to the actor at the time it moves, and using that signal to learn the motor response after a bad landing. Judge each by real full streaks, separately on lateral and compact arrivals. Keep the current motor checkpoint available for retention. The most informative training improvement would be an earlier legal save that also increases the chance of paying the opponent's ensuing reply across independent starts.

## What happened when we changed vision

The motor weights were identical across all four fresh roles. Each role played the same 24 assigned starts against the reactive TT478. The lower-cost forecaster learned its apparent bounce surface and velocity change from ten observed rebounds, with no additional camera frames at run time. The selective camera took additional real stereo exposures on the visually observed approach. [Fresh camera comparison](../../artifacts/tt537_dense_streaks/README.md) · [Learned rebound comparison](../../artifacts/tt541_half_frame_streaks/README.md)

| Observation available to the direct arm | Fresh median | Fresh zeroes | Total | Longest | Median on 24 older starts | Older zeroes |
|---|---:|---:|---:|---:|---:|---:|
| Original outside stereo, 30 Hz | 1 | 4 | 109 | 22 | 4 | 0 |
| Learned missing half-frame, 30 Hz | 2.5 | 3 | 109 | 14 | 4 | 1 |
| Actual stereo every control, 60 Hz | 3 | 2 | 106 | 14 | — | — |
| Actual extra stereo on visually detected approaches | 4 | 4 | 144 | 37 | 2.5 | 3 |

The strongest fresh camera result also produced the largest retention loss. On the older panel, three previously legal lateral openings all became touched shots landing on the arm's own half. The learned 30 Hz estimate produced three true same-ball rescues on the fresh panel, two on the second return. Its fresh lateral total fell, and it lost one formerly legal opening on the older panel. A stronger model needs to use the new observations while preserving the movements that already land reliably. [Earlier skill check](../../artifacts/tt542_shutter_retention/README.md) · [Cheaper model's prior cohort](../../artifacts/tt541_half_frame_streaks/retention/results.json) · [Watch the lateral 0→19 comparison](../../artifacts/tt537_dense_streaks/lateral-19-native.mp4)
