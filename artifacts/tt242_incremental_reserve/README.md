# TT242 incremental selection of a modest early joint reserve

TT238 established that one publicly timed reserve could turn two selected boundary misses into legal, powered exchanges. Both contacts were on the rim, and one used the net legally. TT235 showed that issuing the larger preparation across ordinary games was costly even after the actor gave control back to stock. TT242 asks a distinct question. Can the arm learn when to use the modest reserve from genuinely encountered hits and misses, then improve whole games on new draws and different measured releases?

- Play 20 prespecified, uncapped-in-practice games in one continuous learning history with the unchanged TT37 **legacy reach** opponent. Every reception gets one independent continuous placement draw. The requested lateral range is only −.28 to +.28 m. This is not the full table used in the separate opponent project.
- Keep the same physically attained TT180 ordinary motor bank frozen. On each visible outbound crossing through y = +.64 m, a stock-camera and encoder settling gate allows either stock or the exact TT238 five-joint reserve. The learned governor does not get the next target, release ID, seeds, privileged pose, or a native teacher continuation. The ordinary gripper and estimates remain active. At 20 controls with an observed usable inward forecast, or 26 regardless, stock resumes from the actual body and sent reference.
- Compare supported local official legal-return rates learned from real physical practice. Recency-bounded memory uses only public outgoing stereo x/z/speed, joint encoders at the crossing, actual assigned choice and its probability, and whether the next legal offer earned a legal return. Training explores both alternatives. No legal incoming offer receives no motor label. The selector changes immediately after actual referee settlement, including within the same game. Video or simulation batches are not training examples.
- Freeze this selector after 20 games and compare against unwrapped stock on ten different measured releases, matched on newly drawn opening and reply streams. All assignments count and paired comparisons retain actual incoming equality separately from later physically divergent play. Both learning and assessment use the ordinary 240 alternating-return safety ceiling, not a short-return training cutoff.

## Credit clock preflight

The first preflight game's opening was physically returned, but the adapter had discarded the selected preparation when the replayed opening launch itself legally landed. That landing is not the near learner's paid return. A later leg can also start before the previous stroke legally lands. The corrected clock indexes each pending outward cue by the number of public far legal landings so far. An official far landing attaches only to its own cue, the next motor reward finishes only the accepted prior cue, and an unoffered cue remains censored. The two completed preflight tapes and their original protocol are preserved, but neither tape nor its labels entered the corrected learner. Every prescribed release, measured flight and opponent draw stayed unchanged. The corrected experiment started again from an empty reserve selector. [Preflight tape](preflight-clock.json.gz) · [Preflight protocol](preflight-protocol.json) · [Corrected sealed experiment](protocol.json)

The corrected experiment saved three games, then the completion checker rejected a real net fault in game 4 because a net separation at the exact terminal microtime followed the point event in the log. The retained trace ends naturally at step 309. The adapter now reads the terminal referee event after verifying the full score trace, which already accepted trailing same-time separations. Physical play, decision inputs, learner state, the first three complete games, and all assignments are unchanged. [Terminal trace](terminal-preflight.json.gz) · [Earlier completion check protocol](pre-terminal-protocol.json)


## Completed practice

The 20 uninterrupted games scored **87 own / 106 opponent** returns. Median 2.5, four zeros, seven games with at least five, and one with at least 15 (best 16). The two practice halves scored 52/61 and 35/45. These halves have different assigned releases and are not a causal learning comparison.

The arm settled 104 actual labels. Reserve was issued in 59 of 105 choices. Of 58 associated legal offers, 50 paid and drew a real powered legal reply. Stock paid 36 of 46 credited offers. One reserve opening drew no legal incoming ball and donated no motor label. All 58 credited reserve starts preceded the corresponding actual far strike. The learned rule preferred reserve on 17/61 eligible cues in the first half and 41/44 in the second. Different incoming shots and selection exposure can change these raw reward rates, and late support concentrated heavily on reserve. These are practice observations, not a transferable gain or evidence that comparing public contexts beats a fixed global mixing rule. [All timed practice actions and selector snapshot](practice.json.gz) · [Incremental credit replay](credit-audit.json)

## Held test on ten different measured releases

**Do not promote the reserve selector as a more consistent player.** The total rose by five, but the median and count reaching five fell. Five games improved, four shortened and one tied. The paired release bootstrap interval for mean change was −4.9 to +6.0 returns. The first five dropped 39→21 and the second five rose 23→46. Removing the single +19 game reverses the aggregate gain.

| Frozen policy | Own / opponent | Median | Zeros | At least five | At least 15 | Best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unwrapped stock | 62 / 72 | 5 | 1 | 6/10 | 1/10 | 16 |
| Learned reserve or stock | 67 / 77 | 4 | 1 | 5/10 | 2/10 | 23 |

The learned rule issued reserve on **74/76** recognized cues, including every recognized later cue. This was largely reserve deployment, not successful fine-grained context selection. A same-dose context-blind control did not run. Of 11 exactly matched actual incoming balls, ten paid in both arms and one missed in both. **No previously missed identical incoming became a return.** The new policy missed both strict low-center offers it encountered, using the common deep receiving plane. Stock encountered none in these held games.

The largest positive point grew from 4 to 23. The largest loss shrank from 16 to 1. In both, the same actual opening was paid by both arms. Reserve changed the physical departure of that successful stroke, after which the realized reply diverged even though the far player's requested aim was the same. This is an effect on the unfolding rally, not evidence that the learner can now hit a physically identical missed ball. The policy measures immediate legal bounce, not whether that bounce sets up a manageable return. [Full paired action and referee tapes](held.json.gz) · [Matched and whole-game results](summary.json) · [Decision chronology and actual departure changes](credit-audit.json)

The two versions of the two largest opposite score changes, plus the longest practice game, reproduced their exact referee events from the issued commands with no controller or cameras. All five actions-only launches had zero arm penetration across 49,330 sampled native CAD states. All 40 practice and examination points ended naturally without reaching the safety ceiling. The policy overlay used 2.97 extra CPU seconds for public stereo and selection over the ten learned held games. [Exact replays and native clearances](native-witnesses.json)

Both full cohorts finished before an output-only adapter mislabeled the learned arm when calling the original TT235 report. The completed tapes and checkpoint were retained without rerunning either cohort. Only the reporting alias and offline replay docket changed. [Pre-reporting protocol](pre-reporting-protocol.json)

The next useful test would learn small coupled arm and wrist corrections after a coherent public inward track starts, where the receiving direction is better observed and exact incoming comparisons are possible. Separately check whether how a legal stroke leaves the blade improves the next exchange. Neither another fixed joint reserve nor the two narrow prior drills establish better routine play. This result applies only to the **bounded legacy** opponent, not full-table or match-long success.

## Reproduction

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 8 python -u -m scripts.experimental.tt242_incremental_reserve all
python -m scripts.experimental.tt242_credit_audit
python -m pytest -q tests/test_tt242_incremental_reserve.py
```
