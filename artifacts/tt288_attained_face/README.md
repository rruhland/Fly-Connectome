# TT288 · Bringing the ball near the blade did not teach a usable strike

Six closed-loop trials changed the actual motor commands on two unchanged low arrivals. None earned a legal return. On 11500, the entry adjustment moved the blade into a real rim contact. Adding the late launch adjustment still left rim contact and made the outgoing ball travel backward faster. On 4944, all three policies issued different commands but moved the blade by only about half a millimeter at the stock crossing. Neither a changed command nor a recovered touch establishes the skill.

## Why measure face entry and launch separately

Ten exact replays took the six TT278 arrivals missed by both banks, both versions of the 10969 same-ball rescue, and both banks' TT276 9550/1 same-ball contact faults. 14411 was not used. All six no-contact balls crossed the stock racket's moving front plane **111–161 mm** radially from the center of the **76 mm** disk. This includes two apparently close low misses with only 4–6 mm minimum clearance to the disk and ball envelope. At that moving face plane, their gaps to the proper face were still 35–42 mm. The face-plane proxy uses the actual ball radius and racket half-thickness. It is not itself a collision event. All six had intervals in which paired independent 30 Hz camera forecasts agreed and the evaluation-only forecast error was below 14 mm at the future crossing, with 80–230 ms of lead. None of these retrospective facts establishes that a chosen live motion could reach the ball from its instantaneous joint state.

| Exact physical comparison | Radial distance at the front plane | Result |
| --- | --- | --- |
| TT278 10969, before vs after | 145 → 62 mm | Untouched → paid, face alignment ≈1 |
| TT276 9550/1, entry vs carried | 75 → 65 mm | Two nearly face-aligned contacts, neither paid |

The 9550 departures reached about +3.4 m/s forward in both versions but gained only +0.71 and +1.83 m/s upward, both ending on the own half. An inboard, nearly normal contact can still be ineffective. Conversely, TT278's 4944 already found early nominal legal plans but never came close enough to the moving physical face. There is evidence for separating visual interception, attained contact and outgoing legality, not for pooling a fixed signed effect across low or wide arrivals.

## One shared physical test

Both real balls used the same fitted factors. The prior paid 10969/0 and 9550/2 public observations gave an optically inferred paid inboard offset of 65 mm, a face pitch of 0.552 rad and a typical reached forward blade speed of 0.711 m/s. Those are observed templates, not mapped native hit timestamps or desired destinations. The early factor used a consistent pair of public ball estimates and own encoder geometry to request a direct joint shift toward an inboard intersection. The late factor sought the paid local pitch and forward phase, using the arm's sensed current motion. The three tested policies differed only in which factors were enabled. The shared cue fired with about 133 ms of estimated lead on 4944 and 220 ms on 11500. Live sector, seed, native contact, future ball state and reach certificates were not inputs. All dynamics, motor limits and opponent behaviors were stock. The ball identities matched the archived control exactly.

| Ball and measured outcome | Stock | Entry only | Launch only | Both |
| --- | ---: | ---: | ---: | ---: |
| 4944 front radial distance | 111.47 mm | 111.82 mm | 111.20 mm | 111.82 mm |
| 4944 changed ticks / touches | — / 0 | 11 / 0 | 7 / 0 | 11 / 0 |
| 11500 front radial distance | 117.60 mm | 96.19 mm | 122.19 mm | 106.81 mm |
| 11500 changed ticks / touches | — / 0 | 14 / 1 | 9 / 0 | 16 / 1 |

Every active trial was a natural 0 near / 1 far loss. The maximum possible three alternating returns was a practice ceiling, not a claimed complete-match transfer test. On 11500, entry-only achieved a blade displacement of about [−60, +48, −5] mm at the stock crossing clock and reduced the actual radial miss by 21.4 mm. The touch was still a rim failure. Its force-weighted alignment with either face was 0.144 and separation velocity was `[+.57, −.37, −3.09] m/s`. The combined factor moved the same body but produced poorer face entry and separation `[−.49, −2.55, −1.79] m/s`. The independent fixed-camera stereo reader recovered the combined backward departure `vy = −2.50 m/s`. The first rim failure lost optical coverage at contact. It remains unlabeled for optical learning. The fixed estimator did not hallucinate an outgoing flight on the no-contact tapes, which remained unresolved under its criteria.

On 4944 all three achieved center changes were around or below 0.51 mm at the shared clock. Entry-only and combined reached the same local blade state there even though actual commands changed. This is an important negative result for learning from command-space differences as if they were differences in realized task-space action. The booked 6426 complete transfer game was not run because neither practice ball paid. Independent stock hardware replays verified all commands, native placements, events and 4,392 CAD frames with no penetration.

## An earlier, measurable criterion for harder physical practice

The next useful proximal task is **a positively timed, inboard face crossing with a usable outgoing ball**, not a lower target or less lateral width. Require two independent post-bounce RGB observations to support the same prospective encounter interval. Use the current public encoders and the measured duration of a *previously reached* moving-face segment to bound when that segment can become available from the current body state. Require positive axial closure and an uncertainty-inflated radial bound no larger than about 61 mm, leaving 15 mm inside the face. Also require positive time slack on both optical forecasts. A well-tracked ball with no attained route should not count as teachable at that clock, and a well-reached pose not entered by the ball should not count as a contact.

In a future comparison the same powered opponent could use a practice-only delivery rule to produce physically slower or higher neighboring post-bounce flights within the same lateral family. The learner gets the actual images, encoders and referee output, not the modified request or a native reach label. Increase one demand at a time, such as shorter time slack or lower face entry, only after distinct real releases produce inboard visible deflection, a legal return and a physically powered reply. Keep optical uncertainty and failed through-flights in that log. Do not select a wider-court evaluation by proximity, training labels or touch. Normally paced complete rallies remain the transfer test. This proposal is separate from simply exposing the incumbent to more narrow offers. Tebbe et al. used attained racket state as an economical action representation on a physical KUKA arm. Kormushev et al. learned different cooperating phases of a real arm–object interaction. TT288 used their separation of functions as inspiration, not their training method or their hardware. [Physical table-tennis project](https://arxiv.org/abs/2011.03275) · [Robot motor coordination project](https://calinon.ch/papers/Kormushev-IROS2010.pdf)

- [Preassigned native replays](audit-plan.json) · [Geometry, public frames and encounters](observed-paths.json.gz)
- [Sealed active factors and fitted lesson](factor-plan.json) · [All six outcomes](factor-results.json) · [Independent physical and signed optical proof](factor-proof.json)
