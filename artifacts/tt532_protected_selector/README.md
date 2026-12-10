# TT532 · Protect the first eligible receive before changing a later return

TT528's randomized two-receipt test found actual downstream gains and losses with stock back in control on the reply, but its held selector lost four previously paid openings. TT530 independently verified that a first-eligible visual exemption could keep the opening trajectory identical. TT532 combines the protection with the **frozen** TT528 dose and learned aligned-context selector. It does not learn a new threshold, update the treatment from the evaluation games, or claim that earlier successful alternative trajectories will still be accessible.

The protected arm identifies its first original eligible cue once per normally served point and plays stock on that receipt, without opening a treatment window. That skipped receipt does not block a new decision on another receipt. Later it uses exactly TT528's phase, aligned-context gate and +.04 separated-reference pose option. Every later **enrolled** receipt, including one assigned stock outside the learned context, forces the next real response back to stock until that response settles. Only genuine legal returns earn +1, including winners not answered by the far player. The opponent, mounts, scoring and win carry are unchanged.

**Timing input.** TT528 and TT532 are interactive teaching/evaluation scaffolds. In addition to the ordinary camera/body packets, their live trigger knows whether the **public far legal bounce has already been announced**. The mode ends after the own public legal award, and waiting for an actual stock reply to settle also uses public scoring. The policy never reads hidden simulator timing or coordinates, but it is **not camera/body-only qualification**. A separate camera-only timing test is required and this experiment does not count it as done.

## Reused 16-start development comparison

| Complete ordinary streaks on existing TT528 held starts | TT503 archive | First protected + frozen later selector |
| --- | ---: | ---: |
| Legal returns | 60 | 55 |
| Median | 2 | 3 |
| Zero-return streaks | 1 | 1 |
| At least five returns | 4 | 3 |
| Longest | 18 | 12 |

Five streaks lengthened, two shortened and nine tied. All 16 signed opening outcomes matched exactly, through **2,004** initial commands and the complete referee history through each first paid or lost receive. All 15 originally paid openings kept their exact performance. The controller actually issued material corrections on 21 later receipts across ten streaks. It repaired one exact missed later target at 5931/2, with an actual powered answer and another stock legal return. At 6203/2 and 5339/2, both branches paid the exact initial target and the real subsequent stock outcome changed from fault to legal. A reverse subsequent loss occurred at 3723/4. These are matched initial targets, not an assertion that the induced replies were identical.

The two original TT528 positive exact continuation cases did **not** transfer automatically. 3323's first receive was explicitly protected. The other result, 8907's second physical receipt, was its **first visually eligible** published receipt and was also explicitly protected. Both exact target inputs still reached the arm; neither received the previously beneficial change. The same point ran 1→1 and 2→2, respectively, against stock. This is the expected cost of choosing first *eligible* protection and cannot be recovered from score-splicing previously observed later branches.

Development met the registered median/gains/zeros criterion and the alternate matched-continuation criterion. The same frozen selector was then played on all 24 independently reserved new starts with an ordinary TT503 comparison.

[Preassigned protocol](protocol.json) · [Reused development games and physical match ledger](development.json)

## Fresh 24-start test

| Untouched complete streaks | Ordinary TT503 | Protected frozen selector |
| --- | ---: | ---: |
| Actual legal / offered | 163 / 187 | 145 / 169 |
| Powered returns | 163 | 144 |
| Pooled median | 4 | 5 |
| Compact median | 9 | 6 |
| Lateral median | 3 | 2 |
| Zero-return streaks | 2 | 2 |
| At least five returns | 11 | 13 |
| At least ten returns | 6 | 4 |
| Longest streak | 24 | 23 |

Eight streaks improved, eleven shortened and five tied. **Do not promote.** The pooled median improved by one, but both width-specific medians declined, total legal returns dropped by 18, and more actual points shortened than lengthened. The registered breadth criterion fails. The 48 role runs covered 51 points and 504 CPU seconds. Both roles retained their ordinary pre-play no-feed and its next assigned normal serve. The protected arm earned full credit on one legal winner before another normal serve. The result is not explained by counting an unanswered legal winner as a fault.

All 24 starting streams again preserved the original signed and score history through the first actual received outcome, across 25 common native points and **3,073** opening control clocks. All 22 shared previously paid first receives stayed exactly paid. Material later actions actually occurred on 60 of 169 received balls across 21 different protected streaks. That activity is evidence against a vacuous stock-only guard, not evidence that every later ball remains the same across the altered games.

At exact later inputs with matching signed prefixes through the far strike, changing the target move did not newly pay or lose any target. It did change the subsequent actual stock return. Two new returns occurred after exact targets **11225/2** (streak 2→6) and **7465/4** (4→5). Five earlier stock follow-ups went the other way on **10297/2, 4345/4, 10441/2, 2905/4 and 6745/2**. In these matched comparisons both branches paid the common target and both actually received the next reply. The outgoing interventions could change that reply's physical trajectory. Therefore the evidence is changed skill continuation after a **common earlier ball**, not a same-ball late repair.

The independent action-only proof reissues the first fresh positive and negative continuations (11225 and 10297). All four event and placement tapes match, with 18,173 clearance checks and no penetrations. Unmodified TT503 reproduces all 390 issued stock controls from the target award through the subsequent settlement on the same observed camera, body and reference inputs. Other exact score losses and gains, including 20→3 on 8793 and 5→23 on 3465, remain in the endpoint scores regardless of whether they can be attributed to a single later window.

**Decision.** Preserve the original opening result as a robust benefit of the guard, but retain TT503 for general play. Adding the already-frozen later policy did not reliably protect enough established downstream returns, even though it rescued two true reaches on independent starts. Do not retune this threshold on the 24. The next candidate needs genuinely better later action choices, not a fresh rhetorical treatment of the same returns.

[Fresh full score vectors and exact opening/later matches](fresh.json) · [Independent native continuation proof](fresh-continuation-proof.json)

## Reproduce

Use the project Python, EGL, `PYTHONPATH=.:src` and single-threaded BLAS.

```sh
python -m scripts.experimental.tt532_protected_selector development --core 2 --part 0 --parts 2
python -m scripts.experimental.tt532_protected_selector development --core 4 --part 1 --parts 2
python -m scripts.experimental.tt532_protected_report development
python -m scripts.experimental.tt532_protected_selector fresh --role stock --core 2 --part 0 --parts 1
python -m scripts.experimental.tt532_protected_selector fresh --role protected --core 4 --part 0 --parts 1
python -m scripts.experimental.tt532_protected_report fresh
python -m scripts.experimental.tt532_native_witness --core 4
python -m pytest -q tests/test_tt528_next_receipt.py tests/test_tt532_protected_selector.py
```
