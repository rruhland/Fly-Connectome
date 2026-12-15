# Why requesting a higher strike sometimes lowered the blade

15 December 2026. CL039 and CL040 experimental record. These are isolated native replays on the [CL026 stand](../../artifacts/cl026_stand/README.md), using the 83 higher TT2052 arrivals and the 27 higher rapid arrivals from [CL028](../../artifacts/cl028_body_transfer/README.md). No fresh matches or changes to the standard player. This note preserves the measured findings separately from the local run data. Recheck the arrays before using these figures to promote a controller.

## Did pitch explain the failed lift?

[CL030](../../artifacts/cl030_reach/README.md) moved the commanded reference up but also changed face angle at contact. CL039 uses the TT1065 optical arm model's vertical tangent and an angular sum constraint on shoulder, elbow and wrist. Solve for a minimum-norm adjustment at the TT2051 center for all combinations of 0, 60 and 120 mm and 0, +0.14 and −0.14 rad. Pair the eight nonzero movements with a common rotation in three-joint space drawn by SciPy Rotation.random with random_state 39001. Scale each pair together so no component exceeds 0.60 radians. Keep the original ramp timing and limits. The local method picks the action with most nominal awards among the twelve nearest TT2034 mirrored optical keys on TT2052. The fixed method counts all 83. Break ties in the listed order with height as the outer loop. Only evaluation uses sensitivity to ±1 mm in ball height at commitment.

| Higher approaches | Legal | Also legal at both offsets |
|---|---:|---:|
| TT2052 original | 46/83 | 35 |
| TT2052 best available per shot in hindsight | 67 | 51 |
| TT2052 best rotated in hindsight | 57 | 48 |
| Rapid original | 8/27 | 8 |
| Rapid best available per shot in hindsight | 9 | 9 |
| Rapid best rotated in hindsight | 11 | 11 |
| Rapid fixed | 7 | 7 |
| Rapid local | 9 | 9 |
| Rapid fixed rotated | 8 | 8 |
| Rapid local rotated | 9 | 8 |

The local method recovered arrival 20 and kept all eight previous paired wins. This exhausted the available reliable gains from these movements. Across 57 matched hits, adding 0.14 rad at 60 mm reduced mean absolute face elevation difference vs the original to 3.02° from CL030's 4.88°. In an exploratory comparison the 60 mm pitch-preserving request lowered the blade by a median 38 mm on 16 rapid noncontacts at each movement's own closest approach or hit. Stop the bank. It failed to cover five new paired rapid cases or outperform random directions. The simulation took 46.96 CPU seconds over 2,938 trials.

## Did evaluating each stroke at a different time cause the reversal?

CL040 repeated the original and 60 mm pitch-preserving actions. A third probe moved the shoulder increment to the elbow, retaining the same wrist change. Sample all at the same time, two control periods before the TT2034 predicted contact rounded down, capped at 30 completed commands. Every case had all three readings before contact. The optical arm model converted issued references and encoder readings separately into blade center heights. Report the median change from the original movement in each group, in mm.

| Original stroke | N | Shoulder reference | Shoulder achieved | Elbow reference | Elbow achieved |
|---|---:|---:|---:|---:|---:|
| Rapid miss | 16 | +51 | −73 | +32 | +23 |
| Rapid contact | 11 | +51 | +3 | +28 | +26 |
| TT2052 miss | 12 | +57 | +48 | +32 | +21 |
| TT2052 contact | 71 | +57 | +28 | +32 | +30 |

On rapid misses the median additional shoulder reference was 0.302 rad and the median extra measured movement was 0.025 rad. The wrist moved −0.358 rad for a median reference change of −0.335 rad. Only one of 16 blades rose with the shoulder intervention, compared with twelve using the elbow. Unequal tracking explains why a reference model could get even the direction wrong. Identifying the physical cause of the tracking discrepancy requires further work.

The elbow alternative earned eight nominal and six paired returns on rapid. It gained two paired and displaced four relative to the original. Only one new paired return was outside CL039's structured bank. On TT2052 it earned 54 nominal and 36 paired. Stop this intervention. The 454-trial audit used 21.82 CPU seconds, then 24.49 on recapture with initial readings and planned controls saved. The second capture matched every original array exactly.

## Follow-up for continual learning

CL041 asks whether earlier ordinary movements predict the direction of an unplayed intervention. Use only the original executed stroke's encoder trajectory for training. Predict before each new stroke using the initial public measurements and integrated commands. Compare carry, reset, frozen, separate outcome signs, a global learner and constant rate and reference controls. Keep gains in predicting body movement separate from gains in actual legal returns.
