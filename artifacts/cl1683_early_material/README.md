# CL1683 · How soon can we see the material change?

**A useful optical distinction arrives about one read sooner, after the opening has largely been decided.** On the eight weak releases where [CL1679](../cl1679_arrival_transfer/PROTOCOL.md) lost guaranteed first lifts, a two-point estimate identified all eight correctly. Seven had already lost every compatible opening that could restore a guaranteed first score. The remaining one could already be rescued by the original continuation choices.

[Protocol and prior inspection](PROTOCOL.md) · [Optical audit](../../scripts/continual/early_material.py) · [Records](results.json) · [Supplement](BOUND.md) · [Bound](../../scripts/continual/early_material_bound.py) · [Grid lookups](bound.json) · [Tests](../../tests/test_early_material.py)

## What can the arm know?

The simulated restitution enters the [velocity change at impact](../../scripts/continual/flexible_desk.py#L110-L137). Hold everything else equal, including motor memory, launch and random draws. Switching the current coefficient leaves all earlier images and encoder readings identical. The blade model receives no return kick from the ball. A prior correlation with a past drop or setup could still inform a guess. For two equiprobable coefficients on such matched histories, a deterministic guess before any divergence can be right on just one. This is a structural argument, not an empirical 50% limit on a correlated roster.

Of 91 activations, 90 preceded contact one. Release 167811 activated 1.67 ms after it. **No activation had received a possible post-contact image.** On each delivered batch, test whether any [exposure sample](../../scripts/continual/desk_cameras.py#L187-L208) reached the recorded first impact. Include the [side timing correction](../../scripts/continual/setup_lesson_play.py#L34-L53) in the logged exposures. Recover the wrist endpoint from the shared shutter and age applied to its own stamp without that correction. Use either camera, even an undetected ball or a single sample at contact. This generous opportunity arose 2–4 reads after activation. The wrist led the side on 18 of 91. The contact clock is for evaluation only.

## Estimate from delivered side marks

At activation take the last two valid marks through that batch. For the outgoing flight use the first mark with positive vertical velocity from activation and the following valid mark. With stamp separation d in seconds, z in metres, g = 9.81 m/s² and reference height h = .020 m, calculate

    E = ((z2 − z1)/d)² + 2g ((z1 + z2)/2 + gd²/8 − h).

For ballistic flight, the secant gives the exact midpoint velocity and gd²/8 corrects the midpoint height. E is squared vertical speed extrapolated to h. A constant stamp offset cancels. Label lively if √(Eout/Ein) > .71 as a test of the existing ratio split. This vertical proxy ignores local face velocity, tilt, lateral impulse and integration blur. It does not measure material restitution. The single-mark alternative extrapolates the incoming pair to h and solves for the launch speed needed to reach the first rising mark.

| Saved player | Active / offers | Prior | Single | Two marks | Held setup | Revision | Weak lead, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1652 carry | 22/24 | 13 | 15 | 22 | 22 | 22 | 98 |
| CL1668 flex | 23/24 | 11 | 13 | 17 | 20 | 23 | 128 |
| CL1676 aged span | 23/24 | 11 | 13 | 21 | 23 | 23 | 111 |
| CL1678 tree | 23/24 | 13 | 11 | 21 | 20 | 23 | 108 |

Counts are correct labels among active releases. The prior is the opening optical ratio. Held setup fits only the threshold on the other three installations of that panel by balanced accuracy. Weak lead is median time from the two-mark cue to physical contact two when present. Three activations lacked that contact overall, including one weak tree release. All 16 held controls stayed inactive. The two middle panels reuse the same launches. The records and initial optical results were previously examined.

The fixed cue caught 39/39 weak and 42/52 lively releases. Changing h to 10 or 30 mm gave 84 or 78 correct overall vs 81 at 20 mm. Using the secant ending at the first rising point scored 50. The two-mark cue led revision on 89/91 and by at least two reads on 11. It provides a candidate for earlier continuation decisions, with a cost in false weak calls.

## Could a different opening still fit?

Evaluate each of the 21 [CL1667](../cl1667_motor_recourse/README.md) offsets against the logged rate input up to its first different bounded command. Allow switching on the cue read. On CL1678 there were nine histories with multiple openings still available at first possible exposure, one at first rise and zero by the energy cue. On CL1668 match the nominal action and score against [CL1674](../cl1674_action_evidence/README.md). Give each release its best remaining opening and any of 101 continuations. From activation to first possible exposure, first rising mark, energy and revision, nominal totals fell **53 → 47 → 45 → 44 → 44**. Summing each release's minimum over two responses and three timings gave **48 → 42 → 40 → 37 → 37**. Compatibility here is with the recorded arm only.

All eight weak failures in CL1679 occurred on CL1652, which lacked these rate logs. For the setup-held-out tree use the fixed public forecasts and let each joint's perceived response take any value within the clipped input range independently each read. Retain every possible position and rate where both the tree opening and an alternative could round and clip to the same command given the same response. Treat half-integer ties permissively. A path can survive even with impossible encoder histories. This relaxation included every observed compatible CL1668 opening in the check against its recorded branch.

On those eight, the optimistic count still able to secure one hit across all six grid conditions fell **8 → 8 → 4 → 1 → 1**. Only 165212 survived at the two-mark cue. All eight cues led revision by one read. This bound applies to completing a compatible catalog movement on the fixed films. A new movement sharing only the early commands may do better. Test a shared opening with enough remaining travel to branch at the first rising evidence. The larger opportunity may be between the first possible exposure and the first accepted rising center. A few blurred edge pixels might theoretically differ earlier. The archived detections do not test whether that difference is usable.

[CL1433](../cl1433_bounce_research/README.md) reviews [Sternad et al., Physical Review E 63, 011902](https://doi.org/10.1103/PhysRevE.63.011902). The finding that humans changed strategy when impact sensation was removed is relevant to the missing signal. It supplies no evidence that this arm can sense the material through encoders.

The [physical handoff](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/docs/reconstruction/REAL_BOUNCING_TRANSFER.md), [CL1664](../cl1664_grant_clock/README.md) and [CL1669](../cl1669_gap_curvature/README.md) document the transfer risk. A relative gap to a moving face, intermittent accepted marks and uncertain scale do not establish this signal on the physical arm.

From a fresh output directory with both protocol files, run the two linked Python modules using python -m scripts.continual.early_material then python -m scripts.continual.early_material_bound. Analysis CPU 1.83 seconds. Six tests passed. No new simulation or applied motion.
