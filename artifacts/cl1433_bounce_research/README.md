# CL1433 · Can a rising paddle correct its own timing?

**On a sufficiently lively surface, try measuring how the next flight responds to an early or late strike.** For the weaker surfaces, first establish that the arm can replace lost energy while recovering its position. Published results support the mechanism but leave sustained SO-101 play at low restitution unverified. This review uses public sources and saved diagnostics only.

## What other systems achieved

- [Sternad, Duarte, Katsumata and Schaal, Physical Review E 63, 011902](https://github.com/BMClab/pubs/blob/ee9b87783efb6ad42ac66ca58e649c03476b86b5/pre01.pdf) studied humans bouncing a ball. Experiment 1 used a constrained vertical task with restitution .42. A rising racket slowing at impact can damp small timing errors even without an immediate visual correction. In Experiment 4, removing impact sensation changed the strategy. Encoders alone may give no comparable contact cue.
- [B601-DM, §§2–3](https://github.com/Yakamoz-27/rebot-b601-pingpong/blob/f664090d3b18217b80473c806ac9fcab21b4e671/docs/en/dm_guide.md#2-measure-the-arm-and-the-camera) fitted motor-to-link compliance on two joints and simulated camera misses near the paddle. The policy ran at 50 Hz with 200 Hz servo control. The training restitution range was .685–.815. [Nine physical rallies](https://github.com/Yakamoz-27/rebot-b601-pingpong/blob/f664090d3b18217b80473c806ac9fcab21b4e671/docs/dm_scratch120_results.csv) had a median duration of 7.704 s and a longest of 106.141 s with 293 stereo apexes. People interrupted several runs.
- [LiteArm SE benchmarks and training](https://github.com/YuyueZhou711/robotic-pingpong-juggling/blob/812de6a76f7bed348a9d14580783810cdbe5e498/README.md#real-world-performance-benchmarks) report a 631.8 s run at 15.9 ± 1.8 cm using 90 fps stereo and 50 Hz control. The authors simulated bursts of missed frames and variable command lag. Neither arm establishes the physical restitution of this setup or the benefit of online learning.
- [SO-101 MuJoCo prototype](https://github.com/KASDmusic/so101-robotic-learning/blob/f075dd8d9b69c6df35607517678fc5b3ad82f373/src/so101_robotic_learning/bounce_rl/mpc/README.md#L50-L62) reports streaks of 4, 1, 1, 3 and 0 in five early planning trials. Its default uses exact state. Neither its planner nor these counts transfer to the present scoring contract.

## Energy and timing impose different limits

For equal-height contacts separated by T seconds, a flat paddle needs upward speed u = (gT/2)(1−e)/(1+e) at impact for constant restitution e. At 30 Hz, six exchanges imply 49 mm rise and eleven imply 165 mm. With g = 9.81 m/s² the corresponding speeds are .273 and .500 m/s at e = .565, or .187 and .343 at .680. These are continuous approximations. [CL1429](../cl1429_cycle_speed/PROTOCOL.md) uses discrete gravity.

Read [desk.json](../cl1429_cycle_speed/desk.json) at `levels` and `summary.*.passes` using the [extension definitions](../cl1429_cycle_speed/FOLLOWUP.md). Across eight simulated starts, the relaxed periodic model cleared .565 on 0 and .680 on 4 at some period from 6–24 exchanges. At eleven exchanges, with four-count step changes, level within 1° along the handle and timing offsets of −1, 0 and +1 exchange, it cleared .680 on 0 and .840 on 4. This tests speed at three instants, with no requirement to contract errors. It leaves irregular flights and transient energy from the initial drop open.

## A smaller acceleration can suffice

Sternad et al., Eq. 2 and Appendix A2, give local stability for −2g(1+e²)/(1+e)² < a < 0 at impact under smooth periodic motion. The smallest asymptotic error factor e already applies between −g and −g[(1−e)/(1+e)]². At .680 the shallow end is **−.356 m/s²**, just 11.9 mm/s of slowing in 33.3 ms. At .565 it is −.758 m/s². [CL948](../cl948_impact_slope/README.md) requested −3 and delivered median +1.77. Verify the actual sign over the arrival window before optimizing a setpoint. The local result concerns a repeating vertical orbit and gives no guarantee under finite jitter, spin or lateral escape.

**Proposed distinction.** A stronger preceding bounce can arrive late *and faster*, while a shifted camera clock supplies no extra energy. Requiring the same minimum speed at all three times obscures this difference. Linearizing ballistic intersection and restitution around the orbit, let x be the physical impact time error relative to the paddle cycle and w the outgoing vertical speed error. The next errors satisfy

    x′ = x + (1+e)w/g
    w′ = e²w + (1+e)a x′

With x = 0, cancelling w′ alone gives a = −g[e/(1+e)]², or −1.61 m/s² at .680. With w = 0, that same slope introduces speed error. One-step speed cancellation leaves a timing error and need not be optimal. A delivery delay only affects this map if the controller changes the paddle motion.

## Suggested decision before further practice

1. Keep [CL1420](../cl1420_as_placed/README.md) unchanged. Its [pitch readout](../../scripts/continual/next_flight.cjs) estimates the next period once at the revised crossing. [CL1395](../cl1395_return_time/README.md) found roughly 6–7 exchanges of median warning but also predicted returns on escapes. On saved public prefixes compare the initial prediction with later optical revisions available at least two exchanges before return. Test whether a signed timing revision predicts incoming speed error beyond the initial forecast. Keep missing revisions and misses separate.
2. In a future offline diagnostic, compare perturbing departure speed with shifting observation delivery at fixed physics. Match timing error, energy margin and motion limits. Grade the actual impact-point velocity, its slope on both sides and the next two timing and rise errors. Reject if the sign cannot be realized, errors grow or later recovery consumes the available travel. Keep all weak-surface failures visible.
3. Only if both checks pass, let the direct joint learner condition on that public revision and its uncertainty. Compare against the same motor frozen and with revisions shuffled at matched exposure. Count opening hits, gained and displaced pairs, longer runs, issued and measured reversals, post-command travel and table retention. Keep diagnostic physics and all scripts outside deployment.
