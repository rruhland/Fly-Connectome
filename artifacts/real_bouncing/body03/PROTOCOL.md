# Body 03 · Predict the effect of alternative movements

Body 01 could forecast absolute encoders better on the first five exchanges
but failed to beat predicting no effect of the first differing command.
Body 02's inverse degraded closed-loop control. Test longer-horizon forward
effects before any further inverse adjustment.

Reuse CL636 and CL679 at their native 60 Hz command clock. Eight actually
executed branches per arrival start at the same encoders. Pair by launch and
leg, exclude padding, and verify identical command sequences on both bodies.
Split the 32 unique launch IDs in sorted order, alternating train and test.
All legs and actions of a launch stay together. Use the nominal training
launches only to fit a common prior. No ball outcomes or physics parameters
are inputs. These historical movements include assistance.

Before learning each held-out arrival, predict the pairwise differences
in achieved joint change of all 28 branch pairs, after 2, 6 and 12 commands.
Then supply only one branch, rotating by arrival index, to update the next
prediction. No within-arrival fitting. Restart from the same prior for the
weakened arm. Compare no effect, target change under public travel limits,
frozen, cold and shuffled assignment. Report equal-arrival mean absolute
error in mrad, first five, remainder and wins/losses versus frozen.
Require improvement over zero and target change on both bodies at six
commands. Require lower error than frozen and rolled on the weakened arm
and no deterioration over 5% on nominal for an adaptation claim.
These data do not test the 30 Hz control loop or new-body hardware.
