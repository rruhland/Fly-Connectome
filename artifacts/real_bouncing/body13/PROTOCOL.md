# Body 13 · Can the learner predict the next lateral miss?

Control 20 showed that a better inverse reconstruction is insufficient.
CL594 also lost to a constant extra steering term. Test a different
quantity before making another change to commands. At a Body 12
pre-contact forecast, predict the two-dimensional displacement of the
ball relative to the moving blade on the next descent, when its center
is 76 mm above the blade center (50 mm clearance for a level face).
Include returns outside the blade. Do not require another successful hit.

Use public marks and joint exchanges from the Windows Body 11 and 12
studies. Train a shared horizontal response on the four development
attempts 473–476. Compare ball alone, encoder feedback, current and
delayed joint targets, a frozen fit, cold online learning and unchanged
projected impact location. Both lateral axes share coefficients. Update
only after a later observed descent from above, using the measured
offset from the moving paddle. Each actual acknowledgement can issue
at most one forecast. Keep later points and evaluation data out of
its features. Report matched optical label errors separately.

For evaluation only, replay the saved issued commands through the
original simulated drive. Require exact agreement of qualified contact
times and rise heights with every archived trajectory. Interpolate the
first descending clearance crossing following each qualified impact
from the 60 Hz ball and blade positions. Count unmatched forecasts,
missed crossings and censoring. A forecast must precede the actual
impact by a positive interval and match it within 45 ms.

Use the original 36 attempts (15901, 16001, 16101 series) to screen
training modes. Reserve the 48 repeat attempts (16201–16506 series,
including increased lag) for a separate test. Start each six-drop
sequence with the same development fit. Preserve learning across
its drops. Compare early and later attempts, paired improvements,
losses and gains excluding the largest win. Require a lower mean
Euclidean error than ball only, frozen and cold with per-drop gains
surviving removal of the largest improvement. Require an additional
gain over feedback alone and delayed targets to credit current
commands. Distinguish prediction from control. No motion from this
study on hardware.

## Revision after looking at both cached panels

The repeat showed a label about 300 ms late on 16202. A descent lacked
the required clearance at its apex and the following flight incorrectly
supplied the earlier label. Retire an attempt after the first observed
downward crossing even if it fails the label criteria. Also stop pairing
after a gap, a missing view or an observed second rise. Preserve the
original results and rerun both panels with the revised pairing.

Test on three independent eight-drop sequences with physics switches
after each two releases. Start at 17501, 17601 and 17701 respectively.
Use nominal, mixed, load, nominal for A, load, lag, nominal, load for B
and mixed, nominal, lag, mixed for C. Keep motor and forecast histories
separate for the fresh and carried PAN controllers. Preserve prediction
history across the physics changes without condition labels. Reset the
camera survey on regime entry. Add the same full online predictor
reset to its development prior on each drop. Require the original
comparisons and a gain against this reset control surviving removal
of the best paired gain. Report per-sequence results, observed label
timing, and error on the first attempts after switches. No use of
simulation truth in the predictors or their history.
