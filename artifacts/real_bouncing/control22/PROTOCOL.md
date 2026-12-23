# Control 22 · Continuous adjustment on every predicted descent

The Control 21 threshold mostly suppressed changes to the steering
signal. Test a distinct response with no distance threshold. Use the
same 146 randomized trials with observed returns, the same arrival
clock and the same motor channel. Normalize lateral distance by 20 mm
and cue magnitude by 0.04 m/s, as in the fitted response. For predicted
uncorrected offset d and scalar response b, add −b d / (1+b²) in
normalized cue units, limited to a norm of one. This is a regularized
linear inverse at one time, with no rollout, search or backpropagation.
Test online and fixed fits, location alone, reversed sign, two forms
of motor memory, and a fresh-start original. Require exact reproduction
of the same development baselines. Do not select a penalty by score.

Use Control 21's mixed and loaded development seeds. Require gains
over fresh and reversed and no total target band loss vs fresh before
confirmation. If passed, test nominal 18101, load 18201 and switch
18301 series with the same Control 21 held design and comparisons.
Leave live output unchanged. Report prediction and action coverage,
first changes in rounded targets, early and total gains, losses and
gain excluding each largest improvement.
