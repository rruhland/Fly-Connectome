# Anticipating limits on joint travel

[Plan](protocol.json) · [Per-shot results](summary.json) · [Source](../../scripts/experimental/tt929_slew_warning.py)

An independent Astra review suggested detecting the last moment when a successful posture is still possible. Each active reference can move 0.06933 rad per control. The last possible intervention to match the same-ball teacher's +10 reference occurred at +4, +7, +6 on TT914 and +7, +3, +7, +5 on TT922. Those deadlines concern only the specific reference. TT928 shows that the same feedback drive can sometimes succeed after that deadline.

Detect high flights by the vertical energy of the first incoming packet at or beyond the net in the preceding fourteen controls through onset. All seven recoveries and 25 of 377 protected wins passed this filter. Estimate +10 reference intervals from the nearest five successful high examples, omitting each test launch in turn. Intervene only when waiting longer would violate the estimated bounds. Grade only the first proposed change through +7.

The first proposed change was timely and in the right direction on zero of seven recoveries and exposed four wins. Rotating the target labels and using an immediate local mean each recognized two of seven in time but exposed nine and 25 wins respectively. Stop before issuing these commands. Reproduce with `python -m scripts.experimental.tt929_slew_warning run`.
