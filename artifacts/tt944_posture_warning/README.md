# Can movement history predict wrist trouble earlier?

[Plan](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt944_posture_warning.py)

At the fourth control after the incoming cue, predict the encoder angles from the current movement and estimated time to arrival. For each angle and direction, learn the threshold maximizing the number of identified misses minus twice the number of identified legal shots. Fit to 29 right attempts from TT894 and TT919. The best split was estimated wrist flexion below 0.723 rad. This is the joint directly suggested by an earlier inspection of these trials. It caught five faults and no wins.

On sixty right attempts from TT874 and TT908, this split identified seven of seventeen misses and three of 43 legal returns. Rotating the training labels identified eleven faults but also fourteen legal responses. Actual labels were useful, but the three exposed wins exceed the limit of two. Reject the trigger. No controls changed. These historical courses have disjoint launches from the training examples, although TT908 assignments also appeared in TT934 mixed play. Run `python -m scripts.experimental.tt944_posture_warning run`.
