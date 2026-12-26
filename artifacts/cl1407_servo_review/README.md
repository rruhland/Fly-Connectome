# CL1407 · Compare a recorded setup with simulation

[Download the offline reader](servo-review.zip) · [Instructions](START.md) · [Protocol](PROTOCOL.md) · [Results](results.json)

The kit reads saved numeric Ready v3 drops or Desk 65 readings. It learns from each observed movement, checks subsequent predictions, lists actual abrupt reversals and distinguishes unchanged targets. It also checks the magnitudes of issued references and movements against the range used in recent simulations. When present, home and joint limits allow a separate calculation of the usable pitch range at activation. Unknown limits remain unavailable.

Tested in an extracted directory without repository imports. Resuming from ten earlier public recordings reproduced all 197 later interval predictions in aggregate and the same reported reversals and final profile as uninterrupted learning. Of 197 scored intervals over eight recorded attempts, eight issued increments exceeded the simulation's eight-count step on one or more pitch axes. Four targets exceeded 34 counts from activation. The first statistic counts exchanges rather than individual joints. The CSV does not include joint limits. Two synthetic examples with simulated limits showed reduced travel at activation. Removing the supplied limits preserved the same error and left travel unknown. Both duplicate recording and overwrite checks passed.

This is a recorded-motion diagnostic. It cannot establish the response to a new movement or whether an actual arm can sustain a bounce. See [calibration results](../cl1406_servo_distribution/README.md) before interpreting prediction intervals. Run `python -m scripts.continual.servo_review_score` for the rebuild. CPU 1.10 s excluding child processes.
