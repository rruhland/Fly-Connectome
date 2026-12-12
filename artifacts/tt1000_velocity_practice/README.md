# TT1000 · Which physical joint changes can rescue a mixed shot?

On the 24 historical TT957 games, 109 of 124 approaches offered a ten-step joint drive at control +10. The isolated teacher agreed with the original award on **109 of 109**. Among the 20 eligible faults, **13** had a legal alternative among ten changes. Four other faults fell outside the ten-step controller.

The [practice script](../../scripts/experimental/tt1000_velocity_practice.py) reconstructs the carried controller and verifies its public command prefix. It uses one predicted stroke, an optical map of the paddle and the learned response of the five joints to changes of drive. The linearized impact equations include contact timing, face rotation and relative velocity. A regularized inverse allocates five changes across the ten commands. Two target changes move the point of impact across the face and three change the outgoing velocity. Each gets one positive and one negative trial.

The teacher supplies the measured contact, separation velocity and award in training. The [transfer test](../tt1001_exit_reflex/README.md) uses the same five directions to issue a single correction from the camera, encoders and the current joint drive. The availability of a successful alternative here is an upper bound on the sampled training choices. It earns no streak credit.

[Protocol](protocol.json) · [Results and per-game hashes](summary.json)
