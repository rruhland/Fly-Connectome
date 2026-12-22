"""Goal conditioning for the table-trained inverse. No world or motor transport."""
import math

import numpy as np


class Goal:
    """Remember observed energy error between consecutive predicted arrivals.

    The change in arrival time identifies a fresh flight. Use its measured
    optical approach as a proxy for the preceding launch. Air drag, racket
    height changes and flight fits make this a biased estimate of rise.
    """

    def __init__(self, player, *, target=.16, height=True, direction=True):
        if not math.isfinite(target) or target <= 0:
            raise ValueError("Expected a positive target height in metres")
        self.target = target
        self.player = player
        self.previous = None
        self.gain = 1.
        self.updates = []
        self.height, self.direction = height, direction
        self.original = player.update
        self.drive = player.effect[0].copy()
        player.effect = player.effect.copy()
        player.update = self.update

    def update(self, packet):
        self.original(packet)
        p = self.player
        deadline, xy, velocity = packet
        if self.previous is not None and p.tick > self.previous and deadline > self.previous+5:
            speed = max(.25, -float(velocity[2]))
            rise = speed**2/19.62
            if self.height:
                error = math.sqrt(19.62*self.target)-speed
                self.gain = float(np.clip(self.gain+.55*error,.35,1.9))
                p.effect[0] = self.drive*self.gain
            self.updates.append((p.tick,rise,self.gain))
        self.previous = deadline
        if self.direction:
            drift = np.r_[xy-p.center[:2], 0.]
            # Adjust only the transverse cue. The same table-trained inverse
            # converts this into direct joint commands with measured feedback.
            p.cue += 1.8*(drift-p.axis*(drift@p.axis))
