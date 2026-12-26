"""CL1610. Infer an eight-tap actuator response from observed joint positions."""
import numpy as np


class Response:
    """One three-joint ridge regression with persistent normal equations."""
    def __init__(self, prior):
        self.gram = np.broadcast_to(4.*np.eye(8), (3, 8, 8)).copy()
        self.target = 4.*np.asarray(prior).reshape(3, 8)
        self.command = np.zeros((3, 8))

    def begin(self, previous, encoder):
        self.previous = np.array(previous)
        self.rest = np.array(encoder)
        self.command.fill(0.)

    def observe(self, previous, encoder):
        """Observe one encoder sample against the most recent applied command."""
        self.command[:, 1:] = self.command[:, :-1].copy()
        self.command[:, 0] = previous-self.previous
        self.gram += self.command[:, None, :]*self.command[:, :, None]
        self.target += self.command*(encoder-self.rest)[:, None]

    def follow(self, commands, encoders):
        self.begin(commands[0], encoders[0])
        for u, q in zip(commands[1:], encoders[1:], strict=True):
            self.observe(u, q)
        return self.value()

    def value(self):
        w = np.linalg.solve(self.gram, self.target[:, :, None])
        return w[:, :3, 0].sum(1)
