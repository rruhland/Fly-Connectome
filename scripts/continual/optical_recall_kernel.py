"""CL1128. Online recall from the latest observation of a latent physical response."""
from collections import deque
from math import exp,fsum,isfinite,sqrt


class Recall:
    """Smooth a noisy scalar observation with similar prior receipts."""
    def __init__(self,initial,noise,capacity=128):
        if not isfinite(noise) or noise<=0 or capacity<1:
            raise ValueError('Expected positive measurement noise and capacity')
        self.width = sqrt(2)*noise
        self.values = deque(maxlen=capacity)
        self.observe(initial)

    def observe(self,value):
        if value is None or not isfinite(value):
            raise ValueError('Invalid measurement')
        self.values.append(value)

    def predict(self):
        last = self.values[-1]
        weights = [exp(-.5*((x-last)/self.width)**2) for x in self.values]
        return fsum(x*w for x,w in zip(self.values,weights))/fsum(weights)
