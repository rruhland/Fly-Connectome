"""CL1784. Use only completed visible rises. No simulator imports or rollout."""
from math import isfinite


class Memory:
    def __init__(self, wrong=False):
        self.value = [40.,40.]
        self.count = [1,1]
        self.wrong = wrong

    def choose(self):
        return int(self.value[1]>self.value[0])

    def observe(self, arcs):
        # Both come from the chosen motion. Do not score a missing recovery as zero.
        if len(arcs)!=2 or any(y is None for y in arcs):
            return None
        rises = [y['rise_mm'] for y in arcs]
        if not all(isfinite(y) and y>=0 for y in rises):
            raise ValueError('Invalid rise')
        value = min(50.,*rises)
        j = self.choose() ^ self.wrong
        self.count[j] += 1
        self.value[j] += (value-self.value[j])/self.count[j]
        return value
