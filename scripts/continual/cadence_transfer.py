"""CL1520. Relative spacing from curvature of one side-camera landmark."""
from dataclasses import dataclass
from typing import NamedTuple


class Frame(NamedTuple):
    stamp: float
    read: float
    y: float | None


def predict(inner, outer, ratio):
    """Central travel for a cubic position and one unequal interval."""
    return ratio*(inner+(inner-outer)*(ratio+1)/6)


def intervals(frames, mock=False):
    """Emit only completed six-frame windows. No lookahead to select mocks."""
    previous = -12
    for end in range(5, len(frames)):
        block = frames[end-5:end+1]
        steps = [b.stamp-a.stamp for a,b in zip(block,block[1:])]
        if any(abs(steps[k]-.032)>.001 for k in (0,1,3,4)):
            continue
        if mock and end-previous<12:
            continue
        if abs(steps[2]-(.032 if mock else .048))>.001:
            continue
        previous = end
        if any(p.y is None for p in block):
            continue
        a,b,mid,c,d = [q.y-p.y for p,q in zip(block,block[1:])]
        inner, outer = (b+c)/2, (a+d)/2
        item = dict(end=end, received=block[-1].read, inner=inner, outer=outer,
                    actual=mid, moving=b*c>0 and abs(inner)>1)
        for key, fn in [('cubic',predict),('simple',lambda x,y,t: t*x)]:
            locked, uniform = (abs(mid-fn(inner,outer,t)) for t in (1.5,1.))
            vote = 'uniform' if uniform<locked else 'locked' if locked<uniform else None
            item[key] = dict(locked=locked,uniform=uniform,vote=vote if item['moving'] else None)
        yield item


@dataclass
class Clock:
    balance: int = 0

    def observe(self, event, method='cubic'):
        vote = event[method]['vote']
        self.balance += int(vote=='uniform') - int(vote=='locked')

    @property
    def choice(self):
        return 'uniform' if self.balance>0 else 'locked' if self.balance<0 else None
