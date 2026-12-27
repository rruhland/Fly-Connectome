"""CL1695. Learn image displacement on prior retained flights. No physics imports."""
from dataclasses import dataclass
from math import isfinite

from .desk_rise import Frame, activated, cues, labels


@dataclass(frozen=True)
class Series:
    frames: list[Frame]
    x: list[float | None]
    # For diagnostic controls only. The Desk archive lacks separate centers.
    ball: list[float | None] | None = None

    def __post_init__(self):
        for j, (f, x) in enumerate(zip(self.frames, self.x, strict=True)):
            if (f.slot != j or f.stamp > f.read + 1.e-6 or
                    (f.gap is None) != (x is None) or (x is not None and not isfinite(x)) or
                    (f.kept and x is None)):
                raise ValueError('Invalid image or clock')

    def endpoint(self, retained):
        """Two observed lows and read confirming the last. Never fill a hole."""
        lows = labels(self.frames, retained)
        if len(lows) != 2:
            return None
        by_time = {f.stamp: x for f, x in zip(self.frames, self.x, strict=True)}
        a, b = lows
        return dict(first=a[0], second=b[0], confirmed=b[1], drift=by_time[b[0]]-by_time[a[0]])


@dataclass
class Adapt:
    """Two-variable ridge correction and an independent running residual."""
    n: int = 0
    total: float = 0.
    residual: float = 0.
    aa: float = 4.
    ab: float = 0.
    bb: float = 4.
    ay: float = 0.
    by: float = 0.

    def weights(self):
        det = self.aa*self.bb - self.ab*self.ab
        return ((self.bb*self.ay-self.ab*self.by)/det, (self.aa*self.by-self.ab*self.ay)/det)

    def predict(self, x, z):
        a, b = self.weights()
        effect = x*a + z*b
        return dict(adapt=x+effect, reverse=x-effect, bias=x+self.residual/max(1, self.n),
                    mean=self.total/max(1, self.n))

    def finish(self, cue, observed):
        if not cue or not observed or observed['second'] <= cue['read']:
            return
        if observed['confirmed'] <= cue['read']:
            raise ValueError('Need later confirmation')
        x, z = cue['features']
        y = observed['drift'] - x
        self.aa += x*x
        self.ab += x*z
        self.bb += z*z
        self.ay += x*y
        self.by += z*y
        self.n += 1
        self.total += observed['drift']
        self.residual += y


def forecast(series, memory, stage):
    """Take the first decision of this stage only. Previous setup size is unknown."""
    if stage not in (1, 2):
        raise ValueError('Need first or second rise mark')
    initial = activated(series.frames)
    if not initial or initial[-1].read != 0:
        return None
    marks = next((c for c in cues(series.frames) if len(c) == stage+2), None)
    if not marks:
        return None
    a, low, mark = initial[-1], marks[1], marks[-1]
    if a.gap-low.gap < 1.:
        return None
    xa, xl, xp = [series.x[f.slot] for f in (a, low, mark)]
    scale = 250./(mark.stamp-low.stamp)
    ratio = (mark.gap-low.gap)/(a.gap-low.gap)
    raw = scale*(xp-xl)
    fall = raw - scale*ratio*(xa-xl)
    z = scale*(mark.gap-low.gap)/10.
    # Exact interval half-width over the three independent lateral errors.
    width = .10*scale*(1.+abs(ratio)+abs(ratio-1.))
    pred = dict(zero=0., now=xp-xl, raw=raw, fall=fall, opposite=-fall,
                **memory.predict(fall, z))
    return dict(low=low.stamp, read=mark.read, slot=mark.slot, slots=[a.slot, low.slot, mark.slot],
                xLow=xl, features=[fall,z], weights=memory.weights(), n=memory.n, forecasts=pred,
                width=width, stable=abs(fall)>width)


def stream(series, memories):
    """Both stages use only the old memory. Observe endpoints afterwards."""
    decisions = [forecast(series, memory, k) for k, memory in enumerate(memories, 1)]
    raw, kept = [series.endpoint(mask) for mask in (False, True)]
    for stage, (cue, memory) in enumerate(zip(decisions, memories, strict=True), 1):
        if not cue:
            continue
        cut = cue['slot'] + 1
        prefix = Series(series.frames[:cut], series.x[:cut])
        assert cue == forecast(prefix, memory, stage)
        if series.ball is not None:
            _, i, j = cue['slots']
            ball = series.ball[j]-series.ball[i]
            cue.update(ball=ball, blade=cue['forecasts']['now']-ball)
        memory.finish(cue, kept)
    return dict(accepted=kept, target=raw, one=decisions[0], two=decisions[1])
