"""CL1968 public-feedback tests. Only the evaluator sees these setup laws."""
from dataclasses import dataclass
import numpy as np

from . import field_context_train as earlier, field_context_score as archive

GROUPS = ("desk","elastic","delay","damped","soft","ordinary","broad","quick")
CHANGES = ("arm","ball","both","rig")
STEPS = 60


@dataclass(frozen=True)
class World:
    p: np.ndarray
    seeds: tuple
    scenes: tuple
    shifted: tuple
    group: str
    label: str


def draw(rng,group,n):
    key = dict(elastic="desk",delay="desk",damped="desk",ordinary="lively").get(group,group)
    p = earlier.fixed(rng,key,1,n,STEPS).params
    if group=="elastic":
        p[:,109] = rng.uniform(.65,.79)
    elif group=="ordinary":
        p[:,109] = rng.uniform(.59,.78)
    elif group=="delay":
        # The output asymptote stays unchanged. Slow the transient independently.
        beta = rng.uniform(.12,.44,(1,3,1))
        for at,width in ((31,9),(144,8),(168,8)):
            u = p[:,at:at+3*width].reshape(n,3,width)
            older = np.pad(u[:,:,:7],((0,0),(0,0),(1,0)))
            u[:,:,:8] = (1.-beta)*u[:,:,:8]+beta*older
        p[:,109] = rng.uniform(.56,.78)
        p[:,106] = 0.
    elif group=="damped":
        # Velocity-dependent law and radius-dependent recoil of field_court.
        p[:,142] = rng.uniform(.19,.37)
        p[:,143] = rng.uniform(.005,.024)
    return p


def steady(i):
    """Fully unexcited prior. The first four groups use historical Desk fits."""
    seed = 196850+i
    rng = np.random.default_rng(seed)
    group = GROUPS[i%len(GROUPS)]
    changed = i//len(GROUPS) in (2,5,8,11)
    n = 6
    p = draw(rng,group,n)
    return World(p,tuple(100*seed+j for j in range(n)),(100*seed,)*n,(changed,)*n,
                 group,f"steady-{i}")


def crossing(i):
    """No boundary notice. Hold the initial rig except on optical changes."""
    seed = 196960+i
    rng = np.random.default_rng(seed)
    n = 12
    group = CHANGES[i%4]
    which = i//4
    slow,other = ("desk","quick") if which<2 else ("elastic","soft") if which<4 else ("delay","ordinary")
    if which%2:
        slow,other = other,slow
    p = draw(rng,slow,n)
    alt = draw(rng,other,n)
    if group in ("arm","both"):
        for region in (slice(31,107),slice(128,138),slice(144,192)):
            p[4:8,region] = alt[4:8,region]
    if group in ("ball","both"):
        p[4:8,109] = alt[4:8,109]
    shifted = tuple(group=="rig" and 4<=j<8 for j in range(n))
    return World(p,tuple(100*seed+j for j in range(n)),(100*seed,)*n,shifted,
                 group,f"switch-{i}")


def reuse(i):
    p,meta = archive.world(i)
    seed = 100*(archive.SEED+i)
    return World(p,tuple(seed+j for j in range(12)),(seed,)*12,
                 (meta["shifted_view"],)*12,meta["shift"],f"prior-{i}")


def pilot(i):
    from . import rebound_error_train as practice
    rows = practice.draw(np.random.default_rng(196804),16,offers=6,ticks=60)
    p = np.stack([x.params[i] for x in rows])
    seed = 19680400+10*i
    return World(p,tuple(seed+j for j in range(6)),(seed,)*6,(i%4==2,)*6,"pilot",f"pilot-{i}")


def roster(panel):
    if panel=="pilot":
        return [pilot(i) for i in range(16)]
    if panel=="steady":
        return [steady(i) for i in range(104)]
    if panel=="change":
        return [crossing(i) for i in range(24)]
    if panel=="prior":
        return [reuse(i) for i in range(24)]
    if panel=="images":
        # Pre-designated matched subset, one history from each arm/ball law.
        return [steady(i+16*(i%2)) for i in range(8)]
    raise ValueError(panel)
