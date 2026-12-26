"""CL1326. Retrospective apparent rebound from ordinary observations."""
from itertools import product
from statistics import median

G = 9.81


def estimate(gap,low,high,height,delay=40,clearance=1.3):
    """Times in ms, rigid height callable in mm, gap in held ball radii."""
    a,b = low-delay,high-delay
    if gap<=clearance or b<=a:
        return None
    t = .001*(b-a)
    face = (height(a+33)-height(a-33))/66
    drop = .020*(gap-clearance)-.001*height(a)
    if drop<=0:
        return None
    incoming = (2*G*drop)**.5
    outgoing = .5*G*t+.001*(height(b)-height(a))/t
    if incoming+face<=0:
        return None
    return (outgoing-face)/(incoming+face)


def observe(gaps,pair,height):
    if not gaps or not pair:
        return None
    gap = max(gaps)
    a,b = pair['first_ms'],pair['second_ms']
    center = estimate(gap,a,b,height)
    fixed = estimate(gap,a,b,lambda t:0.)
    if center is None or fixed is None:
        return None
    values = [estimate(gap,a+x,b+y,height,t,c)
              for t,c,x,y in product((10,40,70),(.9,1.3,1.7),(-16,0,16),(-16,0,16))]
    valid = [v for v in values if v is not None]
    return dict(gap=gap,interval=b-a,center=center,fixed=fixed,minimum=min(valid),maximum=max(valid),
                median=median(valid),valid=len(valid))
