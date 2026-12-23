"""Post-attempt first approach timing estimates from public optical marks."""
import math
from statistics import median


def approach(samples,center,active):
    """Time from activation to the original paddle plane, assuming free fall.

    Keep the observed height, actual host timestamps and alternate estimators.
    No wrist bridging, later frames, contact outcomes or movement commands.
    """
    if active is None:
        return None
    recent = [r for r in samples if r["sampled"]<=active and 0<=active-r["stamp"]<=.34]
    if not recent or recent[-1]["point"] is None:
        return None
    now = recent[-1]
    age = active-now["stamp"]
    z = now["point"][2]-center[2]
    if not -.1<z<.5 or age>.10:
        return None
    result = dict(height_mm=round(1000*z),age_ms=round(1000*age),
                  pair_ms=None,fall_ms=None,period_ms=None)
    if z<=0. or len(recent)<2:
        return result
    last = recent[-2]
    dt = now["stamp"]-last["stamp"]
    if .015<dt<.10 and last["point"] is not None:
        dz = now["point"][2]-last["point"][2]
        if dz<0.:
            v = dz/dt-4.905*dt
            result["pair_ms"] = round(1000*((math.sqrt(v*v+19.62*z)+v)/9.81-age))
    gaps = [b["stamp"]-a["stamp"] for a,b in zip(recent,recent[1:])]
    heights = [r["point"][2]-center[2] for r in recent[:-1] if r["point"] is not None]
    if len(heights)<3:
        return result
    period = median(gaps)
    h = median(heights)
    if .015<period<.085 and z+.003<h<.45:
        result["period_ms"] = round(1000*period)
        result["fall_ms"] = round(1000*(math.sqrt(2*h/9.81)-math.sqrt(2*(h-z)/9.81)-age))
    return result
