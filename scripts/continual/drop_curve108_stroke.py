"""Compare an offline CL2108 optical report to the public Desk 65 lift profiles."""
import argparse
from bisect import bisect_right
import json
from math import isfinite, sqrt
from pathlib import Path


G = 9.81
V = 1.308
FLIGHT = .180
BOUND = .045
NOTICE = ("Hypothetical centered vertical impact at 1.308 m/s during an old encoder lift. "
          "No proof of local speed, impact, power, safety, readiness or repeatability.")


def required(points,when):
    """Points in metres and seconds. Use only supported interpolation times."""
    times,z = zip(*points)
    if when-.033<times[0] or when+FLIGHT>times[-1]:
        return

    def height(t):
        i = min(bisect_right(times,t)-1,len(times)-2)
        return z[i]+(z[i+1]-z[i])*(t-times[i])/(times[i+1]-times[i])

    d = (height(when+.033)-height(when-.033))/.066
    h = height(when)
    knots = [(0.,0.)]+[(t-when,y-h) for t,y in points if when<t<when+FLIGHT]
    knots.append((FLIGHT,height(when+FLIGHT)-h))
    best = (float('inf'),0.)
    maximum = 0.
    for (a,x),(b,y) in zip(knots,knots[1:]):
        slope = (y-x)/(b-a)
        maximum = max(maximum,slope)
        intercept = x-a*slope
        candidates = [a,b,sqrt(2*BOUND/G)]
        if intercept+BOUND>0:
            candidates.append(sqrt(2*(intercept+BOUND)/G))
        if slope:
            candidates.append(-intercept/slope)
        for t in candidates:
            if a<=t<=b and t>0:
                launch = (BOUND+max(0.,intercept+slope*t))/t+.5*G*t
                best = min(best,(launch,t))
    launch,t = best
    # A sufficient pre-peak separation check against any earlier recollision.
    if launch<=maximum+.5*G*t:
        return
    return dict(up=d,closing=V+d,required_outgoing=launch-d,required_ratio=(launch-d)/(V+d),
                first_minimum_s=t)


def evaluate(profile,pairs):
    if profile is None:
        return dict(status="missing supported window")
    u = profile['closing']
    if profile["up"]<=.05:
        return dict(status="insufficient upward speed")
    for (a,x),(b,y) in zip(pairs,pairs[1:]):
        if a<=u<=b:
            w = x+(y-x)*(u-a)/(b-a)
            delta = w-profile['required_outgoing']
            return dict(status="clears in model" if delta>=0. else "short in model",
                        margin_mm_s=1000*delta,loss_05_margin_mm_s=1000*(delta-.05*u),
                        monotone_margin_mm_s=[1000*(v-profile['required_outgoing']) for v in (x,y)])
    return dict(status="unbracketed closing speed")


def compare(summary,windows):
    result = dict(notice=NOTICE)
    if 'radius_change' not in summary or 'ideal_8_read_mm_s' not in summary:
        return dict(result,status="insufficient optical comparison")
    pairs = [(summary['bands'][k]['incoming_m_s'],summary['bands'][k]['outgoing_m_s'])
             for k in ("slow","middle","fast")]
    if (not all(isfinite(u) and isfinite(w) and 0<w<u for u,w in pairs)
            or not all(a<b and x<y for (a,x),(b,y) in zip(pairs,pairs[1:]))):
        return dict(result,status="ambiguous optical knots")
    rows = {k:{ms:evaluate(p,pairs) for ms,p in group.items()} for k,group in windows.items()}
    counts = {}
    for shift in ("0","all"):
        subset = [v for r in rows.values() for ms,v in r.items() if shift=="all" or ms==shift]
        use = [s for s in subset if 'margin_mm_s' in s]
        counts[shift] = dict(offered=len(subset),interpolated=len(use),
            linear=sum(s['margin_mm_s']>=0. for s in use),
            loss_05=sum(s['loss_05_margin_mm_s']>=0. for s in use),
            lower_knot=sum(s['monotone_margin_mm_s'][0]>=0. for s in use),
            upper_knot=sum(s['monotone_margin_mm_s'][1]>=0. for s in use))
    return dict(result,status="hypothetical comparison",counts=counts,rows=rows)


def load(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size>1024**2:
        raise ValueError("Use a regular local CL2108 JSON file below 1 MiB")
    return json.loads(path.read_bytes())


def main():
    cli = argparse.ArgumentParser(description=NOTICE)
    cli.add_argument("review",type=Path,help="CL2108 JSON report or bundled demo output")
    cli.add_argument("windows",type=Path,help="Bundled lift_windows.json")
    args = cli.parse_args()
    try:
        data,windows = load(args.review),load(args.windows)['windows']
        if 'simulated' in data:
            result = dict(simulated={k:compare(v,windows) for k,v in data['simulated'].items()})
        else:
            result = compare(data['summary'],windows)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (OSError,ValueError,KeyError,TypeError,OverflowError,AttributeError,RecursionError):
        cli.error("Expected a CL2108 optical report and bundled lift_windows.json")


if __name__=="__main__":
    main()
