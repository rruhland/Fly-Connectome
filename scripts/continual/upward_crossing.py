"""CL052. Before the near bounce, positive vertical speed can precede the apex."""
from pathlib import Path
from math import sqrt
import sys
from . import net_cue as net
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl052_upward_crossing')
PLAN = ROOT/'PROTOCOL.md'


def forecast(x):
    if x[-1]<0:
        return net.projection(x)
    _,y,z,_,vy,vz = x
    end = (-1.53-y)/min(-.5,vy)
    hit = (vz+sqrt(max(0.,vz*vz+19.62*(z-.78))))/9.81
    if hit>=end:
        return net.projection(x)
    rest = (end-hit)/.88
    return .78+.87*(9.81*hit-vz)*rest-4.905*rest**2


def compare(rows):
    old,new = [[dict(r,guess=None if r['x'] is None else func(r['x'])) for r in rows]
               for func in (net.projection,forecast)]
    change = [dict(id=a['id'],leg=a['leg'],goal=a['goal'],old=a['guess'],new=b['guess'])
              for a,b in zip(old,new) if a['guess']!=b['guess']]
    return dict(old=net.grade(old),new=net.grade(new),changes=change,rows=new)


def passed(a):
    return a['precision']>=.85 and a['recall']>=.8 and a['median']>=10


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1730_approach_history as ref
    src = net.ROOT/'results.json'
    prior = _read(src)
    inputs = [PLAN,src,*[Path(f).resolve().relative_to(Path.cwd()) for f in
                        (ref.__file__,net.__file__,__file__)]]
    dev = {k:d['simple'] for k,d in prior['runs'].items()}
    dev['tt2260'] = prior['train']
    exclude = {r['id'] for rows in dev.values() for r in rows}
    panels = {k:[] for k in ref.LATER}
    excluded = 0
    for name,pt,k in ref.later():
        if pt['card']['id'] in exclude:
            excluded += 1
        else:
            panels[name].append(net.extract(pt,k))
    for folder in ref.LATER.values():
        inputs.append(ref.ROOT.parent/folder/'prior/fixed.json')
    scores = {k:compare(rows) for k,rows in dict(**dev,**panels).items()}
    pooled = compare(sum(panels.values(),[]))
    b,c = pooled['old'],pooled['new']
    advance = (passed(c) and c['tp']+c['fn']>=10 and c['fp']+c['fn']<=b['fp']+b['fn']
               and all(passed(scores[k]['new']) for k in ('tt2290','stand')))
    return dict(advance=advance,panels=scores,pooled=pooled,excluded=excluded,
                pins={str(f):digest(f) for f in inputs})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['advance'],out['excluded'])
    for k,d in dict(**out['panels'],pooled=out['pooled']).items():
        print(k,[(v['n'],v['available'],v['tp'],v['fp'],v['fn'],v['median'],round(v['mae'],1))
                 for v in (d['old'],d['new'])],len(d['changes']))
