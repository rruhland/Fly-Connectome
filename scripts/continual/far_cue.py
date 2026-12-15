"""CL198. A causal high-ball cue and retrospective checks against archived deliveries."""
from math import sqrt
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import credit_cue as earlier
from .credit_cue import _read,_write,digest

ROOT = Path('artifacts/cl198_far_cue')
SOURCES = [('cl152_arc_games','central'),('cl163_pan_games','stock'),('cl163_pan_games','pan')]


def project(x):
    u,y,z,vx,vy,vz = x
    end = (-1.53-y)/min(-.5,vy)
    hit = (vz+sqrt(max(0.,vz*vz+19.62*(z-.78))))/9.81
    if hit>=end:
        return None
    rest = (end-hit)/.88
    height = .78+.87*(9.81*hit-vz)*rest-4.905*rest**2
    return [u+end*vx,height,hit+rest,vx,vy,.87*(9.81*hit-vz)-9.81*rest]


class Cue:
    def __init__(self):
        self.start = None
        self.closed = False

    def observe(self,t,x,paid):
        if self.closed or not paid:
            return None
        inbound = x is not None and x[4]<-.85
        if self.start is None and inbound:
            self.start = t
        if self.start is None:
            return None
        if not inbound or t-self.start>4:
            self.closed = True
        elif t-self.start==4:
            self.closed = True
            f = project(x)
            if f is not None and f[1]>1.10:
                return f
        elif x[1]<=.15:
            self.closed = True
        return None


def detect(log,award):
    cue = Cue()
    out,normal = None,None
    last = None
    for t,x,*_ in log:
        if last is not None and t!=last+1 and cue.start is not None:
            cue.closed = True
        last = t
        paid = award is not None and t>award
        if normal is None and earlier.eligible('credit',x,paid):
            normal = t
        f = cue.observe(t,x,paid)
        if f is not None:
            assert out is None
            out = [t,f]
    return out,normal


def entries(tag,role,files):
    for panel in (0,1):
        root = ROOT.parent/tag/f'panel-{panel}'
        meta = root/'results.json'
        files.add(meta)
        pins = _read(meta)['pins']
        paths = sorted(root.glob(f'case-*/{role}/direct/fixed-*.json.gz'))
        assert len(paths)==16
        for path in paths:
            assert digest(path)==pins[str(path)]
            files.add(path)
            yield panel,path,_read(path)


def check(tag,role,files,forecast):
    cases,launches,extra = [],[],[]
    opens = []
    total,unused,serves,restart_wins = 0,0,0,0
    for panel,path,g in entries(tag,role,files):
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        launches.append(g['points'][0]['card']['id'])
        total += g['returns']
        n = 0
        for j,p in enumerate(g['points']):
            windows,credit = p['windows'],p['credit']
            assert len(windows)==len(credit)
            if not windows:
                unused += 1
                continue
            if not n:
                opens.append(credit[0]['legal'])
            else:
                serves += 1
                restart_wins += int(credit[0]['legal'])
            n += 1
            with patch.object(earlier,'observe',lambda *a:{}):
                _,shots = earlier.point(p,forecast)
            for k,w in enumerate(windows):
                c = credit[k]
                out,normal = detect(w.get('anticipation',[]),c['t'] if c['legal'] else None)
                if k+1==len(windows):
                    if out:
                        extra.append([str(path),j,k,out[0]])
                    continue
                target = windows[k+1]
                onset = target['t']
                if normal is None:
                    normal = onset
                f = forecast(target['ticks'][0]['x'])
                hit = p['placements']['delivered'][k+1]['far_contact']['time']*60
                item = dict(**shots[k],panel=panel,path=str(path),point=j,opponent=hit,normal=normal,
                            onset=onset,late=f.tolist(),high=bool(f[1]>1.1),deep=shots[k]['values'][1]>=1.1,
                            early=out)
                if out is not None:
                    t,e = out
                    item.update(lead=normal-t,premature=t<=hit,dx=abs(f[0]-e[0]),dz=abs(f[1]-e[1]),
                                match=(abs(f[0])>=.16)==(abs(e[0])>=.16))
                    item['match'] = bool(item['match'])
                cases.append(item)
    assert len(set(launches))==len(opens)==32
    assert len(cases)+serves==total
    assert total==sum(opens)+sum(c['paid'] for c in cases)+restart_wins
    selected = [r for r in cases if r['early']]
    def counts(rows):
        return dict(n=len(rows),high_lost=sum(r['high'] and not r['paid'] for r in rows),
             deep_win=sum(r['deep'] and r['paid'] for r in rows),win=sum(r['paid'] for r in rows))
    stat = counts(selected)
    lead = np.percentile([r['lead'] for r in selected],[0,50,100]).tolist()
    bad = sum(r['premature'] for r in selected)
    passed = stat['high_lost']>=8 and stat['deep_win']<=1 and lead[1]>=10 and not bad and not extra
    return dict(tag=tag,role=role,opens=sum(opens),total=total,unused=unused,replies=len(cases),serves=serves,restart_wins=restart_wins,
                all=counts(cases),selected=stat,extra=extra,bad=bad,passed=passed,lead=lead,
                agreement=sum(r['match'] for r in selected),fallback=sum(r['choice']>0 for r in cases),
                missing=sum(not r['proof'] for r in cases),
                **{key:np.percentile([r[key] for r in selected],[50,90],axis=0).tolist() for key in ('dx','dz')},
                **{key:np.percentile([r[key] for r in cases],[0,50,100],axis=0).tolist() for key in ('change','values')},
                cases=cases)


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1730_approach_history as opt
    files = {Path(__file__),Path(earlier.__file__),Path(opt.__file__),ROOT/'PROTOCOL.md'}
    start = process_time()
    results = [check(k,r,files,opt.flight) for k,r in SOURCES]
    return dict(results=results,passed=all(v['passed'] for v in results[:2]),cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['passed'])
    for v in r['results']:
        print({k:a for k,a in v.items() if k not in ('change','cases','values')})
