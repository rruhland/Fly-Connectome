"""CL135. Reconstruct onset decisions from verified command histories."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import prepared_only as run
from .prepared_only import ROOT, PANELS, ROLE, job, digest
from .high_transfer import pilot, old, _read, _write

Reconstruct = job.Preparation


def audit(p,z,motor,role,F,bank,limits):
    leads,decisions = [],[]
    active = 0
    ready = False
    for k,w in enumerate(p['windows']):
        t = w['t']
        tick = {key:np.asarray(v) for key,v in w['ticks'][0].items()}
        np.testing.assert_allclose(z[t,9:19],np.r_[tick['q'][:5],tick['ref'][:5]],atol=1.e-10,rtol=0.)
        f = motor.forecast(tick['x'])
        use = bool(ready and f[1]>1.04)
        decisions.append(use)
        if use:
            u = job.face.motion(tick['ref'],limits,motor.value(f,limits)[None])[0]
        else:
            u = F.gesture(tick,limits,bank,1)
        n = len(w['ticks'])
        expected = np.zeros((n,6))
        expected[:min(n,32),:5] = u[:n]
        np.testing.assert_allclose(expected,p['actions'][t:t+n],atol=1.e-10,rtol=0.)
        active += n
        log = w.get('anticipation',[])
        ready = False
        if not w.get('outgoing'):
            assert not log
            continue
        following = k+1<len(p['windows'])
        end = p['windows'][k+1]['t'] if following else len(p['actions'])
        assert [r[0] for r in log]==list(range(w['outgoing'][0][0],end))
        if following:
            pre = p['windows'][k+1]['pre']
            assert [r[1] for r in log[-len(pre):]]==[r['x'] for r in pre]
        prep = Reconstruct(motor,role)
        lead = 0
        for h,x,ref,flag in log:
            np.testing.assert_allclose(ref,z[h,14:19],atol=1.e-10,rtol=0.)
            cmd = prep.command(x,np.array(ref),limits)
            ready = cmd is not None
            assert ready==flag
            if ready:
                np.testing.assert_allclose(p['actions'][h],cmd,atol=1.e-10,rtol=0.)
                lead += 1
        leads.append(lead)
    return decisions,active,leads


def compare(games,panels,role):
    pairs = [pilot.first(a,b) for a,b in zip(games[role],games['prepared'],strict=True)]
    a,b = panels[role],panels['prepared']
    gains,losses = [sum(p['net']==k for p in pairs) for k in (1,-1)]
    missed = lambda v:v['replies'][1]-v['replies'][0]
    result = dict(gained=gains,lost=losses,total=b['total']-a['total'],records=pairs)
    if role=='stock':
        result['passed'] = (gains>=2 and not losses and result['total']>=2 and b['median']>=a['median']
                           and b['zeros']<=a['zeros'] and missed(b)<=missed(a))
    return result


def measure(panel,files,motor,F,bank,limits):
    with run.source(panel):
        parent = job.ROOT/'results.json'
        baseline = _read(parent)
        files.add(parent)
        assert all(digest(k)==v for k,v in baseline['pins'].items())
        games = {}
        for role in ('stock','central'):
            source = job.stock if role=='stock' else job
            paths = [source.folder(i,role)/f'fixed-{j:02}.json.gz' for i in range(4) for j in range(4)]
            assert all(str(f) in baseline['pins'] for f in paths)
            games[role] = list(map(_read,paths))
    with run.context(panel), patch.object(pilot,'audit',audit):
        games['prepared'],checks = pilot.group(ROLE,files,motor,F,bank,limits)
    panels = {k:old.audit.summarize(g) for k,g in games.items()}
    assert all(panels[k]==baseline['panels'][k] for k in ('stock','central'))
    comparisons = {k:compare(games,panels,k) for k in ('stock','central')}
    return dict(panels=panels,checks=checks,comparisons=comparisons)


def report():
    sys.setrecursionlimit(max(sys.getrecursionlimit(),5000))
    from scripts.experimental import tt2054_live_policy as F
    limit = old.base.deck.live_wing.w.m.cap.DATA
    files = {Path(__file__),F.BANK,limit,run.PLAN}
    files.update(Path(o.__file__) for o in (run,run.previous,pilot,job,old.audit,pilot.precision,run.trace,run.trace.replay))
    with np.load(F.BANK) as f,np.load(limit) as l:
        bank,limits = dict(f),l['limits']
    motor = job.Motor()
    summary = {k:measure(k,files,motor,F,bank,limits) for k in PANELS}
    return dict(summary=summary,passed=all(v['comparisons']['stock']['passed'] for v in summary.values()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    for name,x in out['summary'].items():
        p = x['panels']['prepared']
        print(name,x['checks'],{k:v for k,v in p.items() if k not in ('movement','bounce')})
        for role,comp in x['comparisons'].items():
            print(role,{k:v for k,v in comp.items() if k!='records'})
