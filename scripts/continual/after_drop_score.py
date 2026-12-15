"""CL169. Check the complete post-drop trajectories and paired first decisions."""
from pathlib import Path
import sys
import numpy as np
from . import after_drop as run,live_impulse_score as audit,single_drop_score as prior
from .after_drop import ROOT,ROLES,live,source,_read,digest
from .live_score import _write


def comparison(rows):
    gain = sum(r['net']>0 for r in rows)
    loss = sum(r['net']<0 for r in rows)
    total = sum(r['delta'] for r in rows)
    return dict(n=len(rows),gain=gain,loss=loss,net=gain-loss,delta=total)


def contrast(rows):
    all_rows = comparison(rows)
    panels = [comparison([r for r in rows if r['panel']==i]) for i in range(2)]
    legal = comparison([r for r in rows if r['legal']])
    fault = comparison([r for r in rows if not r['legal']])
    passed = all_rows['net']>=2 and all_rows['delta']>0 and all(p['net']>0 for p in panels)
    return dict(passed=passed,overall=all_rows,panels=panels,legal=legal,fault=fault,rows=rows)


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body,tt462_streak_match as match
    arm = body.Arm()
    limits_file = live.base.deck.live_wing.w.m.cap.DATA
    state = source.ROOT/'results.json'
    prev = _read(state)
    assert prev['advance'] and prev==prior.report(False)
    files = {Path(__file__),Path(run.__file__),Path(audit.__file__),Path(audit.audit.__file__),
             body.MODEL,F.BANK,limits_file,live.sensor.entry.DATA,state}
    with np.load(F.BANK) as f,np.load(limits_file) as l,np.load(live.sensor.entry.DATA) as v:
        bank,limits,shift = dict(f),l['limits'],v['shift']
    games = {role:[] for role in ROLES}
    commands,cpu = 0,0.
    source_ids = {r['launch'] for r in prev['rows']}
    current = set()
    with run.context(),run.setup():
        for slot in range(4):
            ref = _read(source.ROOT/f'case-{slot}/zero/direct/geometry.json')
            for role in ROLES:
                path = live.folder(slot,role)
                plan,meta,geo = [path/k for k in ('protocol.json','fixed.json','geometry.json')]
                files.update((plan,meta,geo))
                p,r = _read(plan),_read(meta)
                assert p==run.protocol(slot,role) and ref==_read(geo)
                assert all(digest(k)==h for k,h in p['pins'].items())
                assert r['protocol']==digest(plan) and len(r['files'])==4
                cpu += r['cpu']
                for i,(sig,amount) in enumerate(zip(r['files'],run.memory(slot,role),strict=True)):
                    f = path/f'fixed-{i:02}.json.gz'
                    files.add(f)
                    assert digest(f)==sig
                    g = _read(f)
                    assert g['protocol']==r['protocol'] and g['start']==g['end']==p['start'] and g['complete']
                    assert match.verify_stream(g,p['deck'],i)==r['stats']['scores'][i]
                    assert amount==prev['rows'][4*slot+i]['trials'][role]['angle']
                    commands += audit.replay(arm,shift,'zero',g,amount,F,bank,limits)['commands']
                    current.add(audit.audit.live_score.first(g)['card']['id'])
                    games[role].append(g)
    assert len(current)==16 and source_ids.isdisjoint(current)
    summary = {k:audit.audit.summarize(x) for k,x in games.items()}
    paired = {}
    for role in ('zero','sign','vision'):
        rows = []
        for i,(a,b,old) in enumerate(zip(games[role],games['write'],prev['rows'],strict=True)):
            change = audit.compare(a,b)
            assert change['change'] in (None,0)
            assert int(change['after'])-int(change['before'])==change['net']
            rows.append(dict(**change,panel=old['panel'],legal=old['legal'],source=old['launch']))
        paired[role] = contrast(rows)
    sign = paired['sign']['overall']
    return dict(summary=summary,paired=paired,commands=commands,cpu=cpu,
                reuse=paired['zero']['passed'],scale=sign['net']>0 and sign['delta']>0,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['reuse'],r['scale'],r['commands'],r['cpu'])
    for name,d in r['summary'].items():
        print(name,{k:d[k] for k in ('scores','median','total','zeros','replies')})
    for name,d in r['paired'].items():
        print(name,{k:v for k,v in d.items() if k!='rows'})
