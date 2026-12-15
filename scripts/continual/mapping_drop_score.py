"""CL197. Reconstruct visual inference and public commands and recount verified flights."""
from pathlib import Path
import sys
import numpy as np
from . import mapping_drop as study,single_drop_score as previous
from .mapping_drop import (ROOT,CAP,SEED,KEYS,CATALOGS,PROFILES,ROLES,drop,old,
                           _read,_write,digest)


def summary(rows):
    result = {}
    for k in ROLES:
        v = [r['trials'][k] for r in rows]
        x = np.array([a['drift'] for a in v])
        y = np.array([r['trials']['six']['drift'] for r in rows])
        rises = [a['rise'] for a in v if a['rise'] is not None]
        result[k] = dict(awards=len(rises),rise_mm=float(np.median(rises)) if rises else None,
            median=float(np.median(x)),mean=float(x.mean()),active=sum(a['alive'] for a in v),
            flights=sum(a['flights'] for a in v),better=int((y<x).sum()),worse=int((y>x).sum()),
            first_visible=sum(a['before'] for a in v),unseen=sum(a['first'] is None for a in v),
            missing=sum(a['missing'] for a in v),ticks=sum(a['ticks'] for a in v),
            angle_error=float(np.median([abs(r['twist']-a['angle']) for r,a in zip(rows,v,strict=True)])))
    six,zero,one = (result[k] for k in ('six','zero','one'))
    passed = (six['awards']>=6 and six['median']+15<=zero['median'] and six['median']<one['median']
              and zero['better']>=5 and six['active']>=zero['active'])
    return dict(n=len(rows),stats=result,passed=passed)


def metrics(d):
    v = previous.metrics(d)
    trial = d['trial']
    first = next((i for i,row in enumerate(d['history']) if row[2] is not None),None)
    contacts = [e['time'] for e in trial['events'] if e['kind']=='contact']
    missing = sum(row[2] is None for row in d['history'])
    return dict(**v,first=first,missing=missing,ticks=trial['ticks'],reason=trial['reason'],
                before=bool(contacts and first is not None and first/60<contacts[0]))


def report(reissue=True):
    if reissue:
        sys.setrecursionlimit(5000)
        from scripts.experimental import tt2380_wrist_timing as timing
    files = {Path(__file__),Path(previous.__file__)}
    z,reader = study.load(files)
    rows = []
    cpu = 0.
    for slot in range(4):
        meta = ROOT/f'run-{slot}.json'
        files.add(meta)
        m = _read(meta)
        assert all(digest(f)==h for f,h in m['pins'].items())
        cpu += m['cpu']
        for item in m['rows']:
            idx = item['index']
            panel,pos = divmod(idx,8)
            key,i = KEYS[pos]
            assert slot==key
            bank = study.banks(z,panel,pos)
            np.testing.assert_array_equal(study.table_commands(bank,z['images'][panel,:,0]),item['table'])
            path = ROOT/f'first-{idx}.npz'
            assert m['pins'][str(path)]==digest(path)
            opening = z['table'][panel,pos,0]
            with np.load(path) as f:
                assert f['rgb'].shape==(288,384,3)
                moves,aligned = study.moves(bank,reader,f['rgb'],opening[3])
            assert item['aligned']==aligned
            trials = {}
            for role in ROLES:
                path = ROOT/f'{idx}-{role}.json.gz'
                assert m['pins'][str(path)]==digest(path)
                d = _read(path)
                t = d['trial']
                assert d['amount']==moves[role] and d['method']==role and d['role']=='frozen' and d['act']==0
                assert t['view']=='wrist' and t['seed']==SEED+idx
                assert all(t['physics'][k]==v for k,v in PROFILES[i].items())
                assert all(v==PROFILES[i].get(k,1.) for k,v in t['physics'].items())
                assert t['ticks']==len(d['history'])==len(t['actions'])<=CAP
                assert t['ticks']==CAP or t['reason']
                assert np.max(np.abs(t['actions']))<=.35 and not np.any(np.array(t['actions'])[:,5])
                assert d['final']==dict(e=.8,g=9.81,bias=[0.,0.],trials=0,drift=0.,slide=d['final']['slide'])
                if role=='six':
                    start = d['history'][0],t['events'][0]
                assert start==(d['history'][0],t['events'][0])
                if reissue:
                    with old.controller(d['amount']):
                        drop.j.reissue(timing,d)
                trials[role] = metrics(d)
            rows.append(dict(index=idx,panel=panel,physics=i,launch=int(z['launch'][panel,pos]),
                            history=study.history(panel,pos),legal=bool(opening[0]),aligned=aligned,
                            measured=bool(np.isfinite(opening[3])),twist=CATALOGS[panel].TOOLS[slot],trials=trials))
    rows.sort(key=lambda r:r['index'])
    assert [r['index'] for r in rows]==list(range(16)) and len({r['launch'] for r in rows})==16
    panels = [summary(rows[:8]),summary(rows[8:])]
    physics = [summary([r for r in rows if r['physics']==k]) for k in (0,1)]
    return dict(rows=rows,all=summary(rows),panels=panels,physics=physics,cpu=cpu,
              passed=all(p['passed'] for p in panels),
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['passed'],sum(x['aligned'] for x in r['rows']),sum(x['measured'] for x in r['rows']))
    for panel in [r['all'],*r['panels'],*r['physics']]:
        print(panel['passed'])
        for k,v in panel['stats'].items():
            print(k,*(round(v[m],3) for m in ('median','mean','better','worse','awards','active','flights',
                                            'first_visible','unseen','missing','ticks','angle_error')))
