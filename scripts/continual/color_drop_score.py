"""CL267. Verify factual observations, masking, chosen commands and native awards."""
from pathlib import Path
import sys
import numpy as np
from . import mapping_drop_score as metric,color_drop as study
from .color_drop import ROOT,ROLES,IDS,job,old,drop,digest,_read,_write


def check_mask(d):
    raw = d['raw']
    if d['method']=='gap':
        seen = [i for i,v in enumerate(raw) if v is not None]
        start = seen[11]+1 if len(seen)>=12 and seen[11]+1<len(raw) else None
        assert d['gap']==start
    else:
        assert d['gap'] is None
        start = None
    for i,(v,(_,_,z)) in enumerate(zip(raw,d['history'],strict=True)):
        assert z==(None if start is not None and start<=i<start+6 else v)
    return sum(v is not None for v in raw[start:start+6]) if start is not None else 0


def summarize(rows):
    stats = {}
    for role in ROLES:
        u = [r['trials']['six'] for r in rows]
        v = [r['trials'][role] for r in rows]
        pair = list(zip(u,v,strict=True))
        stats[role] = dict(median=float(np.median([t['drift'] for t in v])),
             active=sum(t['alive'] for t in v),flights=sum(t['flights'] for t in v),
             seen=sum(t['first'] is not None for t in v),missing=sum(t['missing'] for t in v),
             ticks=sum(t['ticks'] for t in v),gain=sum(a['alive'] and not b['alive'] for a,b in pair),
             loss=sum(b['alive'] and not a['alive'] for a,b in pair),
             lower=sum(a['drift']<b['drift'] for a,b in pair),higher=sum(a['drift']>b['drift'] for a,b in pair))
    return stats


def gates(s):
    a = s['six']
    return dict(color=a['active']>=3 and s['orange_six']['loss']<=1 and
                    a['median']+15<=s['zero']['median'] and s['orange_six']['median']+15<=s['orange_zero']['median'],
                practice=a['active']>s['one']['active'] and a['median']<s['one']['median'],
                outage=s['gap']['active']>=3 and s['gap']['gain']<=1)


def report(reissue=True):
    if reissue:
        sys.setrecursionlimit(5000)
        from scripts.experimental import tt2380_wrist_timing as timing
    files = {Path(m.__file__) for m in (metric,study,metric.previous)}
    files.add(Path(__file__))
    z,reader = job.load(files)
    rows = []
    cpu = 0.
    for idx in IDS:
        meta = ROOT/f'run-{idx}.json'
        files.add(meta)
        data = _read(meta)
        assert all(digest(p)==h for p,h in data['pins'].items())
        cpu += data['cpu']
        panel,pos,slot,profile = study.setup(idx)
        bank = job.banks(z,panel,pos)
        np.testing.assert_array_equal(job.table_commands(bank,z['images'][panel,:,0]),data['table'])
        path = ROOT/f'first-{idx}.npz'
        assert data['pins'][str(path)]==digest(path)
        with np.load(path) as f:
            choices = {k:job.moves(bank,reader,f[k],np.nan) for k in ('orange','white')}
        trials = {}
        for role in ROLES:
            path = ROOT/f'{idx}-{role}.json.gz'
            assert data['pins'][str(path)]==digest(path)
            d = _read(path)
            moves,aligned = choices['orange' if role.startswith('orange_') else 'white']
            assert d['aligned']==aligned and d['amount']==moves[study.correction(role)]
            assert d['method']==role and d['role']=='frozen' and d['act']==0
            t = d['trial']
            assert t['seed']==study.SEED+idx and t['view']=='wrist'
            assert all(t['physics'][k]==v for k,v in profile.items())
            assert all(profile.get(k,1.)==v for k,v in t['physics'].items())
            assert len(t['actions'])==len(d['history'])==t['ticks']<=job.CAP
            assert t['ticks']==job.CAP or t['reason']
            assert np.max(np.abs(t['actions']))<=.35 and not np.any(np.array(t['actions'])[:,5])
            assert d['final']==dict(e=.8,g=9.81,bias=[0.,0.],trials=0,drift=0.,slide=d['final']['slide'])
            if role=='six':
                first = d['history'][0][:2],t['events'][0]
                full = d
            assert first==(d['history'][0][:2],t['events'][0])
            withheld = check_mask(d)
            if role=='gap':
                n = d['gap']
                assert d['raw'][:n+1]==full['raw'][:n+1]
                assert t['actions'][:n]==full['trial']['actions'][:n]
            if reissue:
                with old.controller(d['amount']):
                    drop.j.reissue(timing,d)
            trials[role] = dict(**metric.metrics(d),gap=d['gap'],withheld=withheld,
                                same_commands=t['actions']==full['trial']['actions'])
        rows.append(dict(index=idx,panel=panel,history=job.history(panel,pos),profile=job.KEYS[pos][1],
                         twist=job.CATALOGS[panel].TOOLS[slot],trials=trials))
    panels = [summarize(rows[:4]),summarize(rows[4:])]
    decisions = [gates(p) for p in panels]
    return dict(rows=rows,panels=panels,all=summarize(rows),decisions=decisions,cpu=cpu,
             passed={k:all(v[k] for v in decisions) for k in decisions[0]},
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['passed'],r['decisions'])
    for k,v in r['all'].items():
        print(k,[tuple(round(t[k][f],2) for f in ('median','active','flights')) for t in r['panels']],v)
