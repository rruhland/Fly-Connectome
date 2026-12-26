"""CL1587. Independently rebuild protected pitch movements and active feedback."""
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import position_play as run, flight_band_score as grade
from .position_play import ROOT, PANELS, JOBS, job, fit
from .flight_band_score import old, timing, audit

STEP = fit.ref.STEP


def decisions(rows,mode):
    w = np.array(json.loads((fit.ROOT/'fit.json').read_bytes())['learned']).reshape(-1,fit.N)
    queue = []
    initial = old.law.active.state(old.law.response.Profile())
    for r in rows:
        x = None
        local = old.law.Session('instant')
        local.begin()
        o = np.array(r['prefix']['origin'][1:4])/STEP
        u = v = np.zeros(3)
        for t in r['trace']:
            now = np.array(t['issued'][1:4])/STEP-o
            p,c,e = t.get('position'),t['choice'],t['effect']
            if t['started']:
                now_body = local.read(np.array(t['encoder']))
            if c and mode!='base':
                if x is None and e['n']==1 and e['request'] and e['ratio'] is not None:
                    start = e['request']['time']
                    body = dict(fixed=initial,carry=c['body'],reset=now_body)[mode]
                    speed = t['opening']['rise']/t['opening']['ratio']
                    x = fit.features(e['ratio'],speed,body,o,u)
                assert bool(p)==(x is not None)
                d = None
                if p:
                    h = 30*(start-t['obs']['now']-.5)
                    target = fit.basis(np.array(h))@w@x.T
                    np.testing.assert_allclose([h,*target,*body],[p['h'],*p['goal'],*p['body']],rtol=0,atol=1.e-8)
                    limit = 4 if h<=0 else 7
                    d = fit.step(target,u,v,o,limit)
                    np.testing.assert_array_equal(now,u+d)
                    np.testing.assert_array_equal(p['adjusted'],(u+d)*STEP)
                    assert abs(d-v).max()<=limit and abs(d).max()<=8
                queue.append(d)
            else:
                assert not p
            if t['started']:
                local.accept((now-u)*STEP)
            u,v = now,now-u
    return queue


def verify(g,panel,mode,rows,packets):
    queue = decisions(rows,mode)
    stream = iter(queue)
    safe = old.law.safe
    def replay(d,u,o):
        if mode=='base':
            return safe(d,u,o)
        expected = next(stream)
        return expected if expected is not None else safe(d,u,o)
    with run.config(panel) as clock:
        if packets is not None:
            for r,frames in zip(rows,packets,strict=True):
                timing.verify(r,frames,clock)
        with patch.object(old,'OFFERS',job.OFFERS),patch.object(old.law,'safe',replay):
            proof = old.verify(rows,g,clock,'instant')
    assert next(stream,None) is None
    return [*proof,sum(v is not None for v in queue)]


def source(g,panel,mode,files):
    path = run.path(g,panel,mode)
    files.append(path)
    rows = json.loads(gzip.decompress(path.read_bytes()))
    if mode=='base':
        directory = run.varied.ROOT if panel=='mixed' else run.desk.ROOT
        cost = directory/f'cost-{g}.json'
        files.append(cost)
        source = json.loads(cost.read_bytes())
        assert job.base.digest(path)==source['pins'][str(path)]
        receipts = source['receipts']
        return rows,receipts['base'] if panel=='mixed' else receipts['locked']['instant'],0.
    cost = ROOT/f'cost-{JOBS.index((panel,mode))}-{g}.json'
    files.append(cost)
    record = json.loads(cost.read_bytes())
    for name,h in record['pins'].items():
        assert job.base.digest(name)==h
        files.append(Path(name))
    return rows,record['receipts'],record['cpu']


def pair(arms):
    ref = arms['base']
    first = ref['offer']==0
    common = set.intersection(*(audit.interval(r) for r in arms.values()))
    result = dict(seed=ref['seed'],offer=ref['offer'],level=ref['level'])
    for mode,r in arms.items():
        assert ref['seed']==r['seed'] and r['level']==ref['level']
        if first:
            for k in ('prefix','cue','warm','idle','x','local_body'):
                assert r[k]==ref[k]
        edit = None
        for a,b in zip(ref['trace'],r['trace'],strict=True):
            if first:
                assert a['encoder']==b['encoder'] and a['obs']==b['obs']
            if a['issued']!=b['issued']:
                edit = b['i']
                if first:
                    assert b.get('position')
                break
        used = [t for t in r['trace'] if t.get('position')]
        result[mode] = dict(grade.summarize(r,common),change=edit,reads=len(used),
                            estimated=used[0]['position']['body'] if used else None)
    if first and 'reset' in arms:
        assert arms['reset']==arms['carry']
    return result


def group(g,panel,files):
    batch,proof = {},{}
    cpu = 0.
    for mode in ['base']+[k for a,k in JOBS if panel==a]:
        rows,packets,cost = source(g,panel,mode,files)
        proof[mode] = verify(g,panel,mode,rows,packets)
        cpu += cost
        batch[mode] = rows
    out = [pair(dict(zip(batch,arms,strict=True))) for arms in zip(*batch.values(),strict=True)]
    return out,proof,cpu


def evaluate(panel,files):
    rows,proof,cpu = [],[],0.
    for g in range(4):
        cases,checks,cost = group(g,panel,files)
        rows.extend(cases)
        proof.append(checks)
        cpu += cost
        print(panel,g,checks,flush=True)
    for r in rows:
        r['zero'] = r['base']
    stats = grade.aggregate(rows,tuple(proof[0]))
    for r in rows:
        del r['zero']
    for k,v in stats.items():
        v.update(used=sum(bool(r[k]['reads']) for r in rows),
                 first=[r[k]['hits'] for r in rows if not r['offer']],
                 changed=sum(r[k]['change'] is not None for r in rows),
                 lost_pair=[r['seed'] for r in rows if r['base']['hits']>=2>r[k]['hits']])
        print(k,v['hits'],v['pairs'],v['displaced'],v['movement']['measured']['fast'],v['movement']['tail'],flush=True)
    return dict(rows=rows,proof=proof,stats=stats,cpu=cpu)


def main():
    files = grade.sources()+[Path(__file__)]
    summaries = {k:evaluate(k,files) for k in PANELS}
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(panels=summaries,pins=fit.src.pins(files),audit=job.base.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
