"""CL1640. Audit limited and full actions taken before optical expiry."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import paired_position as sim, waiting_flight_score as prior
from .paired_position import ROOT, job,active,fit,cap,PANELS
from .waiting_flight_score import repeat,stop,audit

MODES = ('base','cap','paired')


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def mark(r,original):
    stream = iter(r['detections'])
    detail = []
    u = np.array(r['prefix']['origin'][1:4])
    for j,(t,age) in enumerate(zip(r['trace'],stop.batch.ages(r),strict=True)):
        paired = False
        now = t['obs']['now']
        for _ in t['obs']['samples']:
            d = next(stream)
            assert d['gate']['read']==now
            paired = sim.paired(d['gate']['stamp'],d['ball'],d['face'],d['wrist'],now)
        if original:
            t['obs']['pairNow'] = paired
        assert t['obs']['pairNow']==paired
        if t['choice']:
            info = t['visionBound']
            if original:
                info['pair'] = paired
            assert info['pair']==paired and abs(info['age']-age)<1.e-8
            new = np.array(t['issued'][1:4])
            raw = np.array(info['raw'])/audit.STEP
            prior = (u-np.array(r['prefix']['origin'][1:4]))/audit.STEP
            d = raw-prior
            if age>.120-1/30 and abs(d).max()>4:
                detail.append(dict(seed=r['seed'],read=t['i'],pair=paired,
                          possible_change=int(abs(d).max()),next_stop=r['trace'][j+1]['stopped']
                          if j+1<len(r['trace']) else None))
                if not paired:
                    d = np.clip(d,-4,4)
            np.testing.assert_array_equal(new,u+d*audit.STEP)
        u = np.array(t['issued'][1:4])
    assert next(stream,None) is None
    return detail


def verify(rows,panel,g,receipts):
    stream = iter((age,t['visionBound']) for r in rows
              for t,age in zip(r['trace'],stop.batch.ages(r),strict=True) if t['choice'])
    safe = stop.old.law.safe
    def protected(delta,u,o):
        age,info = next(stream)
        d = safe(delta,u,o)
        np.testing.assert_array_equal((u+d)*audit.STEP,info['raw'])
        if age>.120-1/30 and not info['pair']:
            d = np.clip(d,-4,4)
        np.testing.assert_array_equal((u+d)*audit.STEP,info['adjusted'])
        return d
    with active.config(panel) as clock:
        for r,p in zip(rows,receipts,strict=True):
            stop.timing.verify(r,p,clock)
        with patch.object(stop.old,'OFFERS',job.OFFERS),patch.object(stop.old.law,'safe',protected):
            stats = stop.old.verify(rows,g,clock,'instant')
    assert next(stream,None) is None
    return stats


def block(g,panel):
    files = [Path(__file__),Path(sim.__file__),sim.JS,Path(prior.__file__),Path(stop.__file__),
             Path(repeat.__file__),Path(stop.old.__file__),ROOT/'PROTOCOL.md']
    base,_,_ = prior.ref.source(g,panel,'base',files)
    prev = cap.path(g,panel)
    files.append(prev)
    limited = read(prev)
    source = ROOT if g==1 else cap.ROOT
    cost = source/f'cost-{panel}-{g}.json'
    files.append(cost)
    data = json.loads(cost.read_bytes())
    assert fit.src.pins(list(map(Path,data['pins'])))==data['pins']
    if g==1:
        files.append(sim.path(g,panel))
        rows = read(sim.path(g,panel))
    else:
        rows = deepcopy(limited)
    details = [x for r in rows for x in mark(r,g!=1)]
    assert g==1 or not any(x['pair'] for x in details)
    proof = verify(rows,panel,g,data['receipts'])
    count = repeat.replay(rows,g,panel,sim.condition)
    with active.config(panel) as clock,job.condition(g,clock,'instant',[]) as src:
        mech = src.play.job.run.alternate(g)
    batch = dict(base=base,cap=limited,paired=rows)
    ends = {k:stop.settle(seq,mech) for k,seq in batch.items()}
    checks = []
    same = True
    for i,r in enumerate(rows):
        cases = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(a) for a in cases.values()))
        item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],group=g,common=len(common))
        for k,a in cases.items():
            assert all(a[n]==r[n] for n in ('level','seed','angle','release_z','offer'))
            item[k] = prior.measure(a,'base',common,ends[k][i])
        item['diff'] = None
        for a,b in zip(limited[i]['trace'],r['trace'],strict=True):
            if same:
                assert a['obs']=={k:v for k,v in b['obs'].items() if k!='pairNow'}
                assert a['measured']==b['measured']
            if a['issued']!=b['issued']:
                if same:
                    assert b['visionBound']['pair'] and b['visionBound']['age']>.120-1/30
                    same = False
                item['diff'] = a['i']
                break
        checks.append(item)
    assert same==(g!=1)
    with (ROOT/f'check-{panel}-{g}.json').open('x') as f:
        json.dump(dict(rows=checks,detail=details,proof=proof,count=count,
          cpu=job.base.cpu()+(data['cpu'] if g==1 else 0.),pins=fit.src.pins(files)),f,allow_nan=False)
        f.write('\n')


def finalize():
    stats = {}
    files = [Path(__file__)]
    cost = 0.
    for panel in PANELS:
        paths = [ROOT/f'check-{panel}-{g}.json' for g in range(4)]
        files.extend(paths)
        data = [json.loads(f.read_bytes()) for f in paths]
        rows = [r for d in data for r in d['rows']]
        assert len({r['seed'] for r in rows})==len(rows)==(28 if panel=='mixed' else 20)
        stats[panel] = {k:prior.summary(rows,k) for k in MODES}
        cost += sum(d['cpu'] for d in data)
        print(panel,stats[panel]['paired'])
    with (ROOT/'results.json').open('x') as out:
        json.dump(dict(stats=stats,cpu=cost+job.base.cpu(),pins=fit.src.pins(files)),out,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]),sys.argv[2])
    else:
        finalize()
