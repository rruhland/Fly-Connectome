"""CL1555. Independently check the recorded impacts, earlier public lessons and every action."""
import gzip
import json
import math
from pathlib import Path

import numpy as np

from . import flight_band_score as score, flight_switch as run
from .flight_switch import ROOT, job, PLAYERS, PANELS, FRAME, OFFERS


def mechanical(panel, rows, records):
    # Check the passive contact equation directly against the measured normal impulse.
    ratio = .027 if panel=='both' else 0.
    _, damping, _ = run.law.calibration(panel,.62,2.,0.)
    b = damping*2.
    if damping:
        assert abs(run.law.equation(b,.62+1.62*ratio)) < 1.e-12
    contacts = [h for r in rows for h in r['contacts']]
    worst = 0.
    for hit,r in zip(contacts,records,strict=True):
        assert hit['time']==r['time'] and hit['radius']==r['radius']
        e = r['impulse']/r['closing']-1.
        assert abs(e-r['coefficient'])<1.e-9
        q = ratio*(1+4*(hit['radius']/.076)**2)
        loss = e+q*(1+e)
        b = damping*r['closing']
        residual = abs(math.log1p(-b*loss)+b*loss-math.log1p(b)+b) if damping else abs(loss-.62)
        assert 0.<e<=1 and residual<1.e-8
        worst = max(worst,residual)
    return dict(n=len(contacts), error=worst)


def group(g,panel,receipts):
    proof, sets = {}, {}
    for player in PLAYERS:
        packets = receipts[player]
        data = run.path(g,panel,player)
        rows = sets[player] = json.loads(gzip.decompress(data.read_bytes()))
        def setup(group, clock, policy, frames):
            assert clock==FRAME
            return run.condition(group,panel,policy,frames,[])
        commands, count = score.inspect(rows,g,FRAME,player,setup)
        for r,frames in zip(rows,packets['frames'],strict=True):
            score.timing.verify(r,frames,FRAME)
        proof[player] = dict(commands=commands, receipts=count,
                             mechanical=mechanical(panel,rows,packets['contacts']))
    rows = score.compare(sets)
    for i,r in enumerate(rows):
        for player,records in sets.items():
            row = records[i]
            r[player]['end'] = row['end']
            r[player]['reference_diff'] = r[player]['reference']!=r['zero']['reference']
        assert r['offer']==OFFERS[i]
    return rows,proof


def phase(rows):
    out = {}
    for label, offers in [('start',[0]),('second',[1]),('switch',[2]),('repeat',[3]),
                          ('restore',[4]),('final',[5])]:
        series = [r for r in rows if r['offer'] in offers]
        out[label] = {k:dict(hits=sum(r[k]['hits'] for r in series),
                           missed=sum(r[k]['ordinary']<2 for r in series),
                           changed=sum(r[k]['reference_diff'] for r in series)) for k in PLAYERS}
    return out


def compare(a):
    player,base,reverse = [a[k] for k in PLAYERS]
    net = np.subtract(player['setups'],base['setups'])
    return dict(net=int(net.sum()),without_best=int(net.sum()-max(0,net.max())),
                beats_reverse=player['hits']>reverse['hits'],
                lost_second=int(np.sum((np.array(base['runs'])>0)&(np.array(player['runs'])==0))),
                rapid=player['movement']['measured']['fast']<=base['movement']['measured']['fast'],
                held=player['held'])


def main():
    files = score.sources()+[Path(__file__)]
    cpu, receipts = score.load_costs(ROOT,files)
    results = {}
    for panel in PANELS:
        rows, evidence = [], []
        for g in range(4):
            batch, proof = group(g,panel,receipts[g][panel])
            rows.extend(batch)
            evidence.append(proof)
            print(panel,g,'verified',flush=True)
        stats = score.aggregate(rows,PLAYERS)
        check = compare(stats)
        results[panel] = dict(rows=rows, evidence=evidence, stats=stats, phase=phase(rows), criteria=check)
        for k,s in stats.items():
            print(k,s['hits'],s['offers'],s['gained'],s['displaced'],flush=True)
        print(check,flush=True)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(panels=results,pins=job.law.source.pins(files),generation=cpu,
                       audit=job.base.cpu()), f, allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
