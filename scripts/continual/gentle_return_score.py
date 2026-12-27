"""CL1668. Audit all coupled optomechanical histories and memory comparisons."""
import json
from pathlib import Path
import sys

from . import gentle_return as sim, motor_recourse_score as past
from .gentle_return import ROOT,MODES,gap,src
from .motor_recourse_score import read,stop,audit,repeat,baseline,validate,verify


def block(g):
    files = [Path(m.__file__) for m in (sim,past,past.study,past.values,past.study.motor,baseline,
                past.carrier,repeat,stop,audit,past.job.law,past.run)]
    files.append(Path(__file__))
    proof,batch,ends = {},{},{}
    cost = 0.
    for mode in MODES:
        f,p = ROOT/f'cost-{mode}-{g}.json',sim.path(g,mode)
        files.extend((f,p))
        rec = json.loads(f.read_bytes())
        assert src.pins(list(map(Path,rec['pins'])))==rec['pins']
        cost += rec['cpu']
        batch[mode] = rows = read(p)
        proof[mode] = verify(rows,mode)
        with sim.config():
            for r,frames in zip(rows,rec['receipts'],strict=True):
                assert r['angle']==sim.ANGLES[g][0]
                stop.timing.verify(r,frames,gap.clock(g))
                if r['offer']==8:
                    assert not any(t['started'] for t in r['trace'])
            proof[mode].update(removed=baseline.masks(rows,rec['log'],g))
        proof[mode].update(reissued=repeat.replay(rows,g,mode,sim.condition),
                actuator=audit.receipts(rows,sim.alternate(g)))
        ends[mode] = stop.settle(rows,sim.alternate(g))
    checks = []
    for i,r in enumerate(batch['carrier']):
        arms = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(b) for b in arms.values()))
        item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],group=g,common=len(common),
                    kind=sim.style(g,r['offer']),events={},launch=None)
        if r['offer']!=8:
            v,w = sim.launch(r['seed'])
            item['launch'] = [v,*w]
        for k,a in arms.items():
            assert all(a[n]==r[n] for n in ('level','seed','angle','release_z','offer','sign'))
            item['events'][k] = validate(a,True)
            m = baseline.grade(a,common,ends[k][i])
            full = audit.interval(a)
            choices = [t['recourse'] for t in a['trace'] if t.get('recourse')]
            m.update(full_motion=audit.movement(a,full),active_length=len(full),
                     expiry=next((t['i'] for t in a['trace'] if t['stopped']),None),
                     choice=[choices[-1]['a'],choices[-1]['b']] if choices else None,
                     impacts=a['contacts'][:4],diff=baseline.difference(r,a,i==0))
            assert not m['excess'] and (not m['end'] or m['end']['pitch']<=4)
            item[k] = m
        if i==0:
            assert [t['issued'] for t in arms['reset']['trace']]==[t['issued'] for t in arms['flex']['trace']]
        item['base'] = item['carrier']
        checks.append(item)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks,proof=proof,cpu=cost+past.job.base.cpu(),pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in data for r in d['rows']]
    assert len({r['seed'] for r in rows})==len(rows)==28
    stats = {k:baseline.prior.summary(rows,k) for k in MODES}
    for k,s in stats.items():
        s['phases'] = [sum(r[k]['hits'] for r in rows if r['offer']//2==i) for i in range(3)]
        s['by_level'] = [sum(r[k]['hits'] for r in rows if r['level']==v) for v in (.62,.78)]
        print(k,s['hits'],s['reached'],s['by_level'],s['gains'],s['losses'])
    contrasts = {k:baseline.contrast(rows,'flex',k) for k in MODES if k!='flex'}
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,contrasts=contrasts,cpu=sum(d['cpu'] for d in data)+past.job.base.cpu(),
                  pins=src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
