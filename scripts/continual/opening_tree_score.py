"""CL1678. Audit all coupled optomechanical histories and memory comparisons."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import contact_span_screen as span

from . import opening_tree_play as sim, motor_recourse_score as past
from .opening_tree_play import ROOT,MODES,gap,src,roster
from .motor_recourse_score import read,stop,audit,repeat,baseline,validate,verify


def certify(rows,mode,models,fit):
    if mode=='carrier':
        return verify(rows,mode)
    if mode=='span':
        with patch.object(past.values,'model',lambda _:models['span']):
            return verify(rows,'flex')

    def choose(model,t,r,role):
        node = sim.fit.decide(fit['tree'],[7*t[0],1.15*t[1]])
        band = int(r is not None and r[4]*.091>fit['threshold'])
        return node['a'],node['b'][band]

    with (patch.object(past.values,'model',lambda _:models['flex']),
          patch.object(past.values,'choose',choose)):
        return verify(rows,'flex' if mode=='tree' else mode)


def check_age(current,reference,extra):
    # The camera phase changes with the new seed. Check age and duration
    # against the corresponding original offer, without matching timestamps.
    t0,d0,x0,y0 = reference[0]
    assert len(current)>0
    for t,d,x,y in current:
        assert x<=y<=t
        assert abs((t+d-x)-(t0+d0-x0)-extra)<1.e-10
        assert abs((t+d-y)-(t0+d0-y0)-extra)<1.e-10


def block(g):
    files = [Path(m.__file__) for m in (sim,past,past.study,past.values,past.study.motor,baseline,
                past.carrier,repeat,stop,audit,past.job.law,past.run)]
    timing = roster.ROOT/f'cost-flex-{g}.json'
    clock = json.loads(timing.read_bytes())['receipts']
    files.extend([Path(__file__),timing,ROOT/'fit.json',Path(sim.fit.__file__),
                  Path(span.__file__),Path(roster.__file__)])
    fit = json.loads((ROOT/'fit.json').read_bytes())
    assert fit['tree']==fit['no_memory']
    models = span.models(files)
    proof,batch,ends = {},{},{}
    cost = 0.
    for mode in MODES:
        f,p = ROOT/f'cost-{mode}-{g}.json',sim.path(g,mode)
        files.extend((f,p))
        rec = json.loads(f.read_bytes())
        assert src.pins(list(map(Path,rec['pins'])))==rec['pins']
        cost += rec['cpu']
        batch[mode] = rows = read(p)
        proof[mode] = certify(rows,mode,models,fit)
        with sim.config(),roster.config():
            for r,frames,ref in zip(rows,rec['receipts'],clock,strict=True):
                check_age(frames,ref,sim.AGE[g])
                assert r['angle']==sim.ANGLES[g][0]
                stop.timing.verify(r,frames,gap.clock(g))
                if r['offer']==8:
                    assert not any(t['started'] for t in r['trace'])
            proof[mode].update(removed=baseline.masks(rows,rec['log'],g))
        proof[mode].update(reissued=repeat.replay(rows,g,mode,sim.condition),
                actuator=audit.receipts(rows,roster.alternate(g)))
        ends[mode] = stop.settle(rows,roster.alternate(g))
    checks = []
    for i,r in enumerate(batch['carrier']):
        arms = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(b) for b in arms.values()))
        item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],group=g,common=len(common),
                    kind=roster.style(g,r['offer']),events={},launch=None)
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
            assert [t['issued'] for t in arms['reset']['trace']]==[t['issued'] for t in arms['tree']['trace']]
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
        print(k,s['hits'],s['reached'],s['by_level'],s['motion']['measured']['fast'],s['phases'])
    contrasts = {k:baseline.contrast(rows,'tree',k) for k in MODES if k!='tree'}
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,contrasts=contrasts,cpu=sum(d['cpu'] for d in data)+past.job.base.cpu(),
                  pins=src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
