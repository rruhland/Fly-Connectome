"""CL1676. Check timing, active readout, response histories and early loss."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import buffered_camera as sim, contact_span_screen as span
from .buffered_camera import ROOT,MODES,NORMAL,roster,gap,src
from .gentle_return_score import read,stop,audit,repeat,baseline,validate,verify,past

ALL = NORMAL+MODES


def certify(rows,g,mode,rec,clock,model):
    sim.check_clock(rec['receipts'],clock,sim.age(mode))
    if mode in ('carrier','flex'):
        proof = verify(rows,mode)
    else:
        role = 'flex' if mode in ('span','nominal') else mode
        with patch.object(past.values,'model',lambda _:model):
            proof = verify(rows,role)
    with roster.config():
        for r,frames in zip(rows,rec['receipts'],strict=True):
            stop.timing.verify(r,frames,gap.clock(g))
            if r['offer']==8:
                assert not any(t['started'] for t in r['trace'])
        proof.update(removed=baseline.masks(rows,rec['log'],g))
    if mode in ('span','nominal'):
        proof.update(reissued=repeat.replay(rows,g,mode,sim.condition))
    proof['actuator'] = audit.receipts(rows,roster.alternate(g))
    return proof


def block(g):
    files = [Path(m.__file__) for m in (sim,span,roster,past,past.study,past.values,
                         baseline,past.carrier,repeat,stop,audit,past.job.law,past.run)]
    files.extend((Path(__file__),roster.ROOT/f'check-{g}.json'))
    clock = json.loads((roster.ROOT/f'cost-flex-{g}.json').read_bytes())['receipts']
    model = span.models(files)['span']
    proof,batch,ends = {},{},{}
    cost = 0.
    for mode in ALL:
        p = sim.path(g,mode)
        files.append(p)
        batch[mode] = rows = read(p)
        if mode not in sim.CACHED:
            f = ROOT/f'cost-{mode}-{g}.json'
            files.append(f)
            rec = json.loads(f.read_bytes())
            assert src.pins(list(map(Path,rec['pins'])))==rec['pins']
            cost += rec['cpu']
            proof[mode] = certify(rows,g,mode,rec,clock,model)
        ends[mode] = stop.settle(rows,roster.alternate(g))
    checks = []
    for i,r in enumerate(batch['carrier']):
        arms = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(b) for b in arms.values()))
        item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],group=g,common=len(common),
                    kind=roster.style(g,r['offer']),events={})
        for k,a in arms.items():
            assert all(a[n]==r[n] for n in ('level','seed','angle','release_z','offer','sign'))
            item['events'][k] = validate(a,True)
            m = baseline.grade(a,common,ends[k][i])
            full = audit.interval(a)
            choices = [t['recourse'] for t in a['trace'] if t.get('recourse')]
            compare = arms['prior'] if k in NORMAL else r
            m.update(full_motion=audit.movement(a,full),active_length=len(full),
                     expiry=next((t['i'] for t in a['trace'] if t['stopped']),None),
                     choice=[choices[-1]['a'],choices[-1]['b']] if choices else None,
                     start=next((t['i'] for t in a['trace'] if t['started']),None),
                     impacts=a['contacts'][:4],diff=baseline.difference(compare,a,i==0))
            assert not m['excess'] and (not m['end'] or m['end']['pitch']<=4)
            item[k] = m
        if i==0:
            assert [t['issued'] for t in arms['reset']['trace']]==[t['issued'] for t in arms['span']['trace']]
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
    stats = {k:baseline.prior.summary(rows,k) for k in ALL}
    for k,s in stats.items():
        s['phases'] = [sum(r[k]['hits'] for r in rows if r['offer']//2==i) for i in range(3)]
        s['by_level'] = [sum(r[k]['hits'] for r in rows if r['level']==v) for v in (.62,.78)]
        print(k,s['hits'],s['reached'],s['by_level'],s['lead'],s['motion']['measured']['fast'])
    pairs = [('span',k) for k in MODES if k!='span']
    pairs += [('nominal','old'), ('nominal','prior'),('carrier','prior'),('flex','old'),('span','nominal')]
    contrasts = {i+'-'+j:baseline.contrast(rows,i,j) for i,j in pairs}
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,contrasts=contrasts,cpu=sum(d['cpu'] for d in data)+past.job.base.cpu(),
                  pins=src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
