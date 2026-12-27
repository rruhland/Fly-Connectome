"""CL1680. Grade three new histories with three carried reference histories."""
import json
from pathlib import Path
import sys

from . import shared_opening as sim, opening_tree_score as old
from .opening_tree_score import audit, baseline, repeat, roster, stop, span, src, gap, read
from .shared_opening import ROOT, MODES, active

CACHED = ('carrier','span','tree')
ALL = (*CACHED,*MODES)


def path(g,mode):
    return active.path(g,mode) if mode in CACHED else sim.path(g,mode)


def block(g):
    files = [Path(__file__),ROOT/'fit.json',active.ROOT/f'check-{g}.json',
             roster.ROOT/f'cost-flex-{g}.json',*(Path(m.__file__) for m in
             (old,sim,sim.fit,active,roster,audit,stop,repeat,baseline,span,old.past))]
    fit = json.loads(files[1].read_bytes())
    previous = json.loads(files[2].read_bytes())
    clock = json.loads(files[3].read_bytes())['receipts']
    for d in (fit,previous):
        assert src.pins(list(map(Path,d['pins'])))==d['pins']
    models = span.models(files)
    batch,ends,proof = {},{},{}
    cost = 0.
    for k in ALL:
        p = path(g,k)
        files.append(p)
        batch[k] = rows = read(p)
        ends[k] = stop.settle(rows,roster.alternate(g))
        if k in CACHED:
            continue
        mode = sim.role(k)
        f = ROOT/f'cost-{mode}-{g}.json'
        files.append(f)
        rec = json.loads(f.read_bytes())
        assert src.pins(list(map(Path,rec['pins'])))==rec['pins']
        cost += rec['cpu']
        proof[k] = old.certify(rows,mode,models,fit)
        with active.config(),roster.config():
            for r,frames,ref in zip(rows,rec['receipts'],clock,strict=True):
                old.check_age(frames,ref,active.AGE[g])
                stop.timing.verify(r,frames,gap.clock(g))
                if r['offer']==8:
                    assert not any(t['started'] for t in r['trace'])
            proof[k].update(removed=baseline.masks(rows,rec['log'],g))
        with sim.condition():
            proof[k].update(reissued=repeat.replay(rows,g,mode,active.condition),
                            actuator=audit.receipts(rows,roster.alternate(g)))
    checks = []
    for i,r in enumerate(batch['carrier']):
        arms = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(b) for b in arms.values()))
        item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],group=g,common=len(common),
                    kind=roster.style(g,r['offer']),events={})
        for k,a in arms.items():
            assert all(a[n]==r[n] for n in ('level','seed','angle','release_z','offer','sign'))
            item['events'][k] = old.validate(a,True)
            m = baseline.grade(a,common,ends[k][i])
            full = audit.interval(a)
            choices = [t['recourse'] for t in a['trace'] if t.get('recourse')]
            m.update(full_motion=audit.movement(a,full),active_length=len(full),
                     choice=[choices[-1]['a'],choices[-1]['b']] if choices else None,
                     impacts=a['contacts'][:4],diff=baseline.difference(r,a,i==0))
            assert not m['excess'] and (not m['end'] or m['end']['pitch']<=4)
            if k in CACHED:
                assert m['hits']==previous['rows'][i][k]['hits']
            item[k] = m
        if i==0:
            assert [t['issued'] for t in arms['reset']['trace']]==[t['issued'] for t in arms['carry']['trace']]
        item['base'] = item['carrier']
        checks.append(item)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks,proof=proof,cpu=cost+gap.job.base.cpu(),pins=src.pins(files)),f,allow_nan=False)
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
        print(k,s['hits'],s['reached'],s['by_level'],s['motion']['measured']['fast'],s['phases'])
    contrasts = {k:baseline.contrast(rows,'carry',k) for k in ALL if k!='carry'}
    for k,c in contrasts.items():
        c['lost_first'] = [r['seed'] for r in rows if r[k]['hits'] and not r['carry']['hits']]
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,contrasts=contrasts,cpu=sum(d['cpu'] for d in data)+gap.job.base.cpu(),
                  pins=src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
