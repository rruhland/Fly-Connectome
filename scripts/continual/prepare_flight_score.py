"""CL1638. Check what changed before and after the first delayed write."""
import gzip
import json
from pathlib import Path
import sys

from . import prepare_flight as sim, waiting_flight_score as prior
from .prepare_flight import ROOT, job, fit
from .waiting_flight_score import repeat, stop, active, audit


def compare(arms):
    a,p = arms['warm'],arms['prepared']
    assert all(a[k]==p[k] for k in ('seed','level','offer','release_z','angle'))
    if not p['offer']:
        assert all(a[k]==p[k] for k in ('warm','idle','prefix','local_body','cue','x'))
    changed = differing = None
    for u,v in zip(a['trace'],p['trace'],strict=True):
        if not p['offer'] and changed is None:
            assert all(u[k]==v[k] for k in ('obs','encoder','measured','started','stopped','waiting'))
        if v['prepared'] is not None:
            assert v['obs']['allowed'] and not v['started']
            assert not v['choice'] and v['issued']==p['prefix']['origin']
            assert v['waiting']['windows'][-1]['time']==v['prepared']['time']
            assert v['opening']['at']==v['obs']['now']+.5
        if changed is None and u['issued']!=v['issued']:
            changed = v['i']
        if differing is None and u['obs']!=v['obs']:
            differing = v['i']
    cue = [v for v in p['trace'] if v['prepared']]
    assert len(cue)<=1
    if cue:
        n = cue[0]['i']
        start = next(v for v in p['trace'] if v['started'])
        assert start['i']==n+1 and start['opening']==cue[0]['opening']
        if not p['offer']:
            assert next(t['opening'] for t in arms['base']['trace'] if t['opening'])==start['opening']
    return dict(early=bool(cue),change=changed,first_new_input=differing)


def block(g):
    cost = ROOT/f'cost-{g}.json'
    path = sim.path(g)
    data = json.loads(cost.read_bytes())
    files = [cost,path,Path(__file__),Path(repeat.__file__),Path(prior.__file__),Path(stop.__file__)]
    assert fit.src.pins(list(map(Path,data['pins'])))==data['pins']
    base,_,_ = prior.ref.source(g,'mixed','base',files)
    files.extend(sim.previous.path(g,k) for k in prior.MODES)
    rows = json.loads(gzip.decompress(path.read_bytes()))
    with active.config('mixed') as clock,job.condition(g,clock,'instant',[]) as src:
        mechanics = src.play.job.run.alternate(g)
        for r,frames in zip(rows,data['receipts'],strict=True):
            stop.timing.verify(r,frames,clock)
    proof = dict(reissued=repeat.replay(rows,g,'warm',sim.condition),actuator=audit.receipts(rows,mechanics))
    batch = {'base':base,**{k:repeat.load(g,k) for k in prior.MODES},'prepared':rows}
    ends = {k:stop.settle(x,mechanics) for k,x in batch.items()}
    checks = []
    for i,r in enumerate(rows):
        arms = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(b) for b in arms.values()))
        rec = dict(seed=r['seed'],offer=r['offer'],level=r['level'],group=g,**compare(arms))
        for mode,z in arms.items():
            rec[mode] = prior.measure(z,mode,common,ends[mode][i])
        checks.append(rec)
    with (ROOT/f'check-{g}.json').open('x') as out:
        json.dump(dict(rows=checks,proof=proof,cpu=job.base.cpu()+data['cpu'],
                       pins=fit.src.pins(files)),out,allow_nan=False)
        out.write('\n')


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in data for r in d['rows']]
    assert len({r['seed'] for r in rows})==len(rows)==28
    stats = {k:prior.summary(rows,k) for k in (*prior.PLAYERS,'prepared')}
    delta = {r['seed']:r['prepared']['hits']-r['warm']['hits'] for r in rows}
    with (ROOT/'results.json').open('x') as out:
        json.dump(dict(stats=stats,vs_warm=delta,cpu=sum(d['cpu'] for d in data)+job.base.cpu(),
                       pins=fit.src.pins([*files,Path(__file__)])),out,allow_nan=False)
        out.write('\n')
    print(stats['prepared'],delta)


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
