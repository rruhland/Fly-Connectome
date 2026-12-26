"""CL1642. Reissue the detector-interruption experiment and grade all stops."""
import json
from pathlib import Path
import sys

from . import flicker_play as sim, paired_position_score as old
from .flicker_play import ROOT, job, MODES, fit
from .paired_position_score import prior, stop, repeat, audit


def check_masks(rows,log,g):
    assert len(log)==len(rows)==5
    for r,tape in zip(rows,log,strict=True):
        rule = sim.MISSING[sim.style(g,r['offer'])]
        observations = [d for d in r['detections'] if d['gate']['stamp']>=.200][:3]
        for j,(d,x) in enumerate(zip(observations,tape,strict=True)):
            assert x['remove']==(j in rule)
            assert x['stamp']==d['gate']['stamp'] and x['read']==d['gate']['read']
            assert d['ball']==(None if j in rule else x['mark'])


def block(g):
    files = [Path(__file__),Path(sim.__file__),Path(old.__file__),Path(prior.__file__),
             Path(repeat.__file__),Path(stop.__file__),Path(stop.old.__file__)]
    batch,proof = {},{}
    cost = 0.
    with sim.config(),job.condition(g,sim.clock(g),'instant',[]) as src:
        mechanics = src.play.job.run.alternate(g)
    masks = []
    for mode in MODES:
        f,p = ROOT/f'cost-{mode}-{g}.json',sim.path(g,mode)
        files.extend((f,p))
        rec = json.loads(f.read_bytes())
        cost += rec['cpu']
        assert fit.src.pins(list(map(Path,rec['pins'])))==rec['pins']
        batch[mode] = rows = old.read(p)
        check_masks(rows,rec['log'],g)
        masks.append(rec['log'])
        for r,frames in zip(rows,rec['receipts'],strict=True):
            stop.timing.verify(r,frames,sim.clock(g))
        proof[mode] = dict(reissued=repeat.replay(rows,g,mode,sim.condition),
                            actuator=audit.receipts(rows,mechanics))
    details = [x for r in batch['paired'] for x in old.mark(r,False)]
    ends = {k:stop.settle(seq,mechanics) for k,seq in batch.items()}
    checks = []
    same = True
    for i,r in enumerate(batch['base']):
        j = r['offer']
        assert all(a['offer']==j and all(a[n]==r[n] for n in ('level','angle','seed','release_z'))
                   for a in [seq[i] for seq in batch.values()])
        common = set.intersection(*(audit.interval(seq[i]) for seq in batch.values()))
        d = dict(seed=r['seed'],offer=j,group=g,level=r['level'],kind=sim.style(g,j),
                 missing=[sum(t['remove'] and t['mark'] is not None for t in log[i]) for log in masks])
        for k,b in batch.items():
            d[k] = prior.measure(b[i],'base',common,ends[k][i])
        d['difference'] = None
        for a,b in zip(batch['cap'][i]['trace'],batch['paired'][i]['trace'],strict=True):
            if same:
                assert a['obs']=={k:v for k,v in b['obs'].items() if k!='pairNow'}
                assert a['measured']==b['measured']
            if a['issued']!=b['issued']:
                if same:
                    assert b['visionBound']['pair'] and b['visionBound']['age']>.120-1/30
                    same = False
                d['difference'] = a['i']
                break
        checks.append(d)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks,detail=details,proof=proof,cpu=cost+job.base.cpu(),
                  pins=fit.src.pins(files)),f,allow_nan=False)
        f.write('\n')


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in data for r in d['rows']]
    assert len({r['seed'] for r in rows})==len(rows)==20
    stats = {k:prior.summary(rows,k) for k in MODES}
    for k in stats:
        stats[k]['scores'] = {s:[r[k]['hits'] for r in rows if r['kind']==s] for s in sim.MISSING}
        print(k,stats[k])
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,details=[d for x in data for d in x['detail']],
            cpu=sum(d['cpu'] for d in data)+job.base.cpu(),pins=fit.src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
