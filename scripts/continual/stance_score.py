"""CL1111. Audit identical targets and cost of advance posture selection."""
from pathlib import Path
from time import process_time
from collections import Counter
import numpy as np

from . import swing_score as common,stance_trials as job
from .stance_trials import study,ROOT,prior,engine,worker,digest,load


def grade(rows):
    d = dict(n=len(rows),stats={})
    def measured(k):
        return np.array([r['scores'][k]['wins'] for r in rows],bool).reshape(-1,3)
    base = measured('original')
    ordinary = measured('usual')
    def compare(x,y):
        def keys(selected):
            return [[r['game'],r['leg']] for r,b in zip(rows,selected) if b]
        return dict(total=int(x.sum()),saved=keys(x&~y),lost=keys(y&~x))
    for k in study.ROLES:
        scores = [r['scores'][k] for r in rows]
        wins = measured(k)
        stable = wins.all(1)
        d['stats'][k] = dict(rejected=dict(Counter(x['reason'] for x in scores if x['reason'])),
            touched=sum(x['hit'] for x in scores),nominal=compare(wins[:,0],base[:,0]),
            stable=compare(stable,base.all(1)),rescues=int((stable&~base[:,0]).sum()),
            extra=int((stable&~base[:,0]&~ordinary.all(1)).sum()),
            extra_nominal=int((wins[:,0]&~base[:,0]&~ordinary[:,0]).sum()))
    return d


def main():
    start = process_time()
    files = {Path(__file__),Path(common.__file__)}
    rows,cpu = [],0.
    limits = engine.motor.Motor(False).limits[:,:5]
    for slot in range(4):
        batch = common.read(slot,ROOT,files)
        old = load(prior.ROOT/f'case-{slot}.json.gz',files)
        cpu += batch['cpu']
        for r in batch['rows']:
            ref,code = np.array(r['ref']),np.array(r['code'])
            for k,goal in study.starts(ref,code,np.array(old['cap'])).items():
                x = r['scores'][k]
                if not x['reason']:
                    assert prior.study.prior.stamp(study.movement(code,goal,limits))==x['stamp']
                assert not x['wins'][0] or x['hit']
            rows.append(r)
    assert len(rows)==len({(r['id'],r['leg']) for r in rows})==66
    sets = dict(all=rows,low=[r for r in rows if r['f'][1]<1.1],high=[r for r in rows if r['f'][1]>=1.1],
                steep=[r for r in rows if r['f'][1]<1. and r['f'][5]<-.7],
                feasible=[r for r in rows if r['feasible']],practice=[r for r in rows if r['game']<24],
                later=[r for r in rows if r['game']>=24])
    stats = {k:grade(s) for k,s in sets.items()}
    for k,group in stats.items():
        print(k,group['n'],[(v['nominal']['total'],v['stable']['total'],v['rescues'],
            len(v['nominal']['lost']),v['rejected']) for v in group['stats'].values()])
    print(cpu)
    worker._write(ROOT/'results.json',dict(stats=stats,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    main()
