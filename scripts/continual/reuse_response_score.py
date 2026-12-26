"""CL1337. Rebuild the six response assignments from preparation only."""
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import reuse_response as run, changing_arm_score as cycle, setup_match
from .reuse_response import ROOT
from .changing_arm_score import report,sim,base,prior


ORDERS = tuple(permutations(range(3)))


def select(kernel,p,u,q):
    loss = np.array([setup_match.errors(u,q,kernel[list(order)]).mean() for order in ORDERS])
    p = (.8*p+.2/6)*np.exp(-20*(loss-loss.min())/prior.STEP)
    return loss,p/p.sum()


def check(rows,g,policy):
    kernel = None
    p = np.eye(6)[0]
    for row in rows:
        tape = []
        if kernel is not None:
            u,q = cycle.cycle.readings(row['prefix']['prep'])
            loss,p = select(kernel,p,u-row['idle'][-1]['issued'][1:4],q)
            assignment = row['prefix'].get('assignment')
            if assignment is not None:
                np.testing.assert_allclose(loss,assignment['loss'],atol=1.e-10,rtol=0)
                np.testing.assert_allclose(p,assignment['p'],atol=1.e-10,rtol=0)
                assert assignment['idx']==p.argmax()
        for t in row['trace']:
            if t['choice'] and kernel is None:
                kernel = np.array(t['readout']['weights'])
            if t['readout'] and kernel is not None:
                w = kernel[list(ORDERS[p.argmax()])]
                t = dict(t,readout=dict(t['readout'],weights=w.tolist()))
            tape.append(t)
        with patch.object(prior.run,'MODE','fixed'):
            prior.check([dict(row,trace=tape)],g,policy)


def main():
    path = ROOT/run.MODE/'audit.json'
    if not path.exists():
        with patch.multiple(cycle,run=run,ROOT=ROOT,check=check):
            cycle.audit(run.MODE)
    data = json.loads(path.read_text())
    start = process_time()
    source = run.prior.ROOT/'results.json'
    old = json.loads(source.read_text())
    files = {Path(__file__),Path(setup_match.__file__),ROOT/'PROTOCOL.md',source,path,*map(Path,old['pins'])}
    for p,digest in data['pins'].items():
        assert sha256(Path(p).read_bytes()).hexdigest()==digest
        files.add(Path(p))
    groups = dict(old['groups'],reuse=[dict(r,role='reuse') for r in data['records']])
    waits = dict(old['waits'],reuse=data['waits'])
    traces = {('reuse',r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    for name in old['groups']:
        with patch.object(run.prior,'MODE',name):
            traces.update({(name,r['seed']):r for g in range(4) for r in sim.play.read(run.prior.path(g))})
    earlier = report.earlier
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        stats = earlier.study.panel.summarize(groups,waits,traces)
    d = dict(statistics=stats,contrasts={})
    for name,s in stats.items():
        rows = groups[name]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        phases = dict(first=[0],second=[1],turn=[2,5],early=[0,1,2],changed=[3,4,5],restored=[6,7])
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in ids]) for k,ids in phases.items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['pairs'] = [r['seed'] for r in rows if r['active'][1:3]==[True,True]]
        s['response'] = [cycle.response(traces[name,r['seed']]) for r in rows]
        if name!='original':
            s['errors'] = {k:float(np.mean([a['error'] for r,a in zip(rows,s['response'],strict=True)
                          if r['offer'] in ids and a])) for k,ids in phases.items()}
        if name!='reuse':
            d['contrasts'][name] = earlier.study.prior.audit.matched.contrast('reuse',name,groups,traces,waits)
        print(name,s['all'],s['sustained'],s['pairs'],flush=True)
    for g in range(4):
        for j in range(8):
            seed = run.FIRST+g*9+j
            a,b = (traces[name,seed] for name in ('reuse','initial'))
            assert a['trace']==b['trace']
            if any(t.get('choice') for t in a['trace']):
                break
    holds = [dict(r,role='reuse') for r in data['holds']]
    earlier.base.save(ROOT,files,d,groups,waits,holds,data['cpu']+process_time()-start)


if __name__=='__main__':
    main()
