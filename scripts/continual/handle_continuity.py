"""CL1456. Follow-up at fixed weights, using the original paired branch records."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import handle_reach_score as compare
from .handle_reach_score import ROOT, SOURCE, motor


def stability(wins, seeds):
    """Shape is (release, spin sign, perturbation, policy)."""
    factual = wins[:,0,1,:]
    saved = factual[:,2] & ~factual[:,0]
    full = wins.all(2)
    both = full.all(1)
    return dict(all_three=full.sum(0).tolist(),both=both.sum(0).tolist(),
                counts=wins.sum(0).tolist(),both_gains=(both&~both[:,:1]).sum(0).tolist(),
                both_losses=(~both&both[:,:1]).sum(0).tolist(),
                old_saves={str(seed):wins[i,0,:,:3].tolist()
                           for i,seed in enumerate(seeds) if saved[i]})


def bias(geo, exact, hit, p, u):
    old = geo(p,u)[:,1]
    now = exact(p,u)[:,1]
    np.testing.assert_array_equal(old[:,3],now[:,3])
    missed = hit(p,u)[:,1,3]==0
    a = 1000*np.hypot(old[:,2],old[:,4])
    b = 1000*now[:,2]
    np.testing.assert_allclose(a[~missed],b[~missed],rtol=0,atol=1e-6)
    assert (b[missed]>76).all()
    return [(int(i),float(a[i]),float(b[i])) for i in np.flatnonzero(missed)]


def summarize(records):
    errors = [abs(r['observed']-r['exact']) for r in records]
    return dict(n=len(records),mae_mm=float(np.mean(errors)),max_mm=max(errors),
                apparent_contact=[r for r in records if r['observed']<=76])


def roster(test, geo, exact, weights, panel, prior):
    roster = SOURCE/f'{panel}.json'
    active = json.loads(roster.read_text())['rows']
    runs = []
    records = []
    for i in range(4):
        path = ROOT.parent/compare.PANELS[panel]/f'vision/local/part-{i}.json.gz'
        rows = json.loads(gzip.decompress(path.read_bytes()))
        for j,row in enumerate(rows[:8]):
            r = active[8*i+j]
            base = prior[8*i+j]
            assert r['seed']==row['seed']==base['seed']
            p = np.array(r['params'])
            trace = row['trace'][r['cut']:]
            u = np.array(r['commands'][0])
            origin = u[r['lock']-1,1:4]
            first = exact(p,u[None])[0,0]
            pair = []
            for sign,label in ((1,'actual'),(-1,'reverse')):
                set_of_spins = []
                for change in (-1,0,1):
                    q = p.copy()
                    q[-4] = sign*p[-4]+change
                    other = exact(q,u[None])[0,0]
                    np.testing.assert_array_equal(first[2:],other[2:])
                    result = compare.grade(test,exact,weights,r,trace,q,other[1]-first[1],first[3],'raw')
                    set_of_spins.append(result['power'])
                    if change==0:
                        saved = base[label]['raw']
                        for k in ('power','touch','radius','speed','rise','costs'):
                            assert result[k]==saved[k]
                        cue = result['arc']
                        actions = np.concatenate((motor.steer(weights,u,origin,r['length'],cue),
                                                  compare.menu(u,origin,r['length'],cue)))
                        for idx,old,new in bias(geo,exact,test,q,actions):
                            records.append(dict(seed=r['seed'],sign=label,index=idx,observed=old,exact=new))
                pair.append(set_of_spins)
            runs.append(pair)
    factual = [x for x in records if x['sign']=='actual' and x['index']==0]
    return dict(results=stability(np.array(runs),[r['seed'] for r in active]),power=runs,
                bias=summarize(records),original_bias=summarize(factual))


def main():
    from . import sliding_impact as fork, edge_axis as edge
    results = ROOT/'results.json'
    prior = json.loads(results.read_text())
    w = compare.policies(json.loads(motor.FIT.read_text())['weights'])
    files = {results,Path(__file__),ROOT/'FOLLOWUP.md',Path('tests/test_handle_continuity.py'),*map(Path,prior['pins'])}
    assert motor.pins(set(map(Path,prior['pins']))) == prior['pins']
    # Compile independent diagnostics from the same original sliding solver.
    source = fork.source
    with (fork.runtime() as test, compare.radii(fork) as exact,
          patch.object(fork,'source',source),edge.crossings() as geo):
        groups = {k:roster(test,geo,exact,w,k,prior['rows'][k]) for k in compare.PANELS}
    for k,v in groups.items():
        print(k,v['results'],v['bias'],v['original_bias'])
    out = dict(groups=groups,pins=motor.pins(files),cpu=motor.cpu())
    print(out['cpu'])
    (ROOT/'continuity.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
