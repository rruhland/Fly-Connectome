"""CL385. Matched openings, isolated writes, and disjoint memory transfer."""
from pathlib import Path
import sys
import numpy as np
from . import consensus_carry as job
from .consensus_carry import ROOT,prior,trial,FOLDERS,digest,_write


def summary(rows,names):
    def counts(k):
        outcomes = [v['results'][k] for v in rows]
        def contrast(key):
            a = [bool(v['results'][key]['side']) for v in rows]
            return dict(saved=[r['id'] for r,w,o in zip(rows,a,outcomes) if o['side'] and not w],
                        lost=[r['id'] for r,w,o in zip(rows,a,outcomes) if not o['side'] and w])
        return dict(legal=sum(bool(o['side']) for o in outcomes),hit=sum(o['hit'] for o in outcomes),
                    stable=sum(o['stable'] for o in outcomes),target=sum(r['sign']==o['side']
                          for r,o in zip(rows,outcomes)),zero=contrast('zero'),omit_last=contrast('omit_last'),
                    groups=[sum(bool(o['side']) for o in outcomes[j:j+6]) for j in range(0,len(rows),6)])
    return {k:counts(k) for k in names}


def assess(panels):
    def better(g,k):
        return all(g['carry'][key]>g[k][key] for key in ('stable','legal'))
    passed = all(better(g,'zero') and len(g['carry']['zero']['lost'])<=1 for g in panels)
    specific = passed and all(better(g,k) for g in panels for k in ('first','last','wins','faults'))
    return dict(passed=passed,specific=specific)


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body,tt462_streak_witness as witness
    files = {Path(__file__),Path(witness.__file__)}
    arm = body.Arm()
    cuts,notes,games = job.histories(files)
    frozen = trial.load(job.live.ROOT/'frozen'/'live-0.json.gz',files)['games']
    cpu = branches = revised = 0
    panels = []
    absent = []
    for slot,folder in enumerate(FOLDERS):
        d = trial.load(ROOT/f'trial-{slot}.json.gz',files)
        baseline = trial.load(prior.ROOT/f'trial-{slot}.json.gz',files)
        cpu += d['cpu']
        for r in trial.load(folder/'live-0.json.gz',files)['rows']:
            if r.get('absent'):
                assert witness.update_count(0,witness.native_stats(r['events']))['no_delivery']
                absent.append(r['id'])
        panel = []
        for r,b,(i,_,src,u,meta) in zip(d['rows'],baseline['rows'],job.cases(arm,slot,files),strict=True):
            branches += r['branches']
            assert (r['index'],r['id'],r['target'])==(i,src['id'],slot) and r['id']==b['id']
            np.testing.assert_array_equal(np.array(r['u'])[r['ix']],u)
            group, = r['groups']
            assert group['snapshot']==meta[0]['snapshot']
            results = group['results']
            assert results['zero']==b['groups'][0]['results']['median']
            if not slot:
                assert bool(results['carry']['side'])==bool(games[i]['returns'])
                assert bool(results['zero']['side'])==bool(frozen[i]['returns'])
                revised += int(r['ix'][2]!=r['ix'][3])
            values = {}
            for ix,k in zip(r['ix'],job.roles(slot),strict=True):
                assert values.setdefault(ix,results[k])==results[k]
                assert not results[k]['stable'] or results[k]['side']
            panel.append(dict(id=r['id'],sign=r['sign'],results=results))
        assert len(panel)==(24,31)[slot]
        panels.append(summary(panel,job.roles(slot)))
    return dict(panels=panels,notes=notes,absent=absent,revised=revised,**assess(panels),
          cpu=cpu,branches=branches,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    print(d['cpu'],d['branches'],d['revised'],d['passed'],d['specific'])
    for g in d['panels']:
        for k,v in g.items():
            print(k,v['legal'],v['stable'],v['zero']['saved'],v['zero']['lost'])
        print('last write',g['carry']['omit_last'])
