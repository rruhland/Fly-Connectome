"""CL418. Check all updates, selected attempts and the gap across the curriculum."""
from pathlib import Path
import numpy as np
from . import continuation_trials as trial
from .continuation_trials import ROOT,controller,digest,_read,_write


def verify(row,states,methods,limits):
    result = {}
    for role,schedule in controller.SCHEDULES.items():
        data = methods[role]
        rounds = data['rounds']
        center = np.zeros(10)
        target = np.array(row['target'])
        for r,stage in zip(rounds,schedule,strict=True):
            assert r['stage']==stage and row['same'][stage] and not row['blocked'][stage]
            q = np.asarray(r['q'],dtype=float)
            assert q.shape==(22,2,5) and not np.isinf(q).any()
            np.testing.assert_array_equal(controller.proposals(center),r['weights'][:-1])
            center = controller.update(center,q[:-1],target)
            np.testing.assert_array_equal(center,r['weights'][-1])
            assert np.max(abs(controller.motions(np.asarray(r['weights']),states[stage]['ref'],limits,row)))<=.8
            e = controller.errors(q,target)
            assert not np.asarray(r['legal'])[e==99.].any()
            np.testing.assert_array_equal(e,r['error'])
            assert r['legal']==[v[0] for v in r['award']]
            assert all(not a or b for a,b in zip(r['legal'],r['hit'],strict=True))
        i,j = controller.select(rounds)
        assert data['chosen']==[i,j]
        r = rounds[i]
        result[role] = dict(chosen=[i,j],legal=r['legal'][j],stable=all(r['award'][j]),hit=r['hit'][j],
            error=r['error'][j],center_error=rounds[-1]['error'][-1],exposures=[sum(v['legal']) for v in rounds],
            support=any(all(award) for v in rounds if v['stage']==2 for award in v['award']))
    r = methods['direct']['rounds'][0]
    assert not r['legal'][0] and r['hit'][0]==row['hit']
    trial.baseline_check(r["q"][0],row)
    result['base'] = dict(hit=r['hit'][0],legal=False,stable=False,error=r['error'][0],support=False)
    return dict(key=row['key'],prior=row['prior'],methods=result)


def summary(rows):
    def stats(k,group):
        a = [r['methods'][k] for r in group]
        return dict(n=len(a),**{f:sum(v[f] for v in a) for f in ('legal','stable','hit','support')},
                    median=float(np.median([v['error'] for v in a])))
    return {k:dict(all=stats(k,rows),prior=stats(k,[r for r in rows if r['prior']]),
        low=stats(k,[r for r in rows if not r['prior']])) for k in ('base','direct','gradual')}


def assess(groups):
    direct,gradual = groups['direct'],groups['gradual']
    def viable(a):
        return a['low']['stable']>=3 and a['prior']['legal']>=5
    return dict(viable=viable(direct) or viable(gradual),curriculum=(
        gradual['all']['stable']>=direct['all']['stable']+2 and
        gradual['prior']['legal']>=direct['prior']['legal'] and
        gradual['all']['median']<direct['all']['median']))


def report():
    files = {Path(__file__),Path(trial.__file__),Path(controller.__file__)}
    cpu,branches,rows = 0.,0,[]
    limits = trial.job.motor.Motor(False).limits
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']+_read(ROOT/f'cuts-{slot}.json.gz')['cpu']
        for r,(row,states) in zip(d['rows'],trial.inputs(slot,files),strict=True):
            assert (row['key'],row['prior'])==(r['key'],r['prior'])
            rows.append(verify(row,states,r['methods'],limits))
            branches += sum(s['branches'] for m in r['methods'].values() for s in m['rounds'])
    assert len(rows)==12 and sum(r['prior'] for r in rows)==6
    groups = summary(rows)
    return dict(cpu=cpu,branches=branches,rows=rows,groups=groups,decision=assess(groups),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['groups'],d['decision'],d['cpu'],d['branches'])
