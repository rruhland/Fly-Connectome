"""CL406. Verify sensor updates, direct commands, physical offers and decisions."""
from pathlib import Path
import numpy as np
from . import velocity_stream_trials as run
from .velocity_stream_trials import ROOT,ROLES,job,model,digest,_read,_write


def stats(rows):
    def role(k):
        i = ROLES.index(k)
        a = [r['outcomes'][i] for r in rows]
        def contrast(b):
            delta = [int(bool(v['side']))-int(bool(r['outcomes'][ROLES.index(b)]['side']))
                     for v,r in zip(a,rows,strict=True)]
            def ids(s):
                return [[r['id'],r['leg']] for r,d in zip(rows,delta,strict=True) if d==s]
            return dict(saved=ids(1),lost=ids(-1))
        return dict(n=len(a),legal=sum(bool(v['side']) for v in a),stable=sum(v['stable'] for v in a),
                    hit=sum(v['hit'] for v in a),fixed=contrast('fixed'),reset=contrast('reset'))
    return {k:role(k) for k in ROLES}


def assess(groups):
    def useful(k):
        return all(g['changed'][k]['legal']>=g['changed']['fixed']['legal']+5 and
                   g['ordinary'][k]['legal']>=g['ordinary']['fixed']['legal']-2 for g in groups)
    def pool(k,v='legal'):
        return sum(g['all'][k][v] for g in groups)
    return dict(ongoing=useful('carry') and pool('carry')>max(pool('reset'),pool('prior'))
         and pool('carry','stable')>=pool('reset','stable'),within=useful('reset'))


def report():
    m = job.motor.Motor(False)
    groups,times,gaps = [],[],[]
    files = {Path(__file__)}
    cpu = branches = 0
    for panel in (0,1):
        rows = []
        for slot in (2*panel,2*panel+1):
            path = ROOT/f'case-{slot}.json.gz'
            files.add(path)
            d = _read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            cpu += d['cpu']
            for r,(ref,v,train,h,req) in zip(d['rows'],run.inputs(files,slot),strict=True):
                assert (r['id'],r['leg'])==(ref['id'],ref['leg'])
                assert all(v[k]==r[k] for k in v)
                u = model.commands(m.observer,train,np.array(h['x']),req['sign'],np.array(v['first']),np.array(v['log']))
                np.testing.assert_array_equal(u,r['u'])
                if v['factor']==1.:
                    np.testing.assert_array_equal(u[0],u[1])
                    assert r['outcomes'][0]==r['outcomes'][1]
                for x in r['outcomes']:
                    if x['hit']:
                        gaps.append(x['tick']-10.)
                times.append(r['ns'])
                branches += r['branches']
                rows.append(r)
        rows.sort(key=lambda r:(r['i'],r['leg']))
        assert len(rows)==(81,70)[panel]
        for a,b in zip(rows,rows[1:]):
            assert a['log'][-1][0]==b['log'][0][0]
        changed = [r for r in rows if r['factor']!=1.]
        error = np.array([abs(r['factor']*np.exp(r['log'])-1.) for r in changed])
        groups.append(dict(all=stats(rows),changed=stats(changed),ordinary=stats([r for r in rows if r['factor']==1.]),
           early=stats([r for r in rows if r['i']%6==0 and not r['leg']]),
           later=stats([r for r in rows if r['leg']]),error=error.mean(axis=0).tolist()))
    assert min(gaps)>0.
    return dict(groups=groups,decision=assess(groups),cpu=cpu,branches=branches,
          min_gap=min(gaps),joint_ns=np.percentile(times,[50,99,100]).tolist(),
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(ROLES)
    for g in d.pop('groups'):
        for k,v in g.items():
            if k=='error':
                print(k,np.array(v)[[0,1,5,10]].round(4))
            else:
                print(k,[(u['legal'],u['stable']) for u in v.values()])
    d.pop('pins')
    print(d)
