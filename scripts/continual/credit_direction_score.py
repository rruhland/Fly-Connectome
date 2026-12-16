"""CL361. Reproduce all optical credit and compare exact physical probes."""
from pathlib import Path
import numpy as np
from . import credit_direction_trials as job
from .credit_direction import ROOT,NAMES,load,memory,stream,digest,_write


def summarize(rows):
    scores = {}
    for j,name in enumerate(NAMES):
        wins = np.array([bool(r['sides'][j]) for r in rows])
        baseline = np.array([bool(r['sides'][NAMES.index('actual')]) for r in rows])
        scores[name] = dict(legal=int(wins.sum()),stable=sum(r['stable'][j] for r in rows),
              saved=int((wins&~baseline).sum()),lost=int((~wins&baseline).sum()),
              first=int(wins[:5].sum()),initial=rows[0]['theta'][name],last=rows[-1]['theta'][name])
    return scores


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm,player = body.Arm(),memory.motor.Motor(False)
    files = {Path(__file__),Path(job.__file__)}
    old = {r['launch']:r for r in load(files,memory.ROOT/'physical.json.gz')['rows'] if r['order']==2}
    a,b = NAMES.index('frozen'),memory.NAMES.index('frozen')
    groups,ns = [],[]
    cpu = branches = 0
    for slot in range(4):
        data = load(files,ROOT/f'case-{slot}.json.gz')
        cpu += data['cpu']
        rows = data['rows']
        assert len(rows)==27
        for r,(_,meta,u,seed) in zip(rows,stream(slot,files,arm,player),strict=True):
            if seed:
                assert all(data['seed'][k]==v for k,v in seed.items() if k!='ns')
            assert all(r[k]==v for k,v in meta.items() if k!='ns')
            np.testing.assert_array_equal(u,np.asarray(r['unique'])[r['ix']])
            if slot<2:
                ref = old[r['launch']]
                np.testing.assert_array_equal(u[a],np.asarray(ref['unique'])[ref['ix'][b]])
                assert all(r[k][a]==ref[k][b] for k in ('hit','sides','stable'))
            else:
                assert r['theta']['clean']==r['theta']['actual']
            ns.append(r['ns'])
            branches += r['branches']
        groups.append(summarize(rows))
    def changed(name):
        return sum(g[name]['legal'] for g in groups[2:])
    gates = dict(protect=all(g['direction']['legal']>g['actual']['legal'] and
                      g['direction']['legal']>=g['clean']['legal']-1 for g in groups[:2]),
            robust=changed('direction')>changed('robust'),retain=changed('direction')>=changed('actual')-2,
            frozen=all(g['direction']['legal']>g['frozen']['legal'] for g in groups[2:]))
    return dict(cpu=cpu,branches=branches,groups=groups,passed=all(gates.values()),gates=gates,
        write_us=(np.percentile(ns,[50,99,100])/1000).tolist(),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['branches'],d['gates'],d['write_us'])
    for name in NAMES:
        print(name,*[tuple(g[name][k] for k in ('legal','stable','first','saved','lost')) for g in d['groups']])
