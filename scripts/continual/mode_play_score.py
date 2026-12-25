"""CL1039. Verify self-measured lessons and the resulting response-conditioned actions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time

import numpy as np
from . import mode_play as run,changing_clock_score as control,camera_carry_score as score
from .mode_play import ROOT,ROLES,play,sim,fit,base
from .camera_carry_score import load,replay,prior,paired,full

ALL = (*ROLES,'startup')


def verify(g):
    start = process_time()
    with run.study():
        records,_ = replay.verify(g,ROLES,control.forecast)
    return records,process_time()-start


def audit(rows,original,g):
    first = original[0]
    learned = fit.identify(fit.camera.observe(first['trace'],0,2.,0.),first['delay_ms'])
    params = dict(local=learned,swapped=run.swapped(g))
    for r in rows:
        if not r['offer']:
            assert r['tool_mode'] is None
            assert all(r[k]==first[k] for k in ('prefix','calibration','warm','idle','trace','lesson','contacts'))
        else:
            p = params[r['role']]
            assert r['tool_mode']==p
            # Reconstruct the present increment using a dense response matrix.
            tap = np.diff(np.r_[0.,run.kernel(p),0.])
            tap[0] += 1
            for v in r['trace']:
                a = v['readout']
                if not a:
                    continue
                assert len(a['pending'])==2
                h = a['h']
                t = h-np.arange(int(np.ceil(h)))
                blocks = []
                for w,gain in zip(a['weights'],fit.camera.lever.LEVER,strict=True):
                    pitch = np.clip(t[:,None]-np.arange(len(w)),0.,1.)@w
                    u = np.convolve(w,tap)
                    speed = .03*gain*np.interp(t-.5,np.arange(-1,len(u)+1),np.r_[0,u,0])
                    blocks.append(np.column_stack([pitch,speed]))
                x = np.stack(blocks,axis=1).reshape(-1,2)
                delta = np.array([a['aim'],a['demand']])-a['pending']
                expected = x[:3]@np.linalg.solve(x.T@x+np.diag([.35**2,.016**2]),delta)
                np.testing.assert_allclose(expected,a['change'],atol=1.e-8,rtol=0)
    return params


def grade(groups,waits,holds):
    results = score.contrast(groups,waits,holds,ALL)
    later = results['parts']['later']
    flags = results['prep']
    decisions = {}
    for k in ALL[1:]:
        v = later['changes'][k]
        counts = [v[f] for f in ('pair','triple')]
        decisions[k] = dict(gain=any(c['net']>=3 and c['drop_best_group']>0 for c in counts),
                            retain=all(c['net']>=0 for c in counts),hits=v['active']['drop_best']>0,
                            permission=results['checks'][k]['permission'],
                            flags=len(flags['local']['flags'])<=len(flags[k]['flags']))
    movement = results['checks']['startup']['motion']
    cells = {}
    for flex in (False,True):
        for level in (.74,.83):
            cells[f'{flex}_{level}'] = {k:full.summary([r for r in v if r['offer'] and r['flex']==flex and
                                          r['level']==level]) for k,v in groups.items()}
    return dict(results,cells=cells,decisions=decisions,
                passed=movement and all(all(v.values()) for v in decisions.values()))


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(run.__file__).with_suffix('.cjs'),
             *[run.path(g) for g in range(4)],*[Path(m.__file__) for m in (run,base,fit,control,score,replay,play,paired)],
             *[Path('scripts/continual')/(k+'.cjs') for k in ('face_policy','common_lift','flight_direction')]}
    old,est = [load(m.ROOT/'results.json',files) for m in (base,fit)]
    for ref in (old,est):
        files.update(map(Path,ref['pins']))
    groups,waits = ({**{k:[] for k in ROLES},'startup':old[key]['startup']} for key in ('groups','waits'))
    holds = [v for v in old['holds'] if v['role']=='startup']
    traces,modes,cpu = {},[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            prev = [r for r in sim.play.read(base.path(g)) if r['role']=='startup']
            rows = sim.play.read(run.path(g))
            modes.append(audit(rows,prev,g))
            traces.update({(r['role'],r['seed']):r for r in rows+prev})
            for k,m,h in records:
                if h is None:
                    waits[k].append(m)
                else:
                    m['category'] = prior.category(base.source.SCHEDULE[g],m['offer'])
                    groups[k].append(m)
                    holds.append(h)
    score.match(groups,traces,ALL)
    result = grade(groups,waits,holds)
    result.update(modes=modes)
    score.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(result['decisions'],result['passed'],result['cpu'])
    print(result['parts']['later']['scores'])
    for k,v in result['cells'].items():
        print(k,[(name,x['n'],x['pair'],x['triple'],x['all_active']) for name,x in v.items()])


if __name__=='__main__':
    main()
