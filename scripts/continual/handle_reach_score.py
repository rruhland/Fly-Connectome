"""CL1456. Frozen vertical proposals. Paired first-rebound interventions."""
from contextlib import contextmanager
import gzip
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import handle_reach as motor
from .handle_reach import ROOT

SOURCE = ROOT.parent/'cl1439_spin_ambiguity'
PANELS = {'cl1434':'cl1434_lively_surface','cl1420':'cl1420_as_placed'}
ROLES = ('original','rigid','learned','incorrect')
STRESS = dict(raw=(0,1.,0),minus=(-.010,1.,0),plus=(.010,1.,0),
              shrink=(0,.9,-.002),expand=(0,1.1,.002))


@contextmanager
def radii(fork):
    """Record the exact distance used for the support test, including misses."""
    source = fork.source()
    edits = {
        'if(r>.076) return count;': """if(r>.076){
            if(count<limit){
                hits[5*count+2]=r;
                hits[5*count+3]=(s.at+j+f)*(1./30);
            }
            return count;
        }""",
        'hit[0]=lift; hit[1]=0;':'hit[0]=v[0]; hit[1]=v[1];',
        'hit[1]=std::max(hit[1],p[2]-hit[4]);':'',
    }
    for key,value in edits.items():
        assert source.count(key)==1
        source = source.replace(key,value)
    with patch.object(fork,'source',lambda:source), fork.runtime() as where:
        yield where


def sensor(trace, delta_vy, first_time, stress):
    """Simulator only. Preserve original noise and exposure times."""
    bias, scale, jitter = STRESS[stress]
    n = 0
    for t in trace:
        marks = []
        obs = t['obs']
        for p in obs['samples']:
            if not p:
                marks.append(None)
                continue
            age = max(0., p['t']-.5-.040-first_time)
            y = (p['y']+age*delta_vy)*scale+bias+jitter*(-1)**n
            marks.append(dict(p,y=y))
            n += 1
        yield obs['now'], t['started'] and not t['stopped'], marks


def policies(w):
    wrong = np.array(w).copy()
    wrong[:3] *= -1
    wrong[6:] *= -1
    return np.stack((np.zeros_like(w),motor.RIGID,w,wrong))


def menu(tape, origin, stop, cue):
    """Diagnostic saturated pitch directions from the same pair of marks."""
    choices = np.zeros((27,9))
    choices[:,:3] = np.array(list(product([-1,0,1],repeat=3)))*1000
    if cue is not None:
        j,_,h = cue
        cue = j,.076,h
    return motor.steer(choices,tape,origin,stop,cue)


def grade(test, where, w, r, trace, p, delta_vy, first, stress):
    u = np.rint(np.array([s['issued'] for s in trace])*4096/360).astype(int)
    np.testing.assert_array_equal(u,r['commands'][0])
    stop, start = r['length'],r['lock']
    assert start == next(i for i,s in enumerate(trace) if s['started'])
    assert stop == next((i for i,s in enumerate(trace) if s['stopped']),len(trace))
    origin = u[start-1]
    arc = motor.read_arc(sensor(trace,delta_vy,first,stress))
    options = motor.steer(w,u,origin[1:4],stop,arc)
    if stress == 'raw':
        options = np.concatenate((options,menu(u,origin[1:4],stop,arc)))
    np.testing.assert_array_equal(u,options[0])
    assert np.max(abs(options)) <= 34 and np.max(abs(options-origin)) <= 34
    assert np.max(abs(np.diff(options,axis=1))) <= 8
    assert (options[:,:arc[0] if arc else len(u)] == u[:arc[0] if arc else len(u)]).all()
    assert (options[:,:,::4]==u[:,::4]).all()
    assert (options[:,stop:]==options[:,stop-1:stop]).all()
    h = test(p,options)
    z = where(p,options)
    # Every branch has the same first collision, including lift and outgoing velocity.
    assert (h[:,0]==h[0,0]).all() and (z[:,0]==z[0,0]).all()
    assert z[0,0,3] == first and (z[:,1,3]>0).all()
    if arc:
        assert trace[arc[0]]['obs']['now'] > first
    radius = z[:,1,2]*1000
    touch = h[:,1,3]>0
    np.testing.assert_array_equal(radius <= 76,touch)
    np.testing.assert_array_equal(z[touch,1,2:4],h[touch,1,2:4])
    power = (h[:,1,0]>.05)&(h[:,1,1]>=.045)
    turns = motor.costs(options,start,stop)
    n = len(ROLES)
    out = dict(arc=arc,changed=bool((options[2]!=u).any()),
               lead=30*(z[0,1,3]-trace[arc[0]]['obs']['now']) if arc else None,
               radius=radius[:n].tolist(),touch=touch[:n].tolist(),
               power=power[:n].tolist(),speed=h[:n,1,0].tolist(),rise=h[:n,1,1].tolist(),
               costs=turns[:n].tolist())
    if stress == 'raw':
        out['menu'] = dict(power=bool(power[n:].any()),touch=bool(touch[n:].any()),
                           radius=float(radius[n:].min()))
    return out


def assess(test, where, w, r, raw):
    assert r['seed']==raw['seed']
    p = np.array(r['params'])
    opposite = p.copy()
    opposite[-4] *= -1
    normal, mirror = (where(params,r['commands'][:1])[0,0] for params in (p,opposite))
    np.testing.assert_array_equal(normal[2:],mirror[2:])
    np.testing.assert_allclose(normal[:2],raw['contacts'][0]['outgoing'][:2],rtol=0,atol=1e-7)
    delta = mirror[1]-normal[1]
    trace = raw['trace'][r['cut']:]
    result = dict(seed=r['seed'],room=r['group'],opening=r['offer']==0)
    for name,params,difference in (('actual',p,0.),('reverse',opposite,delta)):
        result[name] = {stress:grade(test,where,w,r,trace,params,difference,normal[3],stress)
                        for stress in STRESS}
    return result


def report(rows, name, stress):
    trials = [r[name][stress] for r in rows]
    power = np.array([v['power'] for v in trials])
    touch = np.array([v['touch'] for v in trials])
    radius = np.array([v['radius'] for v in trials])
    opening = np.array([r['opening'] for r in rows])
    changed = np.array([d['changed'] for d in trials])
    costs = np.array([d['costs'] for d in trials])
    out = dict(triggered=int(changed.sum()),touch=touch.sum(0).tolist(),
               power=power.sum(0).tolist(),opening=power[opening].sum(0).tolist(),
               gains=(power&~power[:,:1]).sum(0).tolist(),lost=(~power&power[:,:1]).sum(0).tolist(),
               gains_ids=[r['seed'] for i,r in enumerate(rows) if power[i,2] and not power[i,0]],
               lost_ids=[r['seed'] for i,r in enumerate(rows) if power[i,0] and not power[i,2]],
               radius_mean=radius.mean(0).tolist(),costs=costs.mean(0).tolist(),
               touched_mean=radius[changed].mean(0).tolist() if changed.any() else None)
    if stress == 'raw':
        missed = [d for d in trials if not d['touch'][0]]
        out['menu'] = dict(power=sum(d['menu']['power'] for d in trials),
                           missed=len(missed),recovered=sum(d['menu']['touch'] for d in missed),
                           rescued=sum(d['menu']['power'] for d in missed),
                           detected=sum(d['changed'] for d in missed),
                           lead=[d['lead'] for d in missed],
                           mean_best=float(np.mean([d['menu']['radius'] for d in missed])) if missed else None)
    return out


def summarize(rows):
    out = {}
    for stress in STRESS:
        a,b = (np.array([r[k][stress]['power'] for r in rows]) for k in ('actual','reverse'))
        both = a&b
        out[stress] = dict(actual=report(rows,'actual',stress),reverse=report(rows,'reverse',stress),
                           both=both.sum(0).tolist(),
                           both_lost=(~both&both[:,:1]).sum(0).tolist(),
                           both_gained=(both&~both[:,:1]).sum(0).tolist())
        if stress=='raw':
            out[stress]['menu_both'] = sum(r['actual'][stress]['menu']['power'] and
                                           r['reverse'][stress]['menu']['power'] for r in rows)
    return out


def accepted(stats):
    return all(x['both'][2]>x['both'][0] and x['actual']['lost'][2]==0
               for panel in stats.values() for x in panel.values())


def main():
    from . import sliding_impact as fork, edge_axis as edge
    fit = json.loads(motor.FIT.read_text())
    source = SOURCE/'results.json'
    expected = json.loads(source.read_text())['pins']
    files = {source,ROOT/'PROTOCOL.md',motor.HERE,motor.UNIT,motor.FIT,Path(__file__),
             Path(fork.__file__),Path(edge.__file__),fork.CONTACT,fork.sim.CPP}
    assert motor.pins(set(map(Path,fit['pins']))) == fit['pins']
    rows,stats,audit = {},{},{}
    w = policies(fit['weights'])
    with fork.runtime() as test, radii(fork) as where:
        for history,folder in PANELS.items():
            data = SOURCE/f'{history}.json'
            active = json.loads(data.read_text())['rows']
            paths = [ROOT.parent/folder/f'vision/local/part-{i}.json.gz' for i in range(4)]
            for path in [data,*paths]:
                assert expected[str(path)] == motor.pins({path})[str(path)]
                files.add(path)
            audit[history] = fork.verify(test,active)
            assert not set(fit['seeds']) & {r['seed'] for r in active}
            entries = []
            for i,path in enumerate(paths):
                raw = json.loads(gzip.decompress(path.read_bytes()))
                assert not any(t['started'] for t in raw[8]['trace'])
                entries.extend(assess(test,where,w,r,record) for r,record in
                               zip(active[8*i:8*i+8],raw[:8],strict=True))
            rows[history] = entries
            stats[history] = summarize(entries)
            print(history,stats[history]['raw'],flush=True)
    result = dict(rows=rows,stats=stats,labels=ROLES,audit=audit,accepted=accepted(stats),
                  pins=motor.pins(files),cpu=motor.cpu())
    print(result['accepted'],result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
