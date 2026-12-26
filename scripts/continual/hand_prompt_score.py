"""CL1190. Re-render each preview and independently replay both memory updates."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import hand_prompt as run,release_span_score as height
from .hand_prompt import ROOT,ROLES
from .release_span_score import panel,span,prior,sim,base,study,replay


def check(r,parent):
    prep = r['prefix']['prep']
    assert len(prep)==(60 if r['role']=='unassisted' else 90)
    core = dict(r,prefix=dict(r['prefix'],prep=prep[:60]))
    data = span.check(core,parent)
    for t in prep[60:]:
        assert t['issued']==r['prefix']['origin']
        np.testing.assert_allclose(t['encoder'],np.rint(np.array(t['measured'])/span.STEP)*span.STEP,
                                   atol=1.e-10,rtol=0.)
    block = [*prep,r['trace'][0]]
    for key in ('measured','issued'):
        data[key] = span.old.paired.measure(block,key)
    return data


def verify_row(r,g,observed):
    key,j = r['role'],r['offer']
    assert observed==r['preview']
    if observed is not None:
        for v in observed['stamps']:
            assert len(v)==10 and v[0]>=-1.416 and v[-1]<-1.
            assert all(b>a for a,b in zip(v,v[1:]))
        flags = observed['report']['flags']
        asked = key=='fixed' or (key!='retry' and ('top' in flags or 'side_only_missing' in flags))
    else:
        assert key=='unassisted'
        asked = False
    assert r['changed']==asked
    target = run.HEIGHTS[g][j]*.001-(run.response(g,j) if asked else 0.)
    assert abs(target-r['release_z'])<1.e-10
    # A new identity check starts with no established reference.
    assert not r['detections'][0]['gate']['verified'] and not r['visibility'][0]['valid']
    assert all(t['gate']['stamp']>-.5 for t in r['detections'])
    p = replay.pitch(r)
    assert (p is None)==(r['observed_pitch'] is None)
    if p is not None:
        assert abs(p-r['observed_pitch'])<1.e-8


def verify(g):
    start = process_time()
    raw = sim.play.read(run.path(g))
    ref = raw[:9]
    photos,observations = run.photos,[]
    def inspect(w,sensor,seed):
        out = photos(w,sensor,seed)
        observations.append((seed,out))
        return out
    with (patch.object(panel,'forecast',height.forecast),patch.object(run,'photos',inspect),
          patch.object(run.prior.panel.camera_carry.start,'infer',run.prior.panel.extended.infer)):
        result = prior.replay(g,run,ROLES,check)
    it = iter(observations)
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        a,b = rows[0],ref[0]
        assert all(a[f]==b[f] for f in ('warm','idle','x','cue','calibration'))
        assert a['prefix']['prep'][:60]==b['prefix']['prep'][:60]
        if k!='unassisted':
            assert a['prefix']==b['prefix'] and a['preview']==b['preview']
            if k!='startup' and a['changed']==b['changed']:
                assert a['trace']==b['trace']
        for r,s in zip(rows,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','angle','mode','offer','level','sign','warm'))
            seed,observed = (r['seed'],None) if k=='unassisted' else next(it)
            assert seed==r['seed']
            verify_row(r,g,observed)
    assert next(it,None) is None
    return (*result,process_time()-start)


def acquisition(rows):
    def summarize(v):
        return dict(n=len(v),extra_seconds=sum(bool(r['preview']) for r in v),
                    adjustments=sum(r['changed'] for r in v),
                    no_edges=sum(r['visibility'][9]['valid']!=[True,True] for r in v),
                    starts=sum(any(t['started'] for t in r['trace']) for r in v),
                    powered=sum(c['speed']>.05 and c['rise']>=.045 for r in v for c in r['contacts']))
    return dict(all=summarize(rows),adjusted=summarize([r for r in rows if r['changed']]),
                high=summarize([r for r in rows if r['release_z']>=.30]),
                held=summarize([r for r in rows if r['level'] is None]))


def main():
    start = process_time()
    source = ROOT.parent/'cl1189_held_frame/results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             ROOT/'PROTOCOL.md',source,*map(Path,json.loads(source.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    scores = study.summarize(groups,waits,traces)
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        scores[k]['coverage'] = acquisition(rows+[traces[k,r['seed']] for r in waits[k]])
        scores[k]['height'] = height.summarize([height.describe(r) for r in rows])
        assert scores[k]['height']['active']==scores[k]['all']['second']
    contrasts = study.compare('cue',groups,waits,traces,scores)
    contrasts['retry']['checks']['more_starts'] = scores['cue']['all']['misses']<scores['retry']['all']['misses']
    passed = {k:all(c['checks'].values()) for k,c in contrasts.items()}
    d.update(statistics=scores,contrasts=contrasts,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['first']['second'],s['all'])
    print(passed,d['cpu'])


if __name__=='__main__':
    main()
