"""CL279. Same learner on disjoint first replies from CL263."""
from pathlib import Path
import sys
import numpy as np
from . import joint_trials as job,joint_score as score,surface_replay as prior
from .joint_trials import _read,_write,digest

ROOT = Path('artifacts/cl279_joint_repeat')


def inputs(files):
    cases = prior.cases(files)
    tracks = []
    for mode in prior.MODES:
        f = prior.ROOT/f'{mode}.json'
        files.add(f)
        d = _read(f)
        assert all(digest(k)==v for k,v in d['pins'].items())
        tracks.append(d['rows'])
    for (ix,p),muted,regular in zip(prior.session.games(files),*tracks,strict=True):
        tick,h = prior.session.cap.index(p,1)
        s = cases[ix]
        for r in (muted,regular):
            assert r['launch']==p['card']['id'] and r['cue']==tick and r['h']['x']==h['x']
            np.testing.assert_allclose(np.r_[s['q'],s['ref']],np.r_[r['h']['q'],r['h']['ref']],rtol=0.,atol=1.e-10)
        yield 0,s,muted,p['credit'][1]['legal'],dict(regular=regular['track'],muted=muted['track'])


def report():
    d = score.report(ROOT,(12,))
    meta = job.ROOT/'results.json'
    ref = _read(meta)
    assert ref['passed'] and all(digest(k)==v for k,v in ref['pins'].items())
    base = {r['launch'] for r in _read(job.ROOT/'slot-0.json')['rows']}
    new = {r['launch'] for r in _read(ROOT/'slot-0.json')['rows']}
    assert len(base)==28 and len(new)==12 and base.isdisjoint(new)
    d['pins'][str(meta)] = digest(meta)
    d['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(Path(__file__))
    d['passed'] &= d['scores']['both'][0]['reset']['margin']>0
    return d


if __name__=='__main__':
    if len(sys.argv)>1:
        files = {Path(m.__file__) for m in (prior,prior.session,prior.test)}
        job.run(int(sys.argv[1]),ROOT,inputs,(12,),files|{Path(__file__)})
    else:
        d = report()
        _write(ROOT/'results.json',d)
        print({k:v for k,v in d.items() if k not in ('pins','scores')})
        for k in job.agent.ROLES:
            print(k,*[panels[0][k]['legal'] for panels in d['scores'].values()],
                  [d['scores']['both'][0][k][j] for j in ('stable','five','saved','lost','margin')])
