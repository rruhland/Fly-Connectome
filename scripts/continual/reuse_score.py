"""CL191. Reconstruct the player and expose only one nominal outcome per update."""
from pathlib import Path
from time import process_time
import numpy as np
from . import reuse_trial as job
from .reuse_trial import ROOT,ACTIONS,skill,trial,digest,_read,_write


def play(cues,practice,legal,mode):
    selector = skill.Selector(practice,mode)
    actions = []
    for i,f in enumerate(cues):
        action = selector.choose(f)
        actions.append(action)
        selector.update(f,action,legal[i,action])
    return np.array(actions)


def summary(ix,practice,cues,hit,won):
    legal = won[:,:,4]
    stable = won.all(2)
    def compare(y,base):
        return dict(total=int(y.sum()),gains=ix[y&~base].tolist(),losses=ix[~y&base].tolist())
    def count(h,y,z,baseline=0):
        return dict(hit=int(h.sum()),legal=compare(y,legal[:,baseline]),stable=compare(z,stable[:,baseline]))
    moves = {k:count(hit[:,j],legal[:,j],stable[:,j]) for j,k in enumerate(ACTIONS)}
    for k,ids in [('adapted',[1,2]),('fixed',[3,4]),('pan_plus',[0,1,2])]:
        moves[k] = count(hit[:,ids].any(1),legal[:,ids].any(1),stable[:,ids].any(1))
    idx = np.arange(len(ix))
    result = {}
    for mode in skill.MODES:
        a = play(cues,practice,legal,mode)
        if mode=='frozen':
            ref = a
        y = legal[idx,a]
        result[mode] = dict(choices=a.tolist(),changed=ix[a!=ref].tolist(),early=int(y[:4].sum()),
                     legal=compare(y,legal[idx,ref]),stable=compare(stable[idx,a],stable[idx,ref]))
    passed = result['online']['legal']['total']>max(result[k]['legal']['total'] for k in ('wins','faults','frozen'))
    return dict(index=ix.tolist(),moves=moves,policies=result,passed=passed)


def report():
    meta = ROOT/'checks.json'
    log = _read(meta)
    assert all(digest(k)==v for k,v in log['pins'].items())
    files = {meta,ROOT/'responses.npz',Path(__file__),Path(job.__file__)}
    with np.load(ROOT/'responses.npz') as f:
        z = dict(f)
    d,b,_,_,_ = trial.archives()
    examples,checks,exclude = job.load(files,b)
    ix = job.select(d,b,exclude)
    np.testing.assert_array_equal(z['index'],np.r_[13,15,ix])
    for j,i in enumerate(z['index']):
        np.testing.assert_array_equal(z['u'][j],job.tapes(b,i,z['limits'],examples))
        np.testing.assert_array_equal(z['approach'][j,-1],b['approach'][i,0])
        if j<2:
            np.testing.assert_allclose(z['u'][j,j+1],checks[j],atol=1.e-12,rtol=0.)
            assert z['survived'][j,j+1].all()
    test = z['tested'].reshape(-1,9)
    win = z['survived'].reshape(-1,9)
    assert test[:,4].all() and not win[~test].any()
    assert (test[:,[0,8]]==win[:,4,None]).all()
    assert (test[:,[1,2,3,5,6,7]]==win[:,[0,8]].all(1)[:,None]).all()
    panels = []
    for k in (0,1):
        take = np.flatnonzero(d['panel'][ix]==k)
        panels.append(summary(ix[take],[v[0] for v in examples],b['estimate'][ix[take]],
                              z['approach'][2+take,:,18]==1,z['survived'][2+take]))
    return dict(panels=panels,retain=all(p['moves']['adapted']['legal']['gains'] for p in panels),
                passed=all(p['passed'] for p in panels),cpu=log['cpu'],calls=int(test.sum()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    start = process_time()
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['calls'],r['retain'],r['passed'],process_time()-start)
    for p in r['panels']:
        print({k:[v['hit'],v['legal']['total'],v['stable']['total']] for k,v in p['moves'].items()})
        print(p['moves']['adapted'])
        print({k:[v['early'],v['legal']['total'],v['stable']['total'],len(v['changed'])] for k,v in p['policies'].items()})
        print(p['policies']['online'])
