"""CL1711. Replay the combined observer's exact stream with every prediction held out."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import predictive_switch as model, interleaved_pitch_score as data
from .predictive_switch import ROOT, STEP, source, Router, Scratch

TRIAL = ROOT/'trials.json.gz'
ARCHIVE = '2af71bf468797eacb5bd16591043276670ab6945d7141b06e10a3942d7254f3f'
BASE = ('pooled','separate','installation','fixed','fresh')
NAMES = BASE+('router','recent','gaussian','separate_router')


def stream():
    assert data.digest(data.TRIALS)==ARCHIVE
    dev = data.read(data.TRIALS)
    assert all(data.digest(k)==v for k,v in dev['pins'].items())
    limits = np.array(dev['limits'])
    old = data.read(data.OLD)['rows']
    for g in range(4):
        entries = dev['exposures'][g]['episodes']
        for k,((seed,du,q),record) in enumerate(zip(source.practice(source.SOURCE[g]),entries,strict=True)):
            assert seed==record['seed'] and len(du)==record['n']
            yield dict(task='bounce',group=g,within=k,id=seed),du,q,None,record['states'][data.BOTH]
        rows = [i for i,r in enumerate(dev['rows']) if r['group']==g]
        for k,i in enumerate(rows):
            r = dev['rows'][i]
            v = old[i]
            assert r['id']==v['id'] and r['leg']==v['leg']
            du,q = source.receipts(r['lead'],np.array(v['f']),np.array(v['ref']),limits,
                                   np.array(r['rates'][data.BOTH]),np.array(r['q'][data.BOTH]))
            assert len(du)==r['pairs'][0]
            yield (dict(task='table',group=g,within=k,id=r['id'],leg=r['leg']),du,q,
                   r['incoming'][data.BOTH],r['after'][data.BOTH])


def baseline(prior,state,du,q,task,g):
    keys = [('pooled',),('task',task),('installation',task,g if task=='bounce' else None)]
    history = [state.get(k,prior) for k in keys]
    candidate = Scratch(history+[prior],np.ones(4)/4)
    fixed = prior[:24].reshape(3,8)
    errors = []
    for i,d in enumerate(du):
        candidate.predict(d)
        unchanged = np.einsum('ak,ak->a',fixed,
                                np.stack([candidate.x[j,8*j:8*j+8] for j in range(3)]))
        estimates = np.vstack([candidate.pending[:3],unchanged,candidate.pending[3]])
        dq = q[i+1]-q[i]
        errors.append(np.abs(estimates-dq).mean(1)/STEP)
        candidate.observe(dq)
    for i,k in enumerate(keys):
        state[k] = candidate.state(i)
    return dict(zip(BASE,np.array(errors).T.tolist(),strict=True))


def experiment():
    prior = source.initial()
    state = {}
    router,recent,gaussian = Router(prior),Router(prior,1),Router(prior,gaussian=True)
    separate = {task:Router(prior) for task in ('bounce','table')}
    rows = []
    for meta,du,q,before,after in stream():
        task = meta['task']
        if before is not None:
            np.testing.assert_allclose(source.body(state[('pooled',)]),before,atol=1e-8,rtol=0)
        err = baseline(prior,state,du,q,task,meta['group'])
        np.testing.assert_allclose(source.body(state[('pooled',)]),after,atol=1e-8,rtol=0)
        if rows and meta['within']==0:
            err['masked'] = router.movement(du,q,masked=True)['error']
        logs = {}
        for key,actor in zip(NAMES[len(BASE):],(router,recent,gaussian,separate[task]),strict=True):
            log = actor.movement(du,q)
            err[key] = log.pop('error')
            logs[key] = log
        rows.append(dict(meta,errors=err,logs=logs))
    assert len(rows)==252
    return rows


def main():
    assert data.digest(ROOT/'PROTOCOL.md')==model.LOCK
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(model.__file__),Path(data.__file__),
             Path(source.__file__),source.PRIOR,*source.SOURCE,data.TRIALS,data.OLD]
    pins = {str(p.resolve().relative_to(Path.cwd())):data.digest(p) for p in files}
    rows = experiment()
    payload = dict(rows=rows,pins=pins,cpu=process_time())
    with TRIAL.open('xb') as f:
        f.write(gzip.compress(json.dumps(payload,allow_nan=False,separators=(',',':')).encode(),
                              mtime=0,compresslevel=4))
    print(len(rows),process_time())


if __name__=='__main__':
    main()
